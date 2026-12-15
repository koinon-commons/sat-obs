"""Interfaces import, abstract classes cannot be instantiated, hierarchy is as specified (P00-C09)."""

import importlib
import inspect
import pkgutil

import equinox as eqx
import pytest

import satobs
from satobs.core import interfaces as I
from satobs.registry.parallel import all_entries
from satobs.testing import invariants, scenes

pytestmark = pytest.mark.unit

ABSTRACT = [
    I.AbstractGeometry,
    I.AbstractForwardModel,
    I.AbstractObservationOperator,
    I.AbstractCovarianceOperator,
    I.AbstractTimeSeriesModel,
    I.AbstractLikelihood,
    I.AbstractInversion,
    I.AbstractChangeDetector,
    I.AbstractAssetProduct,
]


@pytest.mark.parametrize("cls", ABSTRACT)
def test_abstract_cannot_instantiate(cls):
    """Abstract interface classes raise on instantiation."""
    with pytest.raises(TypeError):
        cls()


def _import_all():
    for m in pkgutil.walk_packages(satobs.__path__, "satobs."):
        if m.name != "satobs.cli" and not m.name.endswith("__main__"):
            importlib.import_module(m.name)


def _all_subclasses(cls):
    out = []
    for sub in cls.__subclasses__():
        out.append(sub)
        out.extend(_all_subclasses(sub))
    return out


def _func(attr):
    return attr.fget if isinstance(attr, property) else getattr(attr, "__func__", attr)


def _overrides_concrete(cls):
    """Names that ``cls`` defines although a parent already defines them concretely."""
    bad = []
    for name, attr in vars(cls).items():
        if name.startswith("__") or name == "metadata" or not callable(_func(attr)):
            continue
        for parent in cls.__mro__[1:]:
            pa = vars(parent).get(name)
            if pa is not None and callable(_func(pa)) and not getattr(_func(pa), "__isabstractmethod__", False):
                bad.append(name)
                break
    return bad


def _not_final(cls):
    """Return True if a class without abstract members has subclasses."""
    return not inspect.isabstract(cls) and bool(cls.__subclasses__())


def test_hierarchy():
    """Abstract classes are eqx.Modules; concrete classes are final, override no concrete method, register once.

    TESTING_STANDARDS class-hierarchy rules: (a) a class without abstract members has no subclasses,
    (b) no subclass redefines a method concrete in a parent, (c) metadata invariants exist in CATALOG and each
    key is registered exactly once.
    """
    _import_all()
    for cls in ABSTRACT:
        assert issubclass(cls, eqx.Module)
    roots = list(ABSTRACT)
    for cls in _all_subclasses(eqx.Module):
        if cls.__module__.startswith("satobs.") and inspect.isabstract(cls) and cls not in roots:
            roots.append(cls)
    models = {s for r in roots for s in _all_subclasses(r) if s.__module__.startswith("satobs.")}
    registered = all_entries()  # ALL plus the parallel registries (docs/decisions/gates.md, 2026-12-10)
    keys = [e.metadata.key for e in registered]
    assert len(keys) == len(set(keys)), "duplicate registry keys"
    for e in registered:
        assert set(e.metadata.invariants) <= set(invariants.CATALOG), e.metadata.key
    for cls in models:
        assert not _not_final(cls), f"{cls.__name__} is not final"
        assert not _overrides_concrete(cls), f"{cls.__name__} overrides {_overrides_concrete(cls)}"
        if not inspect.isabstract(cls):
            hits = [e for e in registered if e.target is cls]
            assert len(hits) == 1, f"{cls.__name__} registered {len(hits)} times"


def test_hierarchy_predicates_detect_violations():
    """The finality and override predicates used by test_hierarchy fire on deliberately bad classes."""

    class Good(I.AbstractGeometry):
        def los(self, pixels):
            return pixels

        def helper(self):
            return 1

    class Child(Good):
        def helper(self):
            return 2

    assert _not_final(Good) and not _not_final(Child)
    assert _overrides_concrete(Child) == ["helper"]
    assert _overrides_concrete(Good) == []


def _prov(tag, product="p", version="1", date="2024-01-01"):
    return scenes.tagged_provenance(tag, (product,), (version,), (date,))


def test_provenance_combine_reports_mix():
    """Combining MEASURED and SYNTHETIC keeps both tags and flags the mix (non-negotiable 5)."""
    a, b = _prov(I.ProvenanceTag.MEASURED), _prov(I.ProvenanceTag.SYNTHETIC, "q", "2", "2024-02-01")
    c = I.Provenance.combine(a, b)
    assert c.is_mixed and set(c.tags) == {I.ProvenanceTag.MEASURED, I.ProvenanceTag.SYNTHETIC}
    assert c.products == ("p", "q") and c.dates == ("2024-01-01", "2024-02-01")
    assert not I.Provenance.combine(a, a).is_mixed


def test_invariant_catalog_names():
    """The catalog registers every Appendix C7 name."""
    assert len(invariants.CATALOG) == 15 and set(invariants.CATALOG) == set(invariants.NAMES)
