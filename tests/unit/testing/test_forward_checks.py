"""Unit tests of the Phase 03 invariant checkers (``testing.forward_checks``): each fails on a broken subject.

Laws: design phase-03 section 5. The broken model adds a constant 1e-3 and 1e-3 times its square to every component:
this breaks (affine) linearity in the strength parameters, oddness, axisymmetry, rotation covariance and the exact
zeros outside a footprint at once, so every forward checker must reject it. The operator checkers have their planted
faults in ``tests/unit/forward/test_operator_unit.py`` (the operator worker's file).
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy, hypothesis and equinox signatures (docs/decisions/tooling.md)
import dataclasses
from typing import Any

import pytest
from hypothesis import find

from satobs.registry import keys, select
from satobs.registry.forward_entries import FORWARD_ALL
from satobs.testing.forward_checks import FORWARD_CATALOG, FORWARD_NAMES
from satobs.testing.forward_strategies import forward_subjects
from satobs.testing.strategies import Subject
from satobs.testing.tolerances import ToleranceError

pytestmark = pytest.mark.unit

MODEL_NAMES = ("forward_symmetry", "forward_superposition")
MODEL_CASES = [(n, e) for n in MODEL_NAMES for e in select(entries=FORWARD_ALL, invariant=n)]
_REJECT = (AssertionError, ToleranceError)


class _Offset:
    """A forward model whose displacement carries a constant offset; everything else is delegated."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    @property
    def __class__(self) -> Any:  # type: ignore[override]  # why: pass the fixtures' isinstance type checks
        return type(self._inner)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def displacement(self, *args: Any, **kwargs: Any) -> Any:
        out = self._inner.displacement(*args, **kwargs)
        return out + 1.0e-3 + 1.0e-3 * out**2


def test_forward_catalog_names_and_no_placeholders():
    """The five names exist, none is a placeholder, and the Phase 01 CATALOG still has the two as placeholders."""
    from satobs.testing.invariants import CATALOG

    assert tuple(FORWARD_CATALOG) == FORWARD_NAMES
    for n in MODEL_NAMES:
        with pytest.raises(NotImplementedError):
            CATALOG[n](None)


@pytest.mark.parametrize(("name", "entry"), MODEL_CASES, ids=[f"{n}-{e.metadata.key}" for n, e in MODEL_CASES])
def test_model_checker_fails_on_broken_subject(name: str, entry: Any) -> None:
    """Each forward_symmetry and forward_superposition checker rejects a displacement with a constant offset."""
    sub = find(forward_subjects(entry), lambda _s: True)  # the simplest drawn subject: one is enough to be rejected
    good = FORWARD_CATALOG[name](sub)
    assert good
    broken = dataclasses.replace(sub, instance_or_fn=_Offset(sub.instance_or_fn))
    with pytest.raises(_REJECT):
        FORWARD_CATALOG[name](broken)


def test_unknown_key_raises_value_error():
    """The two forward names have no fallback: a Phase 01 key raises ValueError."""
    from satobs.registry import ALL

    geom = next(e for e in ALL if e.metadata.key == "geometry.constant")
    sub = Subject(geom, None, {})
    for name in MODEL_NAMES:
        with pytest.raises(ValueError, match="no checker"):
            FORWARD_CATALOG[name](sub)
    assert keys(FORWARD_ALL)[-1] == "forward.observation_operator"
