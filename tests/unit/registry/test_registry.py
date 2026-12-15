"""Registry structure: unique keys, select() filters, every geometry/obs model registered once (design 2.13)."""

import importlib
import inspect
import pkgutil
import sys

import equinox as eqx
import pytest

import satobs.geometry
import satobs.obs
from satobs import registry
from satobs.core.interfaces import ModelMetadata
from satobs.registry.entries import ALL
from satobs.registry.entry import ModelEntry

pytestmark = pytest.mark.unit

DESIGN_KEYS = (
    "geometry.constant",
    "geometry.per_pixel",
    "geometry.sign_conversion",
    "geometry.los_inverse",
    "geometry.geodetic_to_ecef",
    "geometry.ecef_to_geodetic",
    "geometry.enu_rotation",
    "geometry.ecef_to_enu",
    "geometry.enu_to_ecef",
    "obs.los_projection",
    "obs.convert_sign",
    "obs.reference_point",
    "obs.reference_epoch",
    "obs.apply_mask",
    "obs.block_mean",
    "obs.subsample",
    "obs.concat_epochs",
    "obs.multilook",
)


def test_keys_unique_and_match_design():
    """Keys are unique and exactly the 18 of the design, in order."""
    assert registry.keys() == DESIGN_KEYS
    assert len(set(registry.keys())) == len(ALL) == 18


def test_entries_well_formed():
    """Each entry is a ModelEntry with metadata, a valid kind and a callable target."""
    for e in ALL:
        assert isinstance(e, ModelEntry) and isinstance(e.metadata, ModelMetadata)
        assert e.kind in ("geometry", "stack_transform", "function")
        assert callable(e.target)
        assert (e.kind == "function") == (not inspect.isclass(e.target))
        if inspect.isclass(e.target):
            assert e.target.metadata is e.metadata  # pyright: ignore[reportFunctionMemberAccess]


def test_entry_rejects_bad_kind():
    """ModelEntry validates kind."""
    with pytest.raises(ValueError, match="kind"):
        ModelEntry(ALL[0].metadata, "bogus", ALL[0].target)


def test_select_filters():
    """select() filters by ad_mode and invariant and combines both."""
    assert registry.select() == ALL
    assert registry.select(ad_mode="hvp") == ALL
    assert registry.select(ad_mode="no_such_mode") == ()
    inv = registry.select(invariant="reference_invariance")
    assert registry.keys(inv) == ("obs.reference_point", "obs.reference_epoch")
    assert registry.keys(registry.select(invariant="los_unit_norm")) == ("geometry.constant", "geometry.per_pixel")
    both = registry.select(ad_mode="jvp", invariant="los_sign_roundtrip")
    assert all("los_sign_roundtrip" in e.metadata.invariants for e in both)
    assert len(both) == 4
    prov = registry.select(invariant="provenance_propagation")
    assert {e.kind for e in prov} == {"stack_transform"}
    assert len(prov) == 8


def test_every_class_registered_once():
    """Every concrete eqx.Module with metadata in geometry/obs is registered exactly once."""
    for pkg in (satobs.geometry, satobs.obs):
        for m in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
            importlib.import_module(m.name)
    classes = set()
    for name, mod in list(sys.modules.items()):
        if not name.startswith(("satobs.geometry", "satobs.obs")):
            continue
        for _, cls in inspect.getmembers(mod, inspect.isclass):
            if (
                cls.__module__ == name
                and issubclass(cls, eqx.Module)
                and not inspect.isabstract(cls)
                and hasattr(cls, "metadata")
            ):
                classes.add(cls)
    assert len(classes) == 10
    for cls in classes:
        assert sum(e.target is cls for e in ALL) == 1, cls.__name__
