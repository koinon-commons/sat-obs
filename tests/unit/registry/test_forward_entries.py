"""Phase 03 registry entries: parallel tuple FORWARD_ALL, discovery through registry.parallel (design phase-03 10)."""

import importlib
from pathlib import Path

import pytest

from satobs import registry
from satobs.registry import parallel
from satobs.registry.entries import ALL
from satobs.registry.forward_entries import FORWARD_ALL

pytestmark = pytest.mark.unit

FORWARD_KEYS = (
    "forward.mogi",
    "forward.okada",
    "forward.settlement",
    "forward.thermal_deck",
    "forward.rigid_body",
    "forward.observation_operator",
)
MODEL_FIXTURES = ("mogi", "okada", "settlement", "thermal", "rigid")


def test_forward_keys_and_kinds():
    """Six entries: five forward models and one observation operator, keys unique across ALL and FORWARD_ALL."""
    assert registry.keys(FORWARD_ALL) == FORWARD_KEYS
    assert [e.kind for e in FORWARD_ALL] == ["forward_model"] * 5 + ["observation_operator"]
    keys = registry.keys(parallel.all_entries())
    assert len(keys) == len(set(keys))
    assert set(registry.keys(ALL)).isdisjoint(FORWARD_KEYS)


@pytest.mark.parametrize("name", MODEL_FIXTURES)
def test_registry_entry_equals_fixture_entry(name):
    """The registered entry is the one the model's fixture builds (same metadata object, kind and target)."""
    fx = importlib.import_module(f"satobs.testing.forward_fixtures.{name}").FIXTURE
    built = fx.entry_factory()
    got = next(e for e in FORWARD_ALL if e.metadata.key == built.metadata.key)
    assert got.metadata is built.metadata and got.kind == built.kind and got.target is built.target
    assert fx.entry_factory().metadata.ad_modes == ("jvp", "vjp", "hvp")


def test_operator_has_one_generic_entry():
    """The operator class is registered once, with the generic metadata of the operator fixture."""
    fx = importlib.import_module("satobs.testing.forward_fixtures.operator").FIXTURE
    op = [e for e in FORWARD_ALL if e.kind == "observation_operator"]
    assert len(op) == 1 and op[0].metadata == fx.entry_factory().metadata


def test_select_over_forward_entries():
    """select() works on the parallel tuple; Phase 01 select() over ALL is unchanged."""
    assert registry.keys(registry.select(entries=FORWARD_ALL, ad_mode="hvp")) == FORWARD_KEYS
    sym = registry.select(entries=FORWARD_ALL, invariant="forward_symmetry")
    assert registry.keys(sym) == FORWARD_KEYS[:5]
    sup = registry.select(entries=FORWARD_ALL, invariant="forward_superposition")
    assert registry.keys(sup) == FORWARD_KEYS[:5]
    assert registry.keys(registry.select(entries=FORWARD_ALL, invariant="reference_invariance")) == FORWARD_KEYS[5:]
    assert len(registry.select()) == 18


def test_parallel_skips_missing_modules_and_reports_broken_ones(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A module that does not exist is skipped; one that exists but fails on its own import is an error."""
    monkeypatch.setattr(parallel, "PARALLEL", (*parallel.PARALLEL, ("satobs.registry.no_such_phase", "X")))
    assert parallel.parallel_entries()[: len(FORWARD_ALL)] == FORWARD_ALL
    monkeypatch.setattr(parallel, "PARALLEL", (("satobs.no_such_package.mod", "X"),))
    assert parallel.parallel_entries() == ()
    (tmp_path / "broken_phase_entries.py").write_text("import a_missing_dependency_xyz\nX = ()\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(parallel, "PARALLEL", (("broken_phase_entries", "X"),))
    with pytest.raises(ModuleNotFoundError, match="a_missing_dependency_xyz"):
        parallel.parallel_entries()
