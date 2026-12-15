"""Unit tests for ForwardFixture and the new registry kinds (design phase-03 sections 10 and 11)."""

import dataclasses

import pytest
from hypothesis import strategies as st

from satobs.registry.entry import KINDS
from satobs.testing.forward_fixtures.spec import ForwardFixture

pytestmark = pytest.mark.unit


def _make(**kw):
    base = {
        "entry_factory": lambda: None,
        "params_strategy": st.just(0.0),
        "points_strategy": st.just(0.0),
        "non_smooth_predicates": {},
        "ad_margin": lambda s, k: 0.0,
        "subject_builder": lambda *a: None,
        "scene_builder": lambda *a: None,
        "invariant_checks": {},
        "test_modules": (),
    }
    base.update(kw)
    return ForwardFixture(**base)


def test_design_defaults_empty_and_is_last_field():
    """Design is the last, defaulted field and starts empty."""
    assert [f.name for f in dataclasses.fields(ForwardFixture)][-1] == "design"
    assert _make().design == {}


def test_design_accepts_finite_numbers_and_rejects_others():
    """Design maps names to finite numbers; nan and inf raise ValueError."""
    assert _make(design={"vertical_tol": 1e-9}).design["vertical_tol"] == 1e-9
    with pytest.raises(ValueError, match="design"):
        _make(design={"x": float("nan")})
    with pytest.raises(ValueError, match="design"):
        _make(design={"x": float("inf")})


def test_fixture_is_frozen():
    """A fixture cannot be mutated after construction."""
    fixture = _make()
    with pytest.raises(dataclasses.FrozenInstanceError):
        fixture.design = {}  # type: ignore[misc]  # why: assigning to a frozen dataclass is the behaviour under test


def test_new_registry_kinds_present_and_old_kept():
    """The kinds are extended additively with forward_model and observation_operator."""
    assert {"geometry", "stack_transform", "function", "forward_model", "observation_operator"} <= set(KINDS)
