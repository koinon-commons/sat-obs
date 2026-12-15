"""Assembly of the Phase 04 strategy fragments (design phase-04 sections 5.2 and 10)."""

from __future__ import annotations

from typing import Any

import pytest

from satobs.noise.dense import SINGULAR
from satobs.registry.noise_entries import NOISE_ALL
from satobs.testing import noise_strategies as ns
from satobs.testing.strategies import NON_SMOOTH_MARGIN

pytestmark = pytest.mark.unit

_MARGIN = NON_SMOOTH_MARGIN[2]
_ENTRIES = {e.metadata.key: e for e in NOISE_ALL}


def test_every_declared_non_smooth_string_has_a_predicate():
    """Each ``non_smooth`` string of every NOISE_ALL entry names a predicate of the merged table."""
    declared = {s for e in NOISE_ALL for s in e.metadata.non_smooth}
    assert declared
    assert declared <= set(ns.NON_SMOOTH), sorted(declared - set(ns.NON_SMOOTH))
    assert ns.NOISE_NON_SMOOTH is ns.NON_SMOOTH


def test_every_invariant_entry_has_a_subject_builder_and_unknown_key_raises():
    """Entries declaring invariants have a builder; an unknown key raises ``ValueError``."""
    for e in NOISE_ALL:
        if e.metadata.invariants:
            assert e.metadata.key in ns.SUBJECTS, e.metadata.key
            assert ns.noise_subjects(e) is not None

    class _Fake:
        class metadata:  # why: stands in for an entry's metadata attribute
            key = "noise.nonexistent"

    with pytest.raises(ValueError, match="no noise subject strategy"):
        ns.noise_subjects(_Fake())


def _strings_of(key: str) -> tuple[str, ...]:
    return (key,) if key in ns.NON_SMOOTH else _ENTRIES[key].metadata.non_smooth


def test_on_set_inputs_are_inside_and_margin_inputs_outside_every_predicate():
    """For every hand-placed point, a predicate of its set is True on the set and False at the AD margin."""
    assert set(ns.NON_SMOOTH_ON_SET) == set(ns.NON_SMOOTH_AT_MARGIN)
    for key, on_set in ns.NON_SMOOTH_ON_SET.items():
        preds = [ns.NON_SMOOTH[s] for s in _strings_of(key) if s in ns.NON_SMOOTH]
        assert preds, key
        assert any(p(on_set(), _MARGIN) for p in preds), f"{key}: no predicate fires on the set"
        at = ns.NON_SMOOTH_AT_MARGIN[key](_MARGIN)
        assert not any(p(at, _MARGIN) for p in preds if _applicable(p, at)), f"{key}: predicate fires at the margin"


def _applicable(pred: Any, inputs: dict[str, Any]) -> bool:
    try:
        pred(inputs, _MARGIN)
    except (KeyError, ValueError):
        return False
    return True


def test_singular_dispatch_follows_input_names():
    """The shared ``SINGULAR`` predicate routes by input names and rejects inputs it does not know."""
    pred = ns.NON_SMOOTH[SINGULAR]
    for key in ("noise.dense", "noise.independent_pixels", "noise.kronecker", "noise.low_rank_plus_base"):
        assert pred(ns.NON_SMOOTH_ON_SET[key](), _MARGIN), key
        assert not pred(ns.NON_SMOOTH_AT_MARGIN[key](_MARGIN), _MARGIN), key
    with pytest.raises(ValueError, match="no predicate"):
        pred({"unrelated": 1.0}, _MARGIN)


def test_fragments_do_not_share_subject_or_ad_keys():
    """Merging raised nothing, so keys are unique; the AD table covers every entry that declares AD modes."""
    ad_keys = {e.metadata.key for e in NOISE_ALL if e.metadata.ad_modes}
    assert ad_keys == set(ns.SUBJECTS_AD)
