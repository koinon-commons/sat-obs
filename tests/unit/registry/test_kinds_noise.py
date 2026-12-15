"""Registry kinds added for Phase 04 (design section 10, Kinds): covariance, mixture, nuisance_basis, composition."""

import pytest

from satobs.core.interfaces import ModelMetadata
from satobs.registry.entry import KINDS, ModelEntry

pytestmark = pytest.mark.unit

NEW_KINDS = ("covariance", "mixture", "nuisance_basis", "composition")


class _Target:
    """Placeholder entry target."""


def _meta(key: str) -> ModelMetadata:
    return ModelMetadata(
        key=key,
        name="kind construction test",
        references=(),
        ad_modes=(),
        non_smooth=(),
        invariants=(),
        validity={},
        conventions={},
    )


def test_original_kinds_unchanged_and_in_place():
    """The three Phase 01 kinds stay first and in order."""
    assert KINDS[:3] == ("geometry", "stack_transform", "function")


def test_four_noise_kinds_present_once_in_order():
    """The four Phase 04 kinds are in KINDS, each once, in the stated order (other appended kinds may interleave)."""
    assert len(set(KINDS)) == len(KINDS)
    idx = [KINDS.index(k) for k in NEW_KINDS]
    assert idx == sorted(idx)
    assert min(idx) >= 3


@pytest.mark.parametrize("kind", NEW_KINDS)
def test_entry_of_each_new_kind_constructs(kind):
    """A ModelEntry of each new kind constructs and keeps its kind."""
    e = ModelEntry(metadata=_meta(f"test.{kind}"), kind=kind, target=_Target)
    assert e.kind == kind


def test_unknown_kind_still_raises():
    """An unknown kind raises ValueError naming the allowed kinds."""
    with pytest.raises(ValueError, match="expected one of"):
        ModelEntry(metadata=_meta("test.bogus"), kind="not_a_kind", target=_Target)
