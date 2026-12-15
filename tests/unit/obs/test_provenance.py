"""Unit tests for satobs.obs.provenance (design 2.12, section 6): propagate, describe, check_not_relabelled."""

import pytest

from satobs.core.interfaces import Provenance, ProvenanceTag
from satobs.obs import provenance as pv
from satobs.testing.scenes import tagged_provenance

pytestmark = pytest.mark.unit

SYN = tagged_provenance(ProvenanceTag.SYNTHETIC, ("a",), ("1",), ("2020-01-01",))
MEA = tagged_provenance(ProvenanceTag.MEASURED, ("b",), ("2",), ("2020-01-13",))


def test_propagate_single_is_same_object():
    """One input propagates as the identical object (design section 6)."""
    assert pv.propagate(SYN) is SYN


def test_propagate_many_is_combine():
    """Several inputs equal Provenance.combine in input order; a mix stays visible."""
    out = pv.propagate(SYN, MEA)
    assert out == Provenance.combine(SYN, MEA)
    assert out.is_mixed
    assert out.tags == (ProvenanceTag.SYNTHETIC, ProvenanceTag.MEASURED)


def test_propagate_empty_raises():
    """No inputs is an error."""
    with pytest.raises(ValueError, match="at least one"):
        pv.propagate()


def test_describe():
    """Describe gives the tag name or MIXED[...] in first-seen order."""
    assert pv.describe(SYN) == "SYNTHETIC"
    assert pv.describe(pv.propagate(SYN, MEA)) == "MIXED[SYNTHETIC, MEASURED]"
    assert pv.describe(pv.propagate(MEA, SYN)) == "MIXED[MEASURED, SYNTHETIC]"


def test_check_not_relabelled():
    """Same tags pass; a dropped, changed or added tag raises; synthetic never becomes measured."""
    pv.check_not_relabelled(SYN, SYN)
    pv.check_not_relabelled(SYN, pv.propagate(SYN, SYN))
    with pytest.raises(ValueError, match="relabel"):
        pv.check_not_relabelled(SYN, MEA)
    with pytest.raises(ValueError, match="relabel"):
        pv.check_not_relabelled(pv.propagate(SYN, MEA), SYN)
    with pytest.raises(ValueError, match="relabel"):
        pv.check_not_relabelled(MEA, pv.propagate(SYN, MEA))
