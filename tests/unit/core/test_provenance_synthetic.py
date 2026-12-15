"""Unit tests for Provenance.synthetic (design phase-03 CP7, section 6; no registry key)."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from satobs.core.interfaces import Provenance, ProvenanceTag
from satobs.testing import scenes

pytestmark = pytest.mark.unit


@given(source=st.text(min_size=0, max_size=20))
def test_synthetic_fields(source):
    """Provenance.synthetic carries exactly the SYNTHETIC tag, empty products, versions, dates and the source."""
    p = Provenance.synthetic(source)
    assert p.tags == (ProvenanceTag.SYNTHETIC,)
    assert (p.products, p.versions, p.dates) == ((), (), ())
    assert p.source == source and not p.is_mixed


@given(
    config=st.text("abc0123", min_size=1, max_size=6),
    kind=st.sampled_from(scenes.SOURCE_KINDS),
)
def test_scenes_synthetic_provenance_goes_through_synthetic(config, kind):
    """scenes.synthetic_provenance is identical to Provenance.synthetic('<kind>:<config>') (regression, CP7)."""
    assert scenes.synthetic_provenance(config, kind) == Provenance.synthetic(f"{kind}:{config}")


def test_synthetic_forward_source_form_combines_with_measured():
    """A forward:<key> label stays SYNTHETIC and a combination with MEASURED reports a mix."""
    fwd = Provenance.synthetic("forward:forward.mogi")
    meas = scenes.tagged_provenance(ProvenanceTag.MEASURED, ("p",), ("1",), ("2024-01-01",))
    mixed = Provenance.combine(fwd, meas)
    assert fwd.source == "forward:forward.mogi" and not fwd.is_mixed
    assert (meas.products, meas.versions, meas.dates) == (("p",), ("1",), ("2024-01-01",))
    assert mixed.is_mixed and set(mixed.tags) == {ProvenanceTag.SYNTHETIC, ProvenanceTag.MEASURED}
