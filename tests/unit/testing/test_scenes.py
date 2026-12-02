"""Unit tests for satobs.testing.scenes.tagged_provenance (design phase-01 section 6; no registry key)."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from satobs.core.interfaces import Provenance, ProvenanceTag
from satobs.testing import scenes

pytestmark = pytest.mark.unit


def test_tagged_provenance_fields():
    """The tag, products, versions and dates are carried through and the source is the test-label."""
    p = scenes.tagged_provenance(ProvenanceTag.MEASURED, ("a",), ("1",), ("2024-01-01",))
    assert isinstance(p, Provenance)
    assert p.tags == (ProvenanceTag.MEASURED,)
    assert (p.products, p.versions, p.dates) == (("a",), ("1",), ("2024-01-01",))
    assert p.source == "test-label:MEASURED"


def test_tagged_provenance_defaults_synthetic():
    """With only a tag-free call the label is SYNTHETIC."""
    p = scenes.tagged_provenance()
    assert p.tags == (ProvenanceTag.SYNTHETIC,) and p.source.startswith("test-label:")


@given(
    tag=st.sampled_from(list(ProvenanceTag)),
    products=st.lists(st.text(max_size=5), max_size=3).map(tuple),
    dates=st.lists(st.text(max_size=12), max_size=3).map(tuple),
)
def test_tagged_provenance_prefix_property(tag, products, dates):
    """The source is always prefixed 'test-label:' for any input."""
    p = scenes.tagged_provenance(tag, products, products, dates)
    assert p.source.startswith("test-label:") and p.tags == (tag,)


# ---- Phase 01 scenes: synthetic_provenance, uniform_uplift, planar_tilt (design section 6; D1, D2)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from satobs.geometry.enu import LosProjection  # noqa: E402
from satobs.geometry.los import ConstantGeometry  # noqa: E402
from satobs.testing import strategies as S  # noqa: E402
from satobs.testing.tolerances import assert_array_roundoff  # noqa: E402


@given(config=st.text("abc0123", min_size=1, max_size=6), kind=st.sampled_from(scenes.SOURCE_KINDS))
def test_synthetic_provenance_tag_and_source(config, kind):
    """synthetic_provenance is always SYNTHETIC with source '<kind>:<config>' (design section 6)."""
    p = scenes.synthetic_provenance(config, kind)
    assert p.tags == (ProvenanceTag.SYNTHETIC,)
    assert p.source == f"{kind}:{config}" and not p.is_mixed


def test_synthetic_provenance_rejects_unknown_kind():
    """An unknown source kind raises ValueError."""
    with pytest.raises(ValueError, match=r".+"):
        scenes.synthetic_provenance("x", "measured")


@given(
    epochs=S.epoch_sets(2, 4),
    inc=S.incidence(0.0, 1.5),
    head=S.heading(),
    side=S.look_side(),
    sign=S.los_signs(),
    rate=st.floats(-5, 5, allow_nan=False),
    data=st.data(),
)
def test_uniform_uplift_exact_los_matches_projection(epochs, inc, head, side, sign, rate, data):
    """uniform_uplift's analytic LOS sigma cos(theta) u equals the library projection to round-off (D1, D2)."""
    npix = data.draw(st.integers(1, 4))
    pixels = jnp.asarray(np.arange(2 * npix, dtype=float).reshape(npix, 2))
    mask = data.draw(S.masks(epochs.shape[0], npix))
    sc = scenes.uniform_uplift(
        pixels, epochs, mask, rate=rate, incidence=inc, heading=head, look_side=side, los_sign=sign
    )
    assert sc.enu.provenance.source == "analytic:uniform_uplift"
    assert sc.enu.provenance.tags == (ProvenanceTag.SYNTHETIC,)
    got = LosProjection(ConstantGeometry(jnp.asarray(inc), jnp.asarray(head), side), sign)(sc.enu).values
    assert_array_roundoff(got, sc.los, n_ops=8, dtype=got.dtype, label="uniform_uplift LOS")
    assert bool(jnp.all(sc.los[~mask] == 0))
    np.testing.assert_array_equal(np.asarray(sc.enu.values[..., :2]), 0.0)


@given(
    epochs=S.epoch_sets(2, 4),
    inc=S.incidence(0.0, 1.5),
    side=S.look_side(),
    sign=S.los_signs(),
    slope=st.tuples(st.floats(-1, 1, allow_nan=False), st.floats(-1, 1, allow_nan=False)),
)
def test_planar_tilt_exact_los_matches_projection(epochs, inc, side, sign, slope):
    """planar_tilt's analytic LOS equals the library projection to round-off and vanishes at the first epoch."""
    pixels = jnp.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 4.0]])
    mask = jnp.ones((epochs.shape[0], 4), dtype=bool)
    sc = scenes.planar_tilt(
        pixels, epochs, mask, slope=slope, incidence=inc, heading=0.3, look_side=side, los_sign=sign
    )
    assert sc.enu.provenance.source == "analytic:planar_tilt"
    got = LosProjection(ConstantGeometry(jnp.asarray(inc), jnp.asarray(0.3), side), sign)(sc.enu).values
    assert_array_roundoff(got, sc.los, n_ops=8, dtype=got.dtype, label="planar_tilt LOS")
    assert bool(jnp.all(sc.los[0] == 0))
