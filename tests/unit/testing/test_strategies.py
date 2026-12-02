"""Unit tests for satobs.testing.strategies (design phase-01 sections 4 and 7; no registry reference key)."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from satobs.core.interfaces import DisplacementStack, ProvenanceTag
from satobs.geometry import conventions
from satobs.geometry.los import orbit_direction
from satobs.geometry.sensors import SensorSpec
from satobs.obs.stack import EnuStack
from satobs.registry import ALL, select
from satobs.testing import strategies as S
from satobs.testing.tolerances import unit_roundoff

pytestmark = pytest.mark.unit
HALF_PI = math.pi / 2


def test_fd_step_and_margin_formulae():
    """FD_STEP[k] = u^(1/(k+2)) and NON_SMOOTH_MARGIN[k] = 100 k FD_STEP[k] (Nocedal and Wright 2006, section 8.1)."""
    u = unit_roundoff("float64")
    for k in (1, 2):
        assert S.FD_STEP[k] == u ** (1.0 / (k + 2))
        assert S.NON_SMOOTH_MARGIN[k] == 100 * k * S.FD_STEP[k]
    assert set(S.FD_STEP) == set(S.NON_SMOOTH_MARGIN) == {1, 2}


@given(x=S.incidence(0.1, 0.9))
def test_incidence_within_bounds(x):
    """incidence(lo, hi) draws stay inside [lo, hi]."""
    assert 0.1 <= x <= 0.9


@pytest.mark.parametrize(("lo", "hi"), [(-0.1, 0.5), (0.5, 0.1), (0.0, HALF_PI)])
def test_incidence_rejects_bad_bounds(lo, hi):
    """Bounds must satisfy 0 <= lo <= hi < pi/2."""
    with pytest.raises(ValueError, match="incidence bounds"):
        S.incidence(lo, hi)


def test_sensor_incidence_uses_range_or_generic():
    """sensor_incidence honours incidence_range and falls back to [0, pi/2)."""
    spec = SensorSpec(name="x", look_side="right", frequency_hz=1.0, incidence_range=(0.3, 0.6))
    none = SensorSpec(name="y", look_side="left", frequency_hz=1.0, incidence_range=None)

    @given(a=S.sensor_incidence(spec), b=S.sensor_incidence(none))
    def inner(a, b):
        assert 0.3 <= a <= 0.6
        assert 0.0 <= b < HALF_PI

    inner()


@given(h=S.heading(0.25))
def test_heading_margin_excludes_cut(h):
    """With a margin the heading stays that far from +-pi."""
    assert math.pi - abs(h) >= 0.25 - 1e-15


@given(h=S.heading())
def test_heading_range(h):
    """Unconstrained headings are finite and within [-2 pi - 1e-3, 2 pi + 1e-3]."""
    assert abs(h) <= 2 * math.pi + 1e-3


def test_heading_includes_near_cut_draws():
    """The default heading strategy produces draws within 2e-3 of +-pi (the branch cut)."""
    hits = []

    @given(h=S.heading())
    def inner(h):
        hits.append(math.pi - abs(math.atan2(math.sin(h), math.cos(h))) < 2e-3)

    inner()
    assert any(hits)


@given(ls=S.look_side(), pair=S.asc_desc_pair())
def test_look_side_and_pair(ls, pair):
    """look_side is in LOOK_SIDES; the pair is one ascending and one descending heading."""
    assert ls in conventions.LOOK_SIDES
    assert orbit_direction(pair[0]) == "ascending"
    assert orbit_direction(pair[1]) == "descending"


@given(g=S.dyadic_grids())
def test_dyadic_grid_centres_exact(g):
    """Dyadic grids have exactly representable centres x_j = x0 + (j + 1/2) dx (design D10)."""
    c = np.asarray(g.centres())
    j = np.tile(np.arange(g.nx), g.ny)
    i = np.repeat(np.arange(g.ny), g.nx)
    np.testing.assert_array_equal(c[:, 0], g.x0 + (j + 0.5) * g.dx)
    np.testing.assert_array_equal(c[:, 1], g.y0 + (i + 0.5) * g.dy)
    assert g.dy < 0


@given(data=st.data())
def test_scattered_pixels_mask_and_capacity(data):
    """scattered_pixels pads to capacity; the mask marks the first k points valid and the rest zero."""
    cap = data.draw(st.integers(1, 6))
    pix, m = data.draw(S.scattered_pixels(cap))
    assert pix.shape == (cap, 2) and m.shape == (cap,)
    k = int(m.sum())
    assert 1 <= k <= cap and bool(m[:k].all())
    assert not bool(jnp.any(pix[k:] != 0))


@given(e=S.epoch_sets(2, 6))
def test_epoch_sets_increasing_with_gaps(e):
    """epoch_sets are strictly increasing whole-day epochs with gaps of 1 to 40 days."""
    d = np.diff(np.asarray(e))
    assert np.all(d >= 1) and np.all(d <= 40) and 2 <= e.shape[0] <= 6


@given(m=S.masks(3, 4))
def test_masks_boolean_shape(m):
    """Masks are boolean of shape (epoch, pixel)."""
    assert m.dtype == jnp.bool_ and m.shape == (3, 4)


@given(p=S.provenances())
def test_provenances_valid(p):
    """Provenances carry at least one tag; a mix has more than one distinct tag."""
    assert len(p.tags) >= 1
    assert p.is_mixed == (len(set(p.tags)) > 1)
    assert all(isinstance(t, ProvenanceTag) for t in p.tags)


def test_provenances_cover_mixed_and_single():
    """Both mixed and single provenances are drawn."""
    seen = set()

    @given(p=S.provenances())
    def inner(p):
        seen.add(p.is_mixed)

    inner()
    assert seen == {True, False}


@given(a=S.dense_spd(4))
def test_dense_spd_is_spd(a):
    """dense_spd is symmetric with minimum eigenvalue >= 1 (A A^T + I)."""
    a = np.asarray(a)
    np.testing.assert_array_equal(a, a.T)
    assert np.linalg.eigvalsh(a).min() >= 1.0 - 1e-12


@given(s=S.stacks(), f=S.enu_fields())
def test_stacks_and_enu_fields_valid(s, f):
    """Stacks and enu_fields build consistent shapes with strictly increasing epochs."""
    assert isinstance(s, DisplacementStack) and isinstance(f, EnuStack)
    assert s.values.shape == s.spec.mask.shape
    assert f.values.shape == (*f.mask.shape, 3)
    assert np.all(np.diff(np.asarray(f.epochs)) > 0)


def test_non_smooth_strings_have_predicates():
    """Every declared non_smooth string in the registry has a predicate, a hand-placed and a margin point."""
    for e in ALL:
        for text in e.metadata.non_smooth:
            assert text in S.NON_SMOOTH
            assert text in S.NON_SMOOTH_ON_SET
            assert text in S.NON_SMOOTH_AT_MARGIN


@pytest.mark.parametrize("text", sorted(S.NON_SMOOTH))
def test_non_smooth_predicate_true_on_set_false_at_margin(text):
    """Predicate is True on the hand-placed set and False at exactly the margin for k = 1 and 2 (design section 4)."""
    on = S.NON_SMOOTH_ON_SET[text]()
    assert S.NON_SMOOTH[text](on, S.NON_SMOOTH_MARGIN[1])
    for k in (1, 2):
        d = S.NON_SMOOTH_MARGIN[k]
        at = S.NON_SMOOTH_AT_MARGIN[text](d)
        assert not S.NON_SMOOTH[text](at, d)
        assert S.NON_SMOOTH[text](at, 2 * d)  # the predicate is live just outside the margin


@pytest.mark.parametrize("entry", ALL, ids=[e.metadata.key for e in ALL])
@pytest.mark.parametrize("ad", [False, True])
def test_every_entry_has_subjects(entry, ad):
    """subjects(entry, ad) yields a Subject exposing metadata and a finite-valued (fn, args) pair for AD."""

    @given(sub=S.subjects(entry, ad=ad))
    def inner(sub):
        assert sub.metadata.key == entry.metadata.key
        assert sub.ad is not None
        fn, args = sub.ad
        out = jax.tree.leaves(fn(*args))
        assert out and all(bool(jnp.all(jnp.isfinite(o))) for o in out)

    inner()


def test_subjects_unknown_key_raises():
    """A key without a builder raises ValueError."""

    class _E:
        metadata = type("M", (), {"key": "nope.nothing"})()

    with pytest.raises(ValueError, match="no subject strategy"):
        S.subjects(_E())


@pytest.mark.parametrize(
    ("entry", "text"),
    [(e, t) for e in select(ad_mode="hvp") for t in e.metadata.non_smooth],
    ids=lambda x: str(getattr(getattr(x, "metadata", None), "key", x)),
)
def test_ad_subjects_respect_non_smooth_margin(entry, text):
    """ad=True draws satisfy every declared exclusion predicate at NON_SMOOTH_MARGIN[2] (design section 4)."""

    @given(sub=S.subjects(entry, ad=True))
    def inner(sub):
        assert not S.NON_SMOOTH[text](sub.inputs, S.NON_SMOOTH_MARGIN[2])

    inner()
