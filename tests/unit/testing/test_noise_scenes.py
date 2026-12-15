"""Unit tests for satobs.testing.noise_scenes (design phase-04 sections 5.3, 10, 11; no reference key).

Synthetic data only. The conditioning self-test measures cond(C) of every drawn kernel subject and asserts the
stated guard (cond at most ``COND_MAX``, design section 5.3); ``with_noise`` is the only way synthetic noise reaches
a scene (design section 11).
"""

import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from satobs.core.interfaces import DisplacementStack, Provenance, ProvenanceTag
from satobs.testing import noise_scenes as ns
from satobs.testing import scenes
from satobs.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff, unit_roundoff

pytestmark = pytest.mark.unit

_DTYPE = "float64"


def test_lattice_pixels_row_major_x_fastest():
    """Pixel index is iy * nx + ix with columns (x, y) and the stated spacing (grid convention of Phase 01)."""
    p = np.asarray(ns.lattice_pixels(2, 3, 2.0))
    assert p.shape == (6, 2)
    assert p[0].tolist() == [0.0, 0.0]
    assert p[2].tolist() == [4.0, 0.0]
    assert p[3].tolist() == [0.0, 2.0]


@pytest.mark.parametrize(("ny", "nx", "spacing"), [(0, 3, 1.0), (3, 0, 1.0), (2, 2, 0.0), (2, 2, -1.0)])
def test_lattice_pixels_rejects_bad_shape(ny, nx, spacing):
    """Empty lattices and non-positive spacings raise ValueError."""
    with pytest.raises(ValueError, match="lattice"):
        ns.lattice_pixels(ny, nx, spacing)


def test_jittered_pixels_bounds_and_shape_check():
    """Jitter fractions beyond JITTER_MAX or of the wrong shape raise; valid ones move points by jitter * spacing."""
    base = np.asarray(ns.lattice_pixels(2, 2, 3.0))
    j = np.full((4, 2), ns.JITTER_MAX)
    moved = np.asarray(ns.jittered_pixels(2, 2, 3.0, j))
    assert_array_roundoff(moved - base, np.full((4, 2), ns.JITTER_MAX * 3.0), n_ops=2, dtype=_DTYPE, label="jitter")
    with pytest.raises(ValueError, match="jitter"):
        ns.jittered_pixels(2, 2, 3.0, np.full((4, 2), ns.JITTER_MAX * 2.0))
    with pytest.raises(ValueError, match="jitter"):
        ns.jittered_pixels(2, 2, 3.0, np.zeros((3, 2)))


def test_exponential_covariance_diag_and_symmetry():
    """C_ii = sill + nugget and C_ij = sill exp(-|h| / range) (Hanssen 2001 exponential form), symmetric."""
    pts = np.asarray(ns.lattice_pixels(2, 2, 1.0))
    c = ns.exponential_covariance(pts, sill=2.0, range_=1.5, nugget=0.5)
    assert_array_roundoff(np.diag(c), np.full(4, 2.5), n_ops=2, dtype=_DTYPE, label="diag")
    want = 2.0 * np.exp(-1.0 / 1.5)
    assert_roundoff(abs(float(c[0, 1]) - want), scale=2.0, n_ops=8, dtype=_DTYPE, label="c01 vs closed form")
    assert_array_roundoff(c, c.T, n_ops=1, dtype=_DTYPE, label="symmetry")


@pytest.mark.parametrize(
    "kwargs", [{"sill": 0.0, "range_": 1.0}, {"sill": 1.0, "range_": 0.0}, {"sill": 1.0, "range_": 1.0, "nugget": -1.0}]
)
def test_exponential_covariance_rejects_bad_parameters(kwargs):
    """Non-positive sill or range and negative nugget raise ValueError."""
    with pytest.raises(ValueError, match=r"positive|negative"):
        ns.exponential_covariance(np.zeros((2, 2)), **kwargs)


def test_condition_number_of_known_matrix():
    """Cond of diag(1, 4, 100) is 100 (ratio of extreme eigenvalues of an SPD matrix)."""
    c = ns.condition_number(np.diag([1.0, 4.0, 100.0]))
    assert_roundoff(abs(c - 100.0), scale=100.0, n_ops=8, dtype=_DTYPE, label="cond of diagonal")


def test_condition_number_rejects_non_spd():
    """A matrix with a non-positive eigenvalue has no SPD condition number: ValueError."""
    with pytest.raises(ValueError, match="positive definite"):
        ns.condition_number(np.diag([1.0, 0.0]))


@given(draw=ns.noise_draws())
def test_noise_draws_respect_spec(draw):
    """Every drawn size, range, sill and nugget lies in the stated DrawSpec intervals."""
    spec = ns.DEFAULT_SPEC
    assert 2 <= draw.ny * draw.nx <= spec.max_n
    assert 1 <= draw.n_epoch <= spec.max_epochs
    lo, hi = spec.range_spacings
    assert lo * draw.spacing <= draw.range_ <= hi * draw.spacing * (1.0 + unit_roundoff(_DTYPE))
    assert spec.sill[0] <= draw.sill <= spec.sill[1]
    assert 0.0 <= draw.nugget_ratio <= spec.nugget_ratio_max


@given(subject=ns.conditioned_kernels())
def test_conditioning_guard_self_test(subject):
    """Section 5.3 guard: every drawn kernel subject has measured cond(C) at most COND_MAX; the value is logged."""
    cond = ns.condition_number(subject.covariance)
    assert subject.cond == cond
    assert_positive([ns.COND_MAX - cond], scale=ns.COND_MAX, label="cond margin to COND_MAX")


def test_conditioning_guard_at_extreme_corner():
    """The most ill-conditioned corner of the spec (6 x 6, longest range, no nugget, maximal jitter) obeys COND_MAX."""
    spec = ns.DEFAULT_SPEC
    side = int(np.sqrt(spec.max_n))
    assert side * side == spec.max_n
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(20):
        j = rng.choice([-ns.JITTER_MAX, ns.JITTER_MAX], size=(spec.max_n, 2))
        pts = np.asarray(ns.jittered_pixels(side, side, 1.0, j))
        c = ns.exponential_covariance(pts, sill=1.0, range_=spec.range_spacings[1])
        worst = max(worst, ns.condition_number(c))
    assert_positive([ns.COND_MAX - worst], scale=ns.COND_MAX, label="worst corner cond margin")


@given(spd=ns.conditioned_spd(6))
def test_conditioned_spd_is_symmetric_with_target_cond(spd):
    """conditioned_spd returns an exactly symmetric SPD matrix whose cond is at most COND_MAX and near the target."""
    c, target = spd
    assert_array_roundoff(c, c.T, n_ops=1, dtype=_DTYPE, label="spd symmetry")
    cond = ns.condition_number(c)
    assert_positive([ns.COND_MAX - cond], scale=ns.COND_MAX, label="spd cond margin")
    rel = abs(cond - target) / target
    assert_roundoff(rel, scale=1.0, n_ops=6 * 6 * 6 * int(max(1.0, target)), dtype=_DTYPE, label="spd cond vs target")


def test_config_hash_deterministic_and_sensitive():
    """The config hash is order-insensitive, stable, and changes when any value changes."""
    a = ns.config_hash({"x": 1, "y": [1, 2]})
    assert a == ns.config_hash({"y": [1, 2], "x": 1})
    assert a != ns.config_hash({"x": 2, "y": [1, 2]})
    assert len(a) == ns.CONFIG_HASH_LENGTH


def _stack(n_epoch=2, ny=2, nx=2, mask=None):
    pix = ns.lattice_pixels(ny, nx, 1.0)
    return ns.zero_stack(pix, jnp.arange(n_epoch, dtype=float), mask=mask, config="unit")


def test_zero_stack_is_synthetic_zero():
    """zero_stack gives zero values, an all-valid default mask, SYNTHETIC provenance tagged analytic:<config>."""
    s = _stack()
    assert isinstance(s, DisplacementStack)
    assert s.provenance.tags == (ProvenanceTag.SYNTHETIC,)
    assert s.provenance.source == "analytic:unit"
    assert bool(jnp.all(s.spec.mask))
    assert float(jnp.abs(s.values).max()) == 0.0


def test_with_noise_adds_on_valid_pixels_and_tags_generated():
    """with_noise adds noise on valid entries only; provenance is SYNTHETIC with source generated:<config_hash>."""
    mask = jnp.asarray([[True, False, True, True], [True, True, False, True]])
    s = _stack(mask=mask)
    noise = jnp.arange(1.0, 9.0).reshape(2, 4)
    cfg = {"seed": 3, "model": "unit"}
    out = ns.with_noise(s, noise, config=cfg)
    assert out.provenance.tags == (ProvenanceTag.SYNTHETIC,)
    assert out.provenance.source == f"generated:{ns.config_hash(cfg)}"
    want = jnp.where(mask, noise, 0.0)
    assert_array_roundoff(out.values, want, n_ops=1, dtype=_DTYPE, label="noise added where valid")
    assert float(out.values[0, 1]) == 0.0
    assert not out.provenance.is_mixed


def test_with_noise_rejects_shape_and_non_synthetic():
    """A mis-shaped noise array raises, and so does a stack that is not purely SYNTHETIC (no relabelling of data)."""
    s = _stack()
    with pytest.raises(ValueError, match="shape"):
        ns.with_noise(s, jnp.zeros((3, 4)), config={})
    measured = scenes.relabel_provenance(s, scenes.tagged_provenance(ProvenanceTag.MEASURED))
    with pytest.raises(ValueError, match="SYNTHETIC"):
        ns.with_noise(measured, jnp.zeros((2, 4)), config={})
    mixed = scenes.relabel_provenance(
        s,
        Provenance.combine(
            scenes.tagged_provenance(ProvenanceTag.SYNTHETIC), scenes.tagged_provenance(ProvenanceTag.MEASURED)
        ),
    )
    with pytest.raises(ValueError, match="SYNTHETIC"):
        ns.with_noise(mixed, jnp.zeros((2, 4)), config={})


@given(st.integers(1, 3), st.integers(1, 3))
def test_with_noise_preserves_spec(ne, ny):
    """with_noise changes values and provenance only: the spec (pixels, epochs, mask) is untouched."""
    s = _stack(n_epoch=ne, ny=ny, nx=2)
    out = ns.with_noise(s, jnp.ones((ne, ny * 2)), config={"ne": ne})
    for a, b in ((out.spec.pixels, s.spec.pixels), (out.spec.epochs, s.spec.epochs), (out.spec.mask, s.spec.mask)):
        assert bool(jnp.array_equal(a, b))
    assert (out.spec.los_sign, out.spec.reference_pixel, out.spec.reference_epoch) == (
        s.spec.los_sign,
        s.spec.reference_pixel,
        s.spec.reference_epoch,
    )
