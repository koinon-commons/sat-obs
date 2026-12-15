"""Unit tests of satobs.noise.unwrap (phase-04 design 3.8): construction, slots, the map A, density and posteriors.

Synthetic data only. The wavelength is read from ``reference('sentinel1_cband.wavelength_m')``. The independent
reference is a NumPy float64 loop over all offset vectors with explicit ``A`` (a separate code path).
"""

import itertools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from satobs.core.interfaces import AbstractCovarianceOperator
from satobs.core.units import phase_to_los
from satobs.noise import unwrap as uw
from satobs.noise.dense import DenseCovariance
from satobs.testing.provenance import reference
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

DTYPE = "float64"
LAM = float(reference("sentinel1_cband.wavelength_m").value)  # VERIFIED registry leaf (m)
PC = "phase_increases_with_range"
LS = "away_from_satellite"
TWO_PI = 2.0 * np.pi


def _prior(k: int, p0: float = 0.6) -> np.ndarray:
    """Return the normalized prior over 2k+1 offsets: mass p0 on zero, the rest shared equally."""
    p = np.full(2 * k + 1, (1.0 - p0) / (2 * k))
    p[k] = p0
    return np.log(p)


def _spd(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    return a @ a.T / n + 0.5 * np.eye(n)


def _make(region: np.ndarray, *, k: int = 1, seed: int = 0, p0: float = 0.6, lam: float = LAM, los: str = LS):
    region = np.asarray(region)
    n = region.size
    c = _spd(n, seed) * 1e-4
    base = DenseCovariance.from_matrix(jnp.asarray(c), terms=("independent_pixel_noise",))
    mix = uw.UnwrapErrorMixture(
        base=base,
        region=jnp.asarray(region),
        max_cycles=k,
        cycle_log_prior=jnp.asarray(_prior(k, p0)),
        wavelength=lam,
        phase_convention=PC,
        los_sign=los,
    )
    return mix, c


def _cycle_metres(lam: float = LAM) -> float:
    return float(phase_to_los(jnp.asarray(TWO_PI), lam, phase_convention=PC, los_sign=LS))


def _slots(region: np.ndarray) -> list[tuple[int, int]]:
    return [(e, int(r)) for e in range(region.shape[0]) for r in sorted(set(region[e].tolist()) - {-1})]


def reference_components(
    y: np.ndarray, c_mat: np.ndarray, region: np.ndarray, k: int, log_prior: np.ndarray, lam: float
):
    """Independent enumeration: (offset vectors, log w_k + log N(y - A k; 0, C)) with an explicit n by S matrix A."""
    slots = _slots(region)
    n = region.size
    a = np.zeros((n, len(slots)))
    cyc = _cycle_metres(lam)
    for s, (e, r) in enumerate(slots):
        for p in range(region.shape[1]):
            if region[e, p] == r:
                a[e * region.shape[1] + p, s] = cyc
    sign, logdet = np.linalg.slogdet(c_mat)
    assert sign > 0
    ks, vals = [], []
    for kk in itertools.product(range(-k, k + 1), repeat=len(slots)):
        kv = np.asarray(kk, dtype=float)
        r = y - a @ kv
        quad = r @ np.linalg.solve(c_mat, r)
        lw = sum(log_prior[j + k] for j in kk)
        ks.append(kk)
        vals.append(lw - 0.5 * (quad + logdet + n * np.log(TWO_PI)))
    return np.asarray(ks), np.asarray(vals), a


def _lse(v: np.ndarray) -> float:
    m = float(np.max(v))
    return m + float(np.log(np.sum(np.exp(v - m))))


REGION_A = np.array([[-1, 0, 0, 1], [2, -1, 2, -1]])  # slots (0,0), (0,1), (1,2)


def test_slots_are_enumerated_per_interferogram_and_region():
    """Slots are (epoch, region) pairs in epoch-major sorted order; -1 never forms a slot."""
    mix, _ = _make(REGION_A)
    assert mix.slots == ((0, 0), (0, 1), (1, 2))
    assert mix.n_slots == 3


def test_offset_map_values_and_zero_rows():
    """A[(e, p), s] = c on the pixels of region r in epoch e; pixels with label -1 have all-zero rows."""
    mix, _ = _make(REGION_A)
    a = np.asarray(mix.offset_map())
    cyc = _cycle_metres()
    want = np.zeros((8, 3))
    want[1, 0] = want[2, 0] = cyc
    want[3, 1] = cyc
    want[4, 2] = want[6, 2] = cyc
    assert a.shape == (8, 3)
    assert_array_roundoff(a, want, n_ops=2, dtype=DTYPE, label="offset map A against hand matrix")
    assert np.all(a[[0, 5, 7]] == 0.0)


def test_cycle_metres_follow_the_phase_convention():
    """One cycle is units.phase_to_los(2 pi) and flips sign with the convention; it scales with the wavelength."""
    a, _ = _make(REGION_A)
    b, _ = _make(REGION_A, lam=2.0 * LAM)
    assert_roundoff(
        float(b.cycle_metres) - 2.0 * float(a.cycle_metres),
        scale=float(b.cycle_metres),
        n_ops=2,
        dtype=DTYPE,
        label="cycle scales with wavelength",
    )
    flipped, _ = _make(REGION_A, los="toward_satellite")
    assert float(flipped.cycle_metres) == -float(a.cycle_metres)


@pytest.mark.parametrize(("region", "k"), [(REGION_A, 1), (np.array([[0, 0, 1]]), 2), (np.array([[0, 0], [0, 0]]), 1)])
def test_log_prob_matches_independent_enumeration(region, k):
    """log_prob and component_log_weights equal the NumPy loop over all (2K+1)^S offset vectors."""
    mix, c = _make(region, k=k, seed=3)
    rng = np.random.default_rng(5)
    y = rng.normal(size=region.size) * 0.02 + 0.5 * _cycle_metres() * rng.integers(-1, 2, size=region.size)
    _, ref, _ = reference_components(y, c, region, k, _prior(k), LAM)
    got = np.asarray(mix.component_log_weights(jnp.asarray(y)))
    assert got.shape == ref.shape
    assert_array_roundoff(got, ref, n_ops=4 * region.size**2, dtype=DTYPE, label="component log weights vs enumeration")
    assert_roundoff(
        float(mix.log_prob(jnp.asarray(y))) - _lse(ref),
        scale=abs(_lse(ref)) + 1.0,
        n_ops=4 * region.size**2,
        dtype=DTYPE,
        label="log_prob vs enumeration",
    )


def test_posterior_cycles_rows_sum_to_one_and_match_enumeration():
    """posterior_cycles is the per-slot marginal of the component posterior; each slot row sums to 1."""
    mix, c = _make(REGION_A, seed=2)
    y = np.random.default_rng(8).normal(size=8) * 0.03
    ks, ref, _ = reference_components(y, c, REGION_A, 1, _prior(1), LAM)
    post = np.exp(ref - _lse(ref))
    want = np.stack([[post[ks[:, s] == j].sum() for j in (-1, 0, 1)] for s in range(3)])
    got = np.asarray(mix.posterior_cycles(jnp.asarray(y)))
    assert got.shape == (3, 3)
    assert_array_roundoff(got, want, n_ops=64, dtype=DTYPE, label="posterior cycles vs enumeration")
    assert_array_roundoff(got.sum(axis=1), np.ones(3), n_ops=64, dtype=DTYPE, label="posterior rows sum to one")


def test_no_slots_is_the_gaussian_base():
    """With every label -1 there is one component and log_prob is the Gaussian log density of the base."""
    region = np.full((2, 3), -1)
    mix, c = _make(region)
    y = np.random.default_rng(1).normal(size=6) * 0.01
    want = -0.5 * (y @ np.linalg.solve(c, y) + np.linalg.slogdet(c)[1] + 6 * np.log(TWO_PI))
    assert mix.n_slots == 0
    assert mix.posterior_cycles(jnp.asarray(y)).shape == (0, 3)
    assert_roundoff(
        float(mix.log_prob(jnp.asarray(y))) - want, scale=abs(want), n_ops=40, dtype=DTYPE, label="gaussian limit"
    )


def test_jit_with_module_and_data_as_arguments():
    """The module is a pytree: eqx.filter_jit takes it as an argument and agrees with the eager value."""
    mix, _ = _make(REGION_A)
    y = jnp.asarray(np.random.default_rng(2).normal(size=8) * 0.02)
    eager = float(mix.log_prob(y))
    jitted = float(eqx.filter_jit(lambda m, v: m.log_prob(v))(mix, y))
    assert_roundoff(jitted - eager, scale=abs(eager), n_ops=64, dtype=DTYPE, label="jit vs eager")


def test_is_a_mixture_not_a_covariance_operator():
    """Metadata: key, terms; not an AbstractCovarianceOperator (design 3.8)."""
    mix, _ = _make(REGION_A)
    assert not isinstance(mix, AbstractCovarianceOperator)
    assert mix.metadata.key == "noise.unwrap_mixture"
    assert mix.included_error_terms == ("unwrapping_error",)
    assert set(mix.metadata.ad_modes) == {"jvp", "vjp", "hvp"}
    assert "base sill=0: component densities degenerate" in mix.metadata.non_smooth


def test_tracer_region_raises_clear_error():
    """Slots are enumerated outside jit: a traced region raises a ValueError naming the region."""
    mix, _ = _make(REGION_A)

    def build(region):
        return uw.UnwrapErrorMixture(
            base=mix.base,
            region=region,
            max_cycles=1,
            cycle_log_prior=mix.cycle_log_prior,
            wavelength=LAM,
            phase_convention=PC,
            los_sign=LS,
        )

    with pytest.raises(ValueError, match="region"):
        jax.jit(build)(jnp.asarray(REGION_A))


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        ({"region": jnp.zeros((2, 3), dtype=int)}, "region"),
        ({"region": jnp.full((2, 4), -2)}, "-1"),
        ({"max_cycles": -1}, "max_cycles"),
        ({"cycle_log_prior": jnp.zeros(2)}, "cycle_log_prior"),
        ({"cycle_log_prior": jnp.log(jnp.asarray([0.3, 0.3, 0.3]))}, "normalized"),
        ({"wavelength": 0.0}, "wavelength"),
        ({"phase_convention": "nonsense"}, "phase_convention"),
        ({"los_sign": "nonsense"}, "los_sign"),
    ],
)
def test_construction_errors(mutate, match):
    """Invalid shapes, labels, prior and conventions raise ValueError naming the argument."""
    mix, _ = _make(REGION_A)
    args = {
        "base": mix.base,
        "region": jnp.asarray(REGION_A),
        "max_cycles": 1,
        "cycle_log_prior": jnp.asarray(_prior(1)),
        "wavelength": LAM,
        "phase_convention": PC,
        "los_sign": LS,
    } | mutate
    with pytest.raises(ValueError, match=match):
        uw.UnwrapErrorMixture(**args)


def test_base_must_be_a_noise_operator():
    """A non-operator base raises TypeError."""
    with pytest.raises(TypeError, match="base"):
        uw.UnwrapErrorMixture(
            base=jnp.eye(8),  # type: ignore[arg-type]  # why: negative control
            region=jnp.asarray(REGION_A),
            max_cycles=1,
            cycle_log_prior=jnp.asarray(_prior(1)),
            wavelength=LAM,
            phase_convention=PC,
            los_sign=LS,
        )


def test_limits_are_the_design_constants():
    """S_MAX = 8 and the component cap 3^8 = 6561 (design 3.8)."""
    assert uw.S_MAX == 8
    assert uw.MAX_COMPONENTS == 6561
