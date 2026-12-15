"""P04-C07 verification of satobs.noise.unwrap (design 3.8 and 7); no seed reference keys.

The mixture density integrates to one (trapezoid quadrature with the Gaussian tail beyond the box bounded and logged),
the posterior cycle probabilities equal an independent NumPy enumeration, the single-pixel log-odds equal the closed
form (DERIVED: log N(y - c; s^2) - log N(y; s^2) = (2 c y - c^2) / (2 s^2), which in phase radians is
(2 pi y - 2 pi^2) / s^2 with c = 2 pi), the component caps raise, and the cost at 6561 components is measured. The
AD cases live in ``tests/ad/noise/test_ad_unwrap.py`` (same fragment and harness; also gated by P04-C09). Synthetic data
only; the wavelength is read from the registry.
"""

import itertools
import math
import time
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import logsumexp
from scipy.special import erfc

from satobs.core.interfaces import ModelMetadata
from satobs.core.units import phase_to_los
from satobs.noise import unwrap as uw
from satobs.noise.dense import DenseCovariance
from satobs.noise.operator import AbstractNoiseOperator
from satobs.testing.provenance import reference
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.verification

F64 = "float64"
LAM = float(reference("sentinel1_cband.wavelength_m").value)  # VERIFIED registry leaf (m)
PC = "phase_increases_with_range"
LS = "away_from_satellite"
TWO_PI = 2.0 * math.pi
TERMS = ("independent_pixel_noise",)


def _cyc() -> float:
    return float(phase_to_los(jnp.asarray(TWO_PI), LAM, phase_convention=PC, los_sign=LS))


def _prior(k: int, p0: float = 0.6) -> np.ndarray:
    p = np.full(2 * k + 1, (1.0 - p0) / (2 * k))
    p[k] = p0
    return np.log(p)


def _mix(region, base, k=1):
    return uw.UnwrapErrorMixture(
        base=base,
        region=jnp.asarray(region),
        max_cycles=k,
        cycle_log_prior=jnp.asarray(_prior(k)),
        wavelength=LAM,
        phase_convention=PC,
        los_sign=LS,
    )


def _dense(c: np.ndarray) -> DenseCovariance:
    return DenseCovariance.from_matrix(jnp.asarray(c), terms=TERMS)


def _enumerate(y, c_mat, region, k, log_prior):
    """Independent NumPy float64 enumeration: offset vectors, joint log weights and the explicit n by S matrix A."""
    region = np.asarray(region)
    slots = [(e, int(r)) for e in range(region.shape[0]) for r in sorted(set(region[e].tolist()) - {-1})]
    npix = region.shape[1]
    a = np.zeros((region.size, len(slots)))
    for s, (e, r) in enumerate(slots):
        a[e * npix : (e + 1) * npix, s] = _cyc() * (region[e] == r)
    _, logdet = np.linalg.slogdet(c_mat)
    ks, vals = [], []
    for kk in itertools.product(range(-k, k + 1), repeat=len(slots)):
        r = y - a @ np.asarray(kk, dtype=float)
        quad = r @ np.linalg.solve(c_mat, r)
        ks.append(kk)
        vals.append(sum(log_prior[j + k] for j in kk) - 0.5 * (quad + logdet + region.size * math.log(TWO_PI)))
    return np.asarray(ks), np.asarray(vals), a


def _marginals(ks, logw, k):
    p = np.exp(logw - logw.max())
    p /= p.sum()
    return np.stack([[p[ks[:, s] == j].sum() for j in range(-k, k + 1)] for s in range(ks.shape[1])])


# ----------------------------------------------------------------------------------------------- normalization


def test_prior_weights_sum_to_one():
    """Weights sum to 1: logsumexp of the normalized log prior over the components is 0 to round-off."""
    for k, s in ((1, 1), (1, 3), (2, 2)):
        lp = jnp.asarray(_prior(k))
        comps = np.asarray(list(itertools.product(range(-k, k + 1), repeat=s)))
        lw = lp[comps + k].sum(axis=1)
        assert_roundoff(
            float(logsumexp(lw)), scale=1.0, n_ops=comps.shape[0], dtype=F64, label=f"log sum w K={k} S={s}"
        )


def _tail_bound(sd: np.ndarray, half: np.ndarray, region, k) -> float:
    """Return the mass bound outside ``|y_i| <= half_i``: sum of w_k erfc((half - |c k|) / (sd sqrt 2))."""
    cyc = abs(_cyc())
    total = 0.0
    for kk in range(-k, k + 1):
        w = math.exp(_prior(k)[kk + k])
        shift = abs(kk) * cyc
        total += w * float(np.sum(erfc((half - shift) / (sd * math.sqrt(2.0)))))
    return total


def test_mixture_integrates_to_one_one_dimension():
    """One pixel, one slot: trapezoid quadrature of exp(log_prob) is 1; the Gaussian tail bound is logged."""
    sd = 0.3 * abs(_cyc())
    mix = _mix([[0]], _dense(np.array([[sd * sd]])))
    half = abs(_cyc()) + 10.0 * sd
    npts = 4001
    grid = np.linspace(-half, half, npts)
    f = jax.jit(jax.vmap(lambda v: jnp.exp(mix.log_prob(v[None]))))
    integral = float(np.trapezoid(np.asarray(f(jnp.asarray(grid))), grid))
    tail = _tail_bound(np.array([sd]), np.array([half]), [[0]], 1)
    assert_roundoff(tail, scale=1.0, n_ops=1, dtype=F64, label="1-D Gaussian tail beyond the box (bound)")
    assert_roundoff(
        max(abs(integral - 1.0) - tail, 0.0), scale=1.0, n_ops=npts, dtype=F64, label="1-D integral minus 1"
    )


@pytest.mark.parametrize("region", [[[0, 0]], [[0, 1]]], ids=["one_slot", "two_slots"])
def test_mixture_integrates_to_one_two_pixels(region):
    """Two correlated pixels with one shared slot or two slots: 2-D trapezoid integral is 1 within the tail bound."""
    sd = 0.3 * abs(_cyc())
    c = sd * sd * np.array([[1.0, 0.6], [0.6, 1.0]])
    mix = _mix(region, _dense(c))
    half = abs(_cyc()) + 10.0 * sd
    npts = 301
    g = np.linspace(-half, half, npts)
    xx, yy = np.meshgrid(g, g, indexing="ij")
    pts = jnp.asarray(np.stack([xx.ravel(), yy.ravel()], axis=1))
    vals = np.asarray(jax.jit(jax.vmap(lambda v: jnp.exp(mix.log_prob(v))))(pts)).reshape(npts, npts)
    integral = float(np.trapezoid(np.trapezoid(vals, g, axis=1), g))
    tail = _tail_bound(np.sqrt(np.diag(c)), np.full(2, half), region, 1)
    assert_roundoff(tail, scale=1.0, n_ops=1, dtype=F64, label=f"2-D Gaussian tail beyond the box (bound) {region}")
    assert_roundoff(
        max(abs(integral - 1.0) - tail, 0.0),
        scale=1.0,
        n_ops=npts * npts,
        dtype=F64,
        label=f"2-D integral minus 1 {region}",
    )


# ----------------------------------------------------------------------------------------------- posterior


def test_two_pixel_analytic_posterior():
    """Two pixels, two slots, offsets in {-1, 0, 1}: posterior_cycles equals the independent enumeration."""
    sd = 0.25 * abs(_cyc())
    c = sd * sd * np.array([[1.0, 0.4], [0.4, 1.5]])
    mix = _mix([[0, 1]], _dense(c))
    y = np.array([0.8 * _cyc(), -0.2 * _cyc()])
    ks, logw, _ = _enumerate(y, c, [[0, 1]], 1, _prior(1))
    want = _marginals(ks, logw, 1)
    got = np.asarray(mix.posterior_cycles(jnp.asarray(y)))
    assert_array_roundoff(got, want, n_ops=64, dtype=F64, label="two-pixel posterior cycles vs enumeration")
    joint = np.exp(np.asarray(mix.component_log_weights(jnp.asarray(y))) - float(mix.log_prob(jnp.asarray(y))))
    assert_array_roundoff(
        joint,
        np.exp(logw - logw.max()) / np.exp(logw - logw.max()).sum(),
        n_ops=64,
        dtype=F64,
        label="joint posterior vs enumeration",
    )


@pytest.mark.parametrize("y_frac", [-0.4, 0.2, 0.55, 0.9])
def test_single_pixel_log_odds_closed_form(y_frac):
    """Check log P(k=1|y) - log P(k=0|y) = log(w1/w0) + (2 c y - c^2) / (2 s^2) (DERIVED, see module docstring)."""
    sd = 0.2 * abs(_cyc())
    mix = _mix([[0]], _dense(np.array([[sd * sd]])))
    cyc = _cyc()
    y = y_frac * cyc
    post = np.asarray(mix.posterior_cycles(jnp.asarray([y])))[0]
    lp = _prior(1)
    want = lp[2] - lp[1] + (2.0 * cyc * y - cyc * cyc) / (2.0 * sd * sd)
    got = math.log(post[2]) - math.log(post[1])
    assert_roundoff(got - want, scale=abs(want) + 1.0, n_ops=16, dtype=F64, label=f"log-odds k=1 vs 0 at y={y_frac} c")
    phase = float(y * 4.0 * math.pi / LAM)  # los_to_phase of the same displacement (p = +1 here)
    s_phase = sd * 4.0 * math.pi / LAM
    want_phase = lp[2] - lp[1] + (TWO_PI * phase - 2.0 * math.pi**2) / s_phase**2
    assert_roundoff(
        got - want_phase, scale=abs(want) + 1.0, n_ops=16, dtype=F64, label=f"log-odds in phase radians y={y_frac} c"
    )


def test_small_noise_limit_is_the_nearest_cycle():
    """Diagnostic: as sigma shrinks the posterior mass tends to the one-hot of the nearest cycle."""
    y = 0.9 * _cyc()
    masses = []
    for frac in (0.4, 0.2, 0.1, 0.05):
        sd = frac * abs(_cyc())
        mix = _mix([[0]], _dense(np.array([[sd * sd]])))
        post = np.asarray(mix.posterior_cycles(jnp.asarray([y])))[0]
        masses.append(post[2])
        lp = _prior(1)
        odds = lp[2] - lp[1] + (2.0 * _cyc() * y - _cyc() ** 2) / (2.0 * sd * sd)
        assert 1.0 - post[2] <= 2.0 * math.exp(-odds)  # the other two cycles are bounded by the k=0 odds
    assert all(b >= a for a, b in itertools.pairwise(masses))
    assert 1.0 - masses[-1] < 1e-12

    # ----------------------------------------------------------------------------------------------- caps and map A

    """Raise at construction above S_MAX = 8 slots or above 6561 components; 8 slots with K=1 is accepted."""
    """Raise at construction above S_MAX = 8 slots or above 6561 components; 8 slots with K=1 is accepted."""
    base9 = _dense(np.eye(9) * 1e-4)
    with pytest.raises(ValueError, match="slots"):
        _mix(np.arange(9)[None, :], base9)
    with pytest.raises(ValueError, match="6561"):
        _mix(np.arange(8)[None, :], _dense(np.eye(8) * 1e-4), k=2)
    ok = _mix(np.arange(8)[None, :], _dense(np.eye(8) * 1e-4), k=1)
    assert ok.n_slots == 8


def test_prior_normalization_checked():
    """An unnormalized log prior raises at construction; a normalized one is accepted."""
    with pytest.raises(ValueError, match="normalized"):
        uw.UnwrapErrorMixture(
            base=_dense(np.eye(2) * 1e-4),
            region=jnp.asarray([[0, 1]]),
            max_cycles=1,
            cycle_log_prior=jnp.log(jnp.asarray([0.2, 0.5, 0.2])),
            wavelength=LAM,
            phase_convention=PC,
            los_sign=LS,
        )
    assert _mix([[0, 1]], _dense(np.eye(2) * 1e-4)).n_slots == 2


def test_map_A_hand_case():
    """Two interferograms, two regions: the hand-written A (n by S) with one cycle equal to phase_to_los(2 pi)."""
    region = [[0, 0, 1], [0, 1, 1]]
    mix = _mix(region, _dense(np.eye(6) * 1e-4))
    cyc = float(phase_to_los(jnp.asarray(TWO_PI), LAM, phase_convention=PC, los_sign=LS))
    hand = cyc * np.array(
        [
            [1, 0, 0, 0],
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [0, 0, 0, 1],
        ],
        dtype=float,
    )
    assert mix.slots == ((0, 0), (0, 1), (1, 0), (1, 1))
    assert mix.offset_map().shape == (6, 4)
    assert_array_roundoff(np.asarray(mix.offset_map()), hand, n_ops=2, dtype=F64, label="hand-written A")
    assert_roundoff(cyc - LAM / 2.0, scale=LAM, n_ops=2, dtype=F64, label="one cycle is lambda / 2 in LOS for p = +1")


# ----------------------------------------------------------------------------------------------- cost


class _Counting(AbstractNoiseOperator):
    """Dense base that counts ``solve`` calls (eager only), to verify the S + 1 solves of the quadratic expansion."""

    inner: DenseCovariance
    counter: list[int]

    metadata: ClassVar[ModelMetadata] = DenseCovariance.metadata  # pyright: ignore[reportIncompatibleVariableOverride]  # why: test double

    @property
    def size(self) -> int:
        return self.inner.size

    @property
    def included_error_terms(self) -> tuple[str, ...]:
        return self.inner.included_error_terms

    @property
    def is_exact_logdet(self) -> bool:
        return True

    def matvec(self, x):
        return self.inner.matvec(x)

    def solve(self, x):
        self.counter[0] += 1
        return self.inner.solve(x)

    def logdet(self):
        return self.inner.logdet()

    def sample(self, key):
        return self.inner.sample(key)

    def dense(self):
        return self.inner.dense()


def _max_case(n_per: int, seed: int):
    rng = np.random.default_rng(seed)
    n = 2 * n_per
    a = rng.normal(size=(n, n))
    c = 1e-6 * (a @ a.T / n + np.eye(n))
    region = np.stack([np.arange(n_per) * 4 // n_per] * 2)  # two interferograms of four regions: S = 8
    y = rng.normal(size=n) * 1e-3 + _cyc() * rng.integers(-1, 2, size=n)
    return region, c, y


@pytest.mark.slow
def test_log_prob_at_max_components():
    """Check S = 8, K = 1 (6561 components), n = 64 against the NumPy loop; S + 1 base solves; nine slots raise."""
    region, c, y = _max_case(32, 11)
    counter = [0]
    base = _Counting(inner=_dense(c), counter=counter)
    mix = _mix(region, base)
    assert mix.n_slots == 8
    t0 = time.perf_counter()
    got_lp = float(mix.log_prob(jnp.asarray(y)))
    got_post = np.asarray(mix.posterior_cycles(jnp.asarray(y)))
    wall = time.perf_counter() - t0
    solves = counter[0] // 2  # log_prob and posterior_cycles each make one pass
    assert counter[0] == 2 * (mix.n_slots + 1)
    t1 = time.perf_counter()
    ks, logw, _ = _enumerate(y, c, region, 1, _prior(1))
    loop_wall = time.perf_counter() - t1
    assert ks.shape[0] == 6561
    ref_lp = float(logsumexp(jnp.asarray(logw)))
    assert_roundoff(
        got_lp - ref_lp,
        scale=abs(ref_lp) + 1.0,
        n_ops=64 * 64,
        dtype=F64,
        label=f"log_prob 6561 components (wall {wall:.2f} s, loop {loop_wall:.2f} s, {solves} solves per call)",
    )
    assert_array_roundoff(
        got_post, _marginals(ks, logw, 1), n_ops=64 * 64, dtype=F64, label="posterior_cycles 6561 components"
    )
    with pytest.raises(ValueError, match="slots"):
        _mix(np.stack([np.arange(32) * 9 // 32]), _dense(np.eye(32) * 1e-4))


@pytest.mark.slow
def test_log_prob_at_max_components_n1024():
    """Check n = 1024 with 6561 components completes (wall logged) and equals the quadratic expansion in NumPy."""
    region, c, y = _max_case(512, 12)
    mix = _mix(region, _dense(c))
    t0 = time.perf_counter()
    got = float(mix.log_prob(jnp.asarray(y)))
    wall = time.perf_counter() - t0
    a = np.asarray(mix.offset_map())
    ci_y, ci_a = np.linalg.solve(c, y), np.linalg.solve(c, a)
    q0, g, gram = y @ ci_y, a.T @ ci_y, a.T @ ci_a
    _, logdet = np.linalg.slogdet(c)
    ks = np.asarray(list(itertools.product((-1, 0, 1), repeat=8)), dtype=float)
    quad = q0 - 2.0 * ks @ g + np.einsum("ms,st,mt->m", ks, gram, ks)
    lw = _prior(1)[(ks + 1).astype(int)].sum(axis=1)
    want = float(logsumexp(jnp.asarray(lw - 0.5 * (quad + logdet + 1024 * math.log(TWO_PI)))))
    assert_roundoff(
        got - want,
        scale=abs(want) + 1.0,
        n_ops=1024 * 1024,
        dtype=F64,
        label=f"log_prob n=1024, 6561 components (wall {wall:.2f} s)",
    )
