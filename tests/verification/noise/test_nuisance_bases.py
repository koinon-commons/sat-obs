"""P04-C04 verification of the nuisance bases ``OrbitalRamp`` and ``StratifiedDelay`` (phase-04 design 3.5 and 7).

No reference key. Companion of ``test_nuisance_marginal.py`` (which uses a local polynomial basis for the generic
checks of ``marginal_covariance``); the cases here use the real classes.

* Hand cases: the design columns of a 3 by 3 lattice and of an irregular tile are written out by hand, as are the
  columns of a three-pixel height profile (a literal table, not computed by the code under test).
* Normalization invariance: shifting and scaling the tile leaves the ramp design and the marginal covariance unchanged
  when the prior is expressed on the normalized coefficients; the same shift changes a raw (unnormalized) polynomial
  design by far more than round-off (negative control, so the test would catch a missing normalization). Scaling the
  heights by ``c`` together with the prior variance of the ``k``-th column by ``c^(-2k)`` leaves the stratified marginal
  unchanged.
* Marginalization against explicit joint inversion for ramp, stratified and both stacked: model ``y = G m + A b + e``,
  ``e ~ N(0, C)``, ``b ~ N(0, S)``, ``m`` flat. Route (a) joint normal equations in ``(m, b)`` with prior ``S^-1``;
  route (b) GLS with ``marginal_covariance(C, basis).solve``. The ``m`` estimate, its covariance (inverse Schur
  complement), the log determinant (block elimination of the joint Hessian against the determinant lemma) and the
  profile quadratic form agree to round-off for the dense base. The ``TurbulenceOnGrid`` base of the design is NOT
  covered here: its CG ``solve`` returns a wrong solution for unit-vector right-hand sides (see the wave report), so
  that route is deferred until the turbulence worker fixes it.

Floating checks go through ``satobs.testing.tolerances``, which logs the absolute defect, the reference magnitude,
dtype and ``n_ops`` of each. No test calls ``transform``.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy and equinox signatures (docs/decisions/tooling.md)
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from satobs.noise.dense import DenseCovariance
from satobs.noise.lowrank import AbstractNuisanceBasis, LowRankPlusBase, marginal_covariance
from satobs.noise.operator import AbstractNoiseOperator
from satobs.noise.ramp import OrbitalRamp
from satobs.noise.stratified import StratifiedDelay
from satobs.testing.noise_scenes import condition_number, lattice_pixels
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.verification

DTYPE = "float64"
SEED = 20260211
NY, NX, N_EPOCH = 3, 3, 2
N_PIX = NY * NX
N = N_EPOCH * N_PIX
SPACING = 7.0
HEIGHT = np.asarray([310.0, 40.0, 1250.0, 770.0, 95.0, 560.0, 1010.0, 205.0, 430.0])  # test heights (m), distinct

# ------------------------------------------------------------------------------------------------ hand cases

_U = np.asarray([-1.0, 0.0, 1.0] * 3)  # normalized x on the 3 by 3 lattice (x fastest): (x - 7) / 7 for x in {0, 7, 14}
_V = np.repeat([-1.0, 0.0, 1.0], 3)
_HAND_3X3 = {
    0: np.ones((9, 1)),
    1: np.stack([np.ones(9), _U, _V], axis=1),
    2: np.stack([np.ones(9), _U, _V, _U * _U, _U * _V, _V * _V], axis=1),
}


@pytest.mark.parametrize("order", [0, 1, 2])
def test_ramp_design_hand_case_3x3(order: int):
    """The 3 by 3 lattice ramp design has the hand-computed columns 1, u, v, u^2, u v, v^2 (u, v in {-1, 0, 1})."""
    q = {0: 1, 1: 3, 2: 6}[order]
    ramp = OrbitalRamp(
        lattice_pixels(NY, NX, SPACING), order=order, n_epoch=1, coupling="common", prior_variance=jnp.ones(q)
    )
    got = np.asarray(ramp.design())
    assert_array_roundoff(got, _HAND_3X3[order], n_ops=4, dtype=DTYPE, label=f"C04 ramp hand case 3x3 order {order}")
    # spot values written by hand: the centre pixel is the origin, the corner (0, 0) is (-1, -1)
    assert got[4, :].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0][:q]
    if order == 2:
        assert got[0].tolist() == [1.0, -1.0, -1.0, 1.0, 1.0, 1.0]
        assert got[2].tolist() == [1.0, 1.0, -1.0, 1.0, -1.0, 1.0]


def test_ramp_design_hand_case_irregular_tile():
    """Pixels at x in {10, 20}, y in {5, 9}: centroid (15, 7), half-extents (5, 2), so u, v are exactly +-1."""
    px = jnp.asarray([[10.0, 5.0], [20.0, 5.0], [10.0, 9.0], [20.0, 9.0]])
    ramp = OrbitalRamp(px, order=2, n_epoch=1, coupling="common", prior_variance=jnp.ones(6))
    u, v = np.asarray([-1.0, 1.0, -1.0, 1.0]), np.asarray([-1.0, -1.0, 1.0, 1.0])
    want = np.stack([np.ones(4), u, v, u * u, u * v, v * v], axis=1)
    assert_array_roundoff(ramp.design(), want, n_ops=4, dtype=DTYPE, label="C04 ramp hand case irregular tile")
    # off-centre pixels: x = 0, 4, 10 gives centroid 14/3 and half-extent 5, u = (x - 14/3) / 5
    px = jnp.asarray([[0.0, 0.0], [4.0, 1.0], [10.0, 3.0]])
    cols = np.asarray(OrbitalRamp(px, order=1, n_epoch=1, coupling="common", prior_variance=jnp.ones(3)).design())
    want_u = (np.asarray([0.0, 4.0, 10.0]) - 14.0 / 3.0) / 5.0
    want_v = (np.asarray([0.0, 1.0, 3.0]) - 4.0 / 3.0) / 1.5
    assert_array_roundoff(cols[:, 1], want_u, n_ops=4, dtype=DTYPE, label="C04 ramp hand case off-centre u")
    assert_array_roundoff(cols[:, 2], want_v, n_ops=4, dtype=DTYPE, label="C04 ramp hand case off-centre v")


def test_ramp_independent_design_hand_case():
    """Two epochs, independent coefficients: epoch-major block diagonal ``[[A1, 0], [0, A1]]`` of the 3 by 3 design."""
    ramp = OrbitalRamp(
        lattice_pixels(NY, NX, SPACING), order=1, n_epoch=2, coupling="independent", prior_variance=jnp.ones(3)
    )
    a1 = _HAND_3X3[1]
    want = np.block([[a1, np.zeros((9, 3))], [np.zeros((9, 3)), a1]])
    assert_array_roundoff(ramp.design(), want, n_ops=4, dtype=DTYPE, label="C04 ramp hand case independent blocks")


def test_stratified_design_hand_case():
    """Heights 100, 200, 300 m: the columns are h and h^2; two independent epochs make the block diagonal design."""
    h = jnp.asarray([100.0, 200.0, 300.0])
    got = StratifiedDelay(
        h, order=2, n_epoch=2, coupling="independent", prior_variance=jnp.asarray([1e-6, 1e-12])
    ).design()
    a1 = np.asarray([[100.0, 1.0e4], [200.0, 4.0e4], [300.0, 9.0e4]])
    want = np.block([[a1, np.zeros((3, 2))], [np.zeros((3, 2)), a1]])
    assert_array_roundoff(got, want, n_ops=4, dtype=DTYPE, label="C04 stratified hand case 100, 200, 300 m")
    lin = StratifiedDelay(h, order=1, n_epoch=1, coupling="common", prior_variance=jnp.asarray([1e-6])).design()
    assert_array_roundoff(lin, a1[:, :1], n_ops=2, dtype=DTYPE, label="C04 stratified hand case linear")


# ------------------------------------------------------------------------------------------------ invariance


def _base(n: int, salt: int = 0) -> DenseCovariance:
    rng = np.random.default_rng(SEED + salt)
    a = rng.standard_normal((n, n))
    c = a @ a.T / n + np.eye(n)
    return DenseCovariance.from_matrix(jnp.asarray(0.5 * (c + c.T)), terms=("turbulent_atmosphere",))


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("coupling", ["independent", "common"])
def test_ramp_normalization_invariance(order: int, coupling: str):
    """Shifting and scaling the tile (per axis) leaves the design and the marginal covariance unchanged."""
    q = {1: 3, 2: 6}[order]
    prior = jnp.asarray(np.linspace(0.8, 0.2, q))
    p0 = np.asarray(lattice_pixels(NY, NX, SPACING))
    scale, shift = np.asarray([40.0, 0.5]), np.asarray([3000.0, -800.0])
    p1 = p0 * scale + shift
    r0 = OrbitalRamp(jnp.asarray(p0), order=order, n_epoch=N_EPOCH, coupling=coupling, prior_variance=prior)
    r1 = OrbitalRamp(jnp.asarray(p1), order=order, n_epoch=N_EPOCH, coupling=coupling, prior_variance=prior)
    # the shift enters through p - mean(p): round-off of that subtraction scales with max |p| over the half-extent
    amplification = int(np.ceil(np.max(np.abs(p1) / (0.5 * (p1.max(axis=0) - p1.min(axis=0))))))
    n_ops = 8 + amplification
    assert_array_roundoff(
        r1.design(), r0.design(), n_ops=n_ops, dtype=DTYPE, label=f"C04 ramp design under shift and scale ({coupling})"
    )
    base = _base(N)
    c0 = np.asarray(marginal_covariance(base, r0).dense())
    c1 = np.asarray(marginal_covariance(base, r1).dense())
    assert_array_roundoff(
        c1, c0, n_ops=2 * N + n_ops, dtype=DTYPE, label=f"C04 ramp marginal covariance under shift and scale ({order})"
    )
    # negative control: the raw polynomial design (no normalization) is far from invariant under the same shift
    raw = lambda p: np.stack([np.ones(N_PIX), p[:, 0], p[:, 1]], axis=1)  # noqa: E731
    defect = float(np.max(np.abs(raw(p1) - raw(p0))))
    assert defect > 1e3 * float(np.max(np.abs(np.asarray(r1.design()) - np.asarray(r0.design())))) + 1.0


def test_stratified_scaling_invariance():
    """Heights times c with the k-th column prior times c^(-2k) leave the marginal covariance unchanged."""
    c = 2.5
    prior = jnp.asarray([4.0e-6, 3.0e-12])
    h = jnp.asarray(HEIGHT)
    s0 = StratifiedDelay(h, order=2, n_epoch=N_EPOCH, coupling="independent", prior_variance=prior)
    s1 = StratifiedDelay(
        c * h, order=2, n_epoch=N_EPOCH, coupling="independent", prior_variance=prior / c ** jnp.asarray([2.0, 4.0])
    )
    base = _base(N, salt=1)
    c0 = np.asarray(marginal_covariance(base, s0).dense())
    c1 = np.asarray(marginal_covariance(base, s1).dense())
    assert_array_roundoff(c1, c0, n_ops=2 * N + 8, dtype=DTYPE, label="C04 stratified marginal under height scaling")


# ------------------------------------------------------------------------------------------------ joint inversion


def _bases(name: str) -> tuple[AbstractNuisanceBasis, ...]:
    px = lattice_pixels(NY, NX, SPACING)
    ramp = OrbitalRamp(
        px, order=1, n_epoch=N_EPOCH, coupling="independent", prior_variance=jnp.asarray([0.6, 0.3, 0.2])
    )
    strat = StratifiedDelay(
        jnp.asarray(HEIGHT), order=1, n_epoch=N_EPOCH, coupling="common", prior_variance=jnp.asarray([2.0e-7])
    )
    return {"ramp": (ramp,), "stratified": (strat,), "ramp+stratified": (ramp, strat)}[name]


def _design_g() -> np.ndarray:
    epoch = np.repeat(np.arange(N_EPOCH, dtype=float), N_PIX)
    return np.stack([np.ones(N), epoch], axis=1)


def _marginalise(base: AbstractNoiseOperator, bases: tuple[AbstractNuisanceBasis, ...]) -> LowRankPlusBase:
    op: AbstractNoiseOperator = base
    for b in bases:
        op = marginal_covariance(op, b)
    assert isinstance(op, LowRankPlusBase)
    return op


def _joint(c: np.ndarray, bases: tuple[AbstractNuisanceBasis, ...], y: np.ndarray, g: np.ndarray) -> dict[str, Any]:
    """Route (a): joint normal equations in (m, b) with prior S^-1 on b, from the dense inverse of C."""
    cinv = np.linalg.inv(c)
    a = np.concatenate([np.asarray(b.design()) for b in bases], axis=1)
    s = np.concatenate([np.asarray(b.column_prior_variance()) for b in bases])
    h_mm, h_mb = g.T @ cinv @ g, g.T @ cinv @ a
    h_bb = a.T @ cinv @ a + np.diag(1.0 / s)
    hess = np.block([[h_mm, h_mb], [h_mb.T, h_bb]])
    sol = np.linalg.solve(hess, np.concatenate([g.T @ cinv @ y, a.T @ cinv @ y]))
    m = sol[: g.shape[1]]
    schur = h_mm - h_mb @ np.linalg.solve(h_bb, h_mb.T)
    res = y - g @ m - a @ sol[g.shape[1] :]
    quad = float(res @ cinv @ res + sol[g.shape[1] :] @ (sol[g.shape[1] :] / s))
    logdet = float(np.linalg.slogdet(c)[1] + np.sum(np.log(s)) + np.linalg.slogdet(h_bb)[1])
    return {
        "m": m,
        "cov": np.linalg.inv(schur),
        "hess": hess,
        "logdet": logdet,
        "quad": quad,
        "s": s,
        "a": a,
        "info": h_mm,
    }


def _gls(op: LowRankPlusBase, y: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    solve = jax.jit(jax.vmap(op.solve, in_axes=1, out_axes=1))
    ci_g = np.asarray(solve(jnp.asarray(g)))
    ci_y = np.asarray(op.solve(jnp.asarray(y)))
    info = g.T @ ci_g
    m = np.linalg.solve(info, g.T @ ci_y)
    return m, np.linalg.inv(info), g @ m


@pytest.mark.parametrize("name", ["ramp", "stratified", "ramp+stratified"])
def test_marginal_equals_joint_inversion_real_bases(name: str):
    """Estimate and covariance of m, log determinant and profile quadratic form: joint solve equals marginal GLS."""
    bases = _bases(name)
    base = _base(N, salt=2)
    c = np.asarray(base.dense())
    g = _design_g()
    y = np.random.default_rng(SEED + 3).standard_normal(N)
    op = _marginalise(base, bases)
    ref = _joint(c, bases, y, g)
    m_b, cov_b, fit = _gls(op, y, g)
    cond = max(condition_number(np.asarray(op.dense())), float(np.linalg.cond(ref["hess"])))
    n_ops = 8 * N
    assert_roundoff(
        float(np.linalg.norm(ref["m"] - m_b)),
        scale=cond * float(np.linalg.norm(ref["m"])),
        n_ops=n_ops,
        dtype=DTYPE,
        label=f"C04 {name}: m estimate, joint vs marginal GLS (real bases)",
    )
    assert_roundoff(
        float(np.max(np.abs(ref["cov"] - cov_b))),
        scale=cond * float(np.max(np.abs(ref["cov"]))),
        n_ops=n_ops,
        dtype=DTYPE,
        label=f"C04 {name}: m posterior covariance, Schur complement vs marginal GLS (real bases)",
    )
    assert_roundoff(
        float(op.logdet()) - ref["logdet"],
        scale=cond * abs(ref["logdet"]),
        n_ops=n_ops,
        dtype=DTYPE,
        label=f"C04 {name}: logdet, determinant lemma vs block elimination (real bases)",
    )
    r = y - fit
    quad_b = float(r @ np.asarray(op.solve(jnp.asarray(r))))
    assert_roundoff(
        ref["quad"] - quad_b,
        scale=cond * abs(quad_b),
        n_ops=n_ops,
        dtype=DTYPE,
        label=f"C04 {name}: profile quadratic form, joint objective vs marginal r^T C^-1 r (real bases)",
    )
