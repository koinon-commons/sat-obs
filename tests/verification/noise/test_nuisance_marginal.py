"""P04-C04 verification of ``satobs.noise.lowrank``: marginalising a nuisance basis (phase-04 design 3.5 and 7).

No reference key. Model: ``y = G m + A b + e``, ``e ~ N(0, C)``, ``b ~ N(0, S)``, ``m`` with a flat prior. Two routes
are compared:

(a) joint normal equations for ``(m, b)`` with prior ``S^-1`` on ``b`` (the dense inverse of ``C``, ``A`` from
    ``basis.design()``): the ``m`` estimate, its posterior covariance (inverse Schur complement of the joint Hessian)
    and the log determinant of ``C + A S A^T`` by block elimination of the joint Hessian
    (``det(C + A S A^T) = det C det S det(A^T C^-1 A + S^-1)``, re-derived here from the Schur complement of
    ``[[C, A], [A^T, -S^-1]]``);
(b) ``marginal_covariance(C, basis)`` (a ``LowRankPlusBase``) and generalized least squares with its ``solve``; the
    log determinant is its ``logdet`` (matrix determinant lemma).

The nuisance bases ``OrbitalRamp`` and ``StratifiedDelay`` arrive in wave 1c, so the cases use a local polynomial
basis with the same interface (``independent`` and ``common`` coupling, and both stacked); the hand-case and
normalization-invariance tests of those classes belong to their modules. The ``TurbulenceOnGrid`` base (compared at the
solver bound) needs the CG-based base of a later check and is not part of this wave-1 file. Floating checks go through
``satobs.testing.tolerances``, which logs the absolute defect, the reference magnitude, dtype and ``n_ops`` of each.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy and equinox signatures (docs/decisions/tooling.md)
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array, Float

from satobs.noise.dense import DenseCovariance
from satobs.noise.lowrank import AbstractNuisanceBasis, LowRankPlusBase, marginal_covariance
from satobs.testing.noise_scenes import condition_number
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.verification

DTYPE = "float64"
N_EPOCH = 2
PIXELS = np.asarray([-1.0, -0.4, 0.2, 0.7, 1.0, 0.1])
N = N_EPOCH * PIXELS.size
SEED = 20260105
FLAT_COLUMNS = 2  # columns of G: a constant and a linear trend in the epoch index


class _Poly(AbstractNuisanceBasis):
    """Polynomial of a 1-D pixel coordinate, one coefficient set per epoch (independent) or shared (common)."""

    x: Float[Array, " pixel"]
    order: int = eqx.field(static=True)

    def design(self) -> Float[Array, "n q_total"]:
        cols = jnp.stack([self.x**k for k in range(self.order + 1)], axis=1)
        if self.coupling == "common":
            return jnp.tile(cols, (self.n_epoch, 1))
        return jnp.kron(jnp.eye(self.n_epoch), cols)


def _basis(coupling: str, order: int, terms: tuple[str, ...], prior: tuple[float, ...]) -> _Poly:
    return _Poly(
        terms=terms,
        n_epoch=N_EPOCH,
        coupling=coupling,
        prior_variance=jnp.asarray(prior[: order + 1]),
        x=jnp.asarray(PIXELS),
        order=order,
    )


def _base() -> DenseCovariance:
    rng = np.random.default_rng(SEED)
    a = rng.standard_normal((N, N))
    c = a @ a.T / N + np.eye(N)
    return DenseCovariance.from_matrix(jnp.asarray(0.5 * (c + c.T)), terms=("turbulent_atmosphere",))


def _stacks() -> dict[str, tuple[_Poly, ...]]:
    ramp_i = _basis("independent", 1, ("orbital_ramp",), (0.6, 0.3))
    strat_c = _basis("common", 1, ("stratified_delay",), (0.4, 0.2))
    return {"independent": (ramp_i,), "common": (strat_c,), "independent+common": (ramp_i, strat_c)}


def _design_g() -> np.ndarray:
    epoch = np.repeat(np.arange(N_EPOCH, dtype=float), PIXELS.size)
    return np.stack([np.ones(N), epoch], axis=1)


@pytest.mark.parametrize("name", list(_stacks()))
def test_marginal_equals_joint_inversion(name: str):
    """The m estimate, its covariance and the log determinant agree between joint solve and marginal route."""
    bases = _stacks()[name]
    base = _base()
    c = np.asarray(base.dense())
    g = _design_g()
    y = np.random.default_rng(SEED + 1).standard_normal(N)
    cinv = np.linalg.inv(c)

    # route (b): marginal operator (nuisances applied in turn; each result is again a proper SPD operator)
    op = base
    for b in bases:
        op = marginal_covariance(op, b)
    assert isinstance(op, LowRankPlusBase)
    solve = jax.jit(jax.vmap(op.solve, in_axes=1, out_axes=1))
    ci_g = np.asarray(solve(jnp.asarray(g)))
    ci_y = np.asarray(op.solve(jnp.asarray(y)))
    info = g.T @ ci_g
    m_b = np.linalg.solve(info, g.T @ ci_y)
    cov_b = np.linalg.inv(info)

    # route (a): joint normal equations in (m, b) with prior S^-1 on b
    a = np.concatenate([np.asarray(b.design()) for b in bases], axis=1)
    s = np.concatenate([np.asarray(b.column_prior_variance()) for b in bases])
    h_mm, h_mb = g.T @ cinv @ g, g.T @ cinv @ a
    h_bb = a.T @ cinv @ a + np.diag(1.0 / s)
    hess = np.block([[h_mm, h_mb], [h_mb.T, h_bb]])
    rhs = np.concatenate([g.T @ cinv @ y, a.T @ cinv @ y])
    sol = np.linalg.solve(hess, rhs)
    m_a = sol[: g.shape[1]]
    schur = h_mm - h_mb @ np.linalg.solve(h_bb, h_mb.T)
    cov_a = np.linalg.inv(schur)

    cond = max(condition_number(np.asarray(op.dense())), float(np.linalg.cond(hess)))
    n_ops = 8 * N
    assert_roundoff(
        float(np.linalg.norm(m_a - m_b)),
        scale=cond * float(np.linalg.norm(m_a)),
        n_ops=n_ops,
        dtype=DTYPE,
        label=f"C04 {name}: m estimate, joint vs marginal GLS",
    )
    assert_roundoff(
        float(np.max(np.abs(cov_a - cov_b))),
        scale=cond * float(np.max(np.abs(cov_a))),
        n_ops=n_ops,
        dtype=DTYPE,
        label=f"C04 {name}: m posterior covariance, Schur complement vs marginal GLS",
    )
    logdet_a = float(np.linalg.slogdet(c)[1] + np.sum(np.log(s)) + np.linalg.slogdet(h_bb)[1])
    assert_roundoff(
        float(op.logdet()) - logdet_a,
        scale=cond * abs(logdet_a),
        n_ops=n_ops,
        dtype=DTYPE,
        label=f"C04 {name}: logdet, determinant lemma vs block elimination of the joint Hessian",
    )
    # profile quadratic form: min over b of the joint objective equals r^T C_marginal^-1 r at the GLS residual
    r = y - g @ m_b
    quad_b = float(r @ np.asarray(op.solve(jnp.asarray(r))))
    b_hat = sol[g.shape[1] :]
    res_a = y - g @ m_a - a @ b_hat
    quad_a = float(res_a @ cinv @ res_a + b_hat @ (b_hat / s))
    assert_roundoff(
        quad_a - quad_b,
        scale=cond * abs(quad_b),
        n_ops=n_ops,
        dtype=DTYPE,
        label=f"C04 {name}: profile quadratic form, joint objective vs marginal r^T C^-1 r",
    )


def test_low_rank_plus_base_methods():
    """Woodbury ``solve`` and determinant-lemma ``logdet`` against ``dense()`` and ``slogdet`` (round-off)."""
    base = _base()
    u = np.random.default_rng(SEED + 2).standard_normal((N, 3))
    s = np.asarray([0.9, 0.2, 0.05])
    op = LowRankPlusBase(base=base, design=jnp.asarray(u), prior_variance=jnp.asarray(s))
    dense = np.asarray(op.dense())
    cond = condition_number(dense)
    assert_array_roundoff(
        dense, np.asarray(base.dense()) + (u * s) @ u.T, n_ops=2 * N, dtype=DTYPE, label="dense() = B + U S U^T"
    )
    rhs = np.random.default_rng(SEED + 3).standard_normal((N, 4))
    got = np.asarray(jax.vmap(op.solve, in_axes=1, out_axes=1)(jnp.asarray(rhs)))
    want = np.linalg.solve(dense, rhs)
    assert_roundoff(
        float(np.max(np.abs(got - want))),
        scale=cond * float(np.max(np.abs(want))),
        n_ops=8 * N,
        dtype=DTYPE,
        label="Woodbury solve vs dense solve",
    )
    assert_roundoff(
        float(op.logdet()) - np.linalg.slogdet(dense)[1],
        scale=N * cond,
        n_ops=4 * N,
        dtype=DTYPE,
        label="determinant lemma logdet vs slogdet",
    )
    for name in ("solve", "logdet"):
        assert not hasattr(_basis("common", 1, ("orbital_ramp",), (0.5, 0.2)), name), name


def test_marginalization_raises_rank_deficient_design():
    """A design with a null direction (constant pixel coordinate: columns 0 and 1 are parallel) raises ValueError."""
    flat = _Poly(
        terms=("orbital_ramp",),
        n_epoch=N_EPOCH,
        coupling="independent",
        prior_variance=jnp.asarray([0.5, 0.2]),
        x=jnp.ones(PIXELS.size),
        order=1,
    )
    with pytest.raises(ValueError, match="rank"):
        marginal_covariance(_base(), flat)
