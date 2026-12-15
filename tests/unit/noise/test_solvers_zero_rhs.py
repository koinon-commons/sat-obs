"""Regression tests: CG with right-hand sides that have exact zero components (phase-04 design 3.1; wave 0b fix).

Law: the stopping rule is ``||b - A x||_2 <= rtol ||b||_2`` with a SCALAR 2-norm scale, and the forward error is at most
``cond rtol ||x*||`` (Saad 2003, Iterative Methods for Sparse Linear Systems, 2nd ed., Alg. 9.1; design 3.1).
lineax tests ``atol + rtol |b_i|`` componentwise, so with a zero absolute term a unit vector or any sparse b
divides by zero. Synthetic data only; no reference key. No test calls ``transform``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from satobs.noise import solvers
from satobs.noise.operator import SolveConfig
from satobs.testing.tolerances import assert_roundoff

pytestmark = pytest.mark.unit

DT = np.dtype(np.float64)
N = 24
MAX_STEPS = 500
COND_BOUNDS = (1e1, 1e2, 1e3)


def _spd(cond: float, structure: str = "dense") -> np.ndarray:
    """SPD matrix of condition ``cond``: ``dense``, ``blockdiag`` (two independent blocks) or ``diag``.

    Block structure keeps the residual exactly zero outside the block of b, which is where a componentwise stopping
    test divides 0 by 0.
    """
    rng = np.random.default_rng(21)
    if structure == "diag":
        return np.diag(np.geomspace(1.0, cond, N))
    if structure == "blockdiag":
        h = N // 2
        out = np.zeros((N, N))
        for sl in (slice(0, h), slice(h, N)):
            q, _ = np.linalg.qr(rng.standard_normal((h, h)))
            out[sl, sl] = (q * np.geomspace(1.0, cond, h)) @ q.T
        return out
    q, _ = np.linalg.qr(rng.standard_normal((N, N)))
    return (q * np.geomspace(1.0, cond, N)) @ q.T


def _check(a: np.ndarray, b: np.ndarray, x: np.ndarray, cond: float, cfg: SolveConfig, label: str) -> None:
    """Defect <= rtol ||b|| and forward error <= cond rtol ||x*||, each plus a round-off allowance."""
    n = a.shape[0]
    assert np.all(np.isfinite(x)), label
    bn = float(np.linalg.norm(b))
    defect = float(np.linalg.norm(b - a @ x))
    assert_roundoff(
        max(defect - cfg.rtol * bn, 0.0), scale=max(bn, 1e-300), n_ops=2 * n, dtype=DT, label=f"{label} defect_excess"
    )
    xs = np.linalg.solve(a, b)
    fwd = float(np.linalg.norm(x - xs))
    xn = float(np.linalg.norm(xs))
    assert_roundoff(
        max(fwd - cond * cfg.rtol * xn, 0.0), scale=max(xn, 1e-300), n_ops=2 * n, dtype=DT, label=f"{label} fwd_excess"
    )


def _prec(a: np.ndarray, use: bool):
    """Preconditioner: inverse of the mean-diagonal scalar matrix (SPD), or None."""
    if not use:
        return None
    d = float(np.mean(np.diag(a)))
    return lambda v: v / d


@pytest.mark.parametrize("cond", COND_BOUNDS)
@pytest.mark.parametrize("use_pre", [False, True])
@pytest.mark.parametrize("structure", ["dense", "blockdiag", "diag"])
def test_cg_solve_all_unit_vectors(cond: float, use_pre: bool, structure: str) -> None:
    """cg_solve against EVERY unit vector (all but one component exactly zero) matches the dense solve."""
    a = _spd(cond, structure)
    cfg = SolveConfig.for_dtype(DT, max_steps=MAX_STEPS, cond_bound=cond)
    aj = jnp.asarray(a)
    pre = _prec(a, use_pre)
    solve = jax.jit(lambda b: solvers.cg_solve(lambda v: aj @ v, b, config=cfg, preconditioner=pre))
    for i in range(N):
        e = np.zeros(N)
        e[i] = 1.0
        _check(a, e, np.asarray(solve(jnp.asarray(e))), cond, cfg, f"unit {i} cond {cond} pre {use_pre}")


@pytest.mark.parametrize("cond", COND_BOUNDS)
def test_cg_solve_sparse_rhs_and_design_columns_looped_and_vmapped(cond: float) -> None:
    """Sparse right-hand sides and a matrix of design columns, solved in a loop and under vmap, match dense."""
    a = _spd(cond, "blockdiag")
    cfg = SolveConfig.for_dtype(DT, max_steps=MAX_STEPS, cond_bound=cond)
    aj = jnp.asarray(a)
    rng = np.random.default_rng(22)
    cols = np.zeros((N, 6))
    for k in range(6):
        idx = rng.choice(N, size=2 + k % 3, replace=False)
        cols[idx, k] = rng.standard_normal(idx.size)
    solve = jax.jit(lambda b: solvers.cg_solve(lambda v: aj @ v, b, config=cfg))
    looped = np.stack([np.asarray(solve(jnp.asarray(cols[:, k]))) for k in range(6)], axis=1)
    batched = np.asarray(jax.vmap(solve, in_axes=1, out_axes=1)(jnp.asarray(cols)))
    for k in range(6):
        _check(a, cols[:, k], looped[:, k], cond, cfg, f"sparse looped {k} cond {cond}")
        _check(a, cols[:, k], batched[:, k], cond, cfg, f"sparse vmapped {k} cond {cond}")


@pytest.mark.parametrize("cond", COND_BOUNDS)
def test_cg_solve_with_info_unit_vectors_and_zero(cond: float) -> None:
    """cg_solve_with_info on unit vectors meets the 2-norm residual rule; b = 0 gives x = 0, converged."""
    a = _spd(cond, "blockdiag")
    cfg = SolveConfig.for_dtype(DT, max_steps=MAX_STEPS, cond_bound=cond)
    aj = jnp.asarray(a)
    for i in (0, N // 2, N - 1):
        e = np.zeros(N)
        e[i] = 1.0
        x, info = solvers.cg_solve_with_info(lambda v: aj @ v, jnp.asarray(e), config=cfg)
        assert info.converged
        assert info.residual_norm <= cfg.rtol * 1.0 + 1e-14
        _check(a, e, np.asarray(x), cond, cfg, f"info unit {i} cond {cond}")
    x0, info0 = solvers.cg_solve_with_info(lambda v: aj @ v, jnp.zeros(N), config=cfg)
    assert float(jnp.max(jnp.abs(x0))) == 0.0
    assert info0.converged
    assert info0.steps == 0
    assert float(jnp.max(jnp.abs(solvers.cg_solve(lambda v: aj @ v, jnp.zeros(N), config=cfg)))) == 0.0


def test_cg_solve_unchecked_with_explicit_scale_ref() -> None:
    """cg_solve_unchecked uses ||scale_ref||_2 as the stopping scale, so a tangent rhs with zero entries is safe.

    A tangent solve A t = r, r with exact zeros, is scaled by the known primal rhs b: ``||r - A t|| <= rtol ||b||``.
    It never raises on non-convergence, returns (x, steps, residual_norm, converged) arrays, and is transposable
    (reverse mode through it works).
    """
    cond = 1e2
    a = _spd(cond, "blockdiag")
    cfg = SolveConfig.for_dtype(DT, max_steps=MAX_STEPS, cond_bound=cond)
    aj = jnp.asarray(a)
    b = jnp.asarray(np.random.default_rng(23).standard_normal(N))
    r = jnp.zeros(N).at[3].set(0.7)
    x, steps, res, ok = solvers.cg_solve_unchecked(lambda v: aj @ v, r, config=cfg, scale_ref=b)
    assert bool(ok)
    assert float(res) <= cfg.rtol * float(jnp.linalg.norm(b)) + 1e-14
    assert int(steps) > 0
    xs = np.linalg.solve(a, np.asarray(r))
    assert float(np.linalg.norm(np.asarray(x) - xs)) <= cond * cfg.rtol * float(np.linalg.norm(b)) + 1e-12
    # never raises when the cap is hit
    bad = SolveConfig.for_dtype(DT, max_steps=1, cond_bound=cond)
    _, _, _, ok_bad = solvers.cg_solve_unchecked(lambda v: aj @ v, b, config=bad)
    assert not bool(ok_bad)
    # transposable: gradient of w . x with respect to r equals A^-1 w
    w = jnp.asarray(np.random.default_rng(24).standard_normal(N))
    g = jax.grad(lambda rr: jnp.dot(w, solvers.cg_solve_unchecked(lambda v: aj @ v, rr, config=cfg, scale_ref=b)[0]))(r)
    ref = np.linalg.solve(a, np.asarray(w))
    assert float(np.linalg.norm(np.asarray(g) - ref)) <= cond * cfg.rtol * float(np.linalg.norm(ref)) * 10.0 + 1e-12


@pytest.mark.parametrize("cond", COND_BOUNDS)
def test_cg_solve_unchecked_linear_in_unknown_rhs_with_scale_ref(cond: float) -> None:
    """With scale_ref given, x is LINEAR in b: linear_transpose, vjp and jvp through an unknown tangent rhs work.

    The scale and the zero test come from the known scale_ref only; nothing evaluates norm(b). Transpose of A^-1 is
    A^-1 (A symmetric): linear_transpose(solve)(w) = A^-1 w, and jvp(solve)(r) = A^-1 r, within cond rtol.
    """
    a = _spd(cond, "blockdiag")
    cfg = SolveConfig.for_dtype(DT, max_steps=MAX_STEPS, cond_bound=cond)
    aj = jnp.asarray(a)
    primal = jnp.asarray(np.random.default_rng(25).standard_normal(N))
    w = jnp.asarray(np.random.default_rng(26).standard_normal(N))
    r = jnp.zeros(N).at[2].set(1.0).at[N - 3].set(-0.5)

    def solve(rhs: jax.Array) -> jax.Array:
        return solvers.cg_solve_unchecked(lambda v: aj @ v, rhs, config=cfg, scale_ref=primal)[0]

    ref_w = np.linalg.solve(a, np.asarray(w))
    ref_r = np.linalg.solve(a, np.asarray(r))
    bound = cond * cfg.rtol * float(np.linalg.norm(primal)) + 1e-12
    (lt,) = jax.linear_transpose(solve, r)(w)
    assert float(np.linalg.norm(np.asarray(lt) - ref_w)) <= bound
    _, vjp = jax.vjp(solve, r)
    assert float(np.linalg.norm(np.asarray(vjp(w)[0]) - ref_w)) <= bound
    _, jv = jax.jvp(solve, (r,), (r,))
    assert float(np.linalg.norm(np.asarray(jv) - ref_r)) <= bound
    # a zero tangent right-hand side gives the zero solution
    assert float(jnp.max(jnp.abs(solve(jnp.zeros(N))))) == 0.0
