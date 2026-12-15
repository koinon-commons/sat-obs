"""Unit tests for satobs.noise.solvers (phase-04 design 3.1, 3.2, 3.2a; wave 0b). Synthetic data only.

Laws checked: conjugate gradients with the stopping rule ``||b - A x||_2 <= rtol ||b||_2`` (Saad 2003, Iterative Methods
for Sparse Linear Systems, 2nd ed., Alg. 9.1) and the forward-error bound ``||x - x*|| <= cond(A) rtol ||x*||``; the
Frobenius-optimal circulant (T. Chan 1988, SIAM J. Sci. Stat. Comput. 9(4)); stochastic Lanczos quadrature with full
reorthogonalization (Ubaru, Chen and Saad 2017, SIAM J. Matrix Anal. Appl. 38(4)). No reference key: none is
registered for these algorithms. No test calls ``transform``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from satobs.noise import solvers
from satobs.noise.operator import SolveConfig, SolveInfo
from satobs.testing.tolerances import (
    assert_array_roundoff,
    assert_roundoff,
    assert_statistical,
    assert_within_band,
)

pytestmark = pytest.mark.unit

DT = np.dtype(np.float64)
MAX_STEPS = 500


def _spd(n: int, seed: int, cond: float) -> np.ndarray:
    """Dense SPD matrix with spectrum geometric on [1, cond]."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (q * np.geomspace(1.0, cond, n)) @ q.T


def _bttb(ny: int, nx: int, rng_len: float, nugget: float) -> tuple[np.ndarray, np.ndarray]:
    """Dense block-Toeplitz-Toeplitz exponential covariance plus a nugget, and its (ny, nx) lag array."""
    iy, ix = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    lags = np.exp(-np.hypot(iy, ix) / rng_len)
    y, x = iy.ravel(), ix.ravel()
    dense = np.exp(-np.hypot(y[:, None] - y[None, :], x[:, None] - x[None, :]) / rng_len)
    return dense + nugget * np.eye(ny * nx), lags


# ---------------------------------------------------------------- LogdetProbes


def test_logdet_probes_validation() -> None:
    """LogdetProbes keeps static ints and a key leaf; non-positive counts and lanczos_steps > n raise ValueError."""
    p = solvers.LogdetProbes(key=jax.random.key(0), n_probe=4, lanczos_steps=7)
    assert (p.n_probe, p.lanczos_steps) == (4, 7)
    assert len(jax.tree_util.tree_leaves(p)) == 1
    p.check_size(7)
    with pytest.raises(ValueError, match="lanczos_steps"):
        p.check_size(6)
    with pytest.raises(ValueError, match="n_probe"):
        solvers.LogdetProbes(key=jax.random.key(0), n_probe=0, lanczos_steps=3)
    with pytest.raises(ValueError, match="lanczos_steps"):
        solvers.LogdetProbes(key=jax.random.key(0), n_probe=3, lanczos_steps=0)


# ---------------------------------------------------------------- CG


@pytest.mark.parametrize(("n", "cond"), [(50, 1e2), (120, 1e3)])
def test_cg_stopping_rule_defect_and_forward_error(n: int, cond: float) -> None:
    """Unpreconditioned CG meets defect <= rtol ||b|| (+ round-off) and forward error <= cond rtol (+ round-off)."""
    a = _spd(n, 1, cond)
    b = np.random.default_rng(2).standard_normal(n)
    cfg = SolveConfig.for_dtype(DT, max_steps=MAX_STEPS, cond_bound=cond)
    x, info = solvers.cg_solve_with_info(lambda v: jnp.asarray(a) @ v, jnp.asarray(b), config=cfg)
    assert isinstance(info, SolveInfo)
    assert bool(info.converged)
    assert 0 < int(info.steps) < MAX_STEPS
    defect = float(np.linalg.norm(b - a @ np.asarray(x)))
    allowance = 2.0 * n * np.finfo(DT).eps * float(np.linalg.norm(a, 2)) * float(np.linalg.norm(x))
    assert_roundoff(
        max(defect - cfg.rtol * float(np.linalg.norm(b)), 0.0),
        scale=float(np.linalg.norm(b)),
        n_ops=2 * n,
        dtype=DT,
        label=f"cg_defect_excess n={n}",
    )
    assert defect <= cfg.rtol * float(np.linalg.norm(b)) + allowance
    xstar = np.linalg.solve(a, b)
    fwd = float(np.linalg.norm(np.asarray(x) - xstar))
    assert_roundoff(
        max(fwd - cond * cfg.rtol * float(np.linalg.norm(xstar)), 0.0),
        scale=float(np.linalg.norm(xstar)),
        n_ops=2 * n,
        dtype=DT,
        label=f"cg_forward_excess n={n}",
    )


def test_cg_zero_rhs_returns_zero() -> None:
    """The system A x = 0 is solved by x = 0 without NaN."""
    a = _spd(20, 3, 10.0)
    cfg = SolveConfig.for_dtype(DT, max_steps=MAX_STEPS, cond_bound=10.0)
    x = solvers.cg_solve(lambda v: jnp.asarray(a) @ v, jnp.zeros(20), config=cfg)
    assert float(jnp.max(jnp.abs(x))) == 0.0


def test_circulant_preconditioner_reduces_steps() -> None:
    """The Chan circulant preconditioner takes strictly fewer CG steps than none on a BTTB matrix plus nugget."""
    ny = nx = 16
    a, lags = _bttb(ny, nx, rng_len=3.0, nugget=0.1)
    cond = float(np.linalg.cond(a))
    cfg = SolveConfig.for_dtype(DT, max_steps=MAX_STEPS, cond_bound=cond)
    b = jnp.asarray(np.random.default_rng(4).standard_normal(ny * nx))
    eig = solvers.chan_circulant_eigenvalues(jnp.asarray(lags))[None] + 0.1
    prec = solvers.circulant_preconditioner(eig)
    mv = lambda v: jnp.asarray(a) @ v  # noqa: E731
    _, plain = solvers.cg_solve_with_info(mv, b, config=cfg)
    x, pre = solvers.cg_solve_with_info(mv, b, config=cfg, preconditioner=prec)
    assert bool(plain.converged)
    assert bool(pre.converged)
    assert int(pre.steps) < int(plain.steps)
    defect = float(np.linalg.norm(np.asarray(b) - a @ np.asarray(x)))
    allowance = 2.0 * a.shape[0] * np.finfo(DT).eps * float(np.linalg.norm(a, 2)) * float(np.linalg.norm(x))
    assert defect <= cfg.rtol * float(np.linalg.norm(b)) + allowance


def test_cg_nonconvergence_raises_naming_max_steps() -> None:
    """With max_steps = 3 on an ill-conditioned system, cg_solve raises naming max_steps; with_info reports it."""
    a = _spd(60, 5, 1e6)
    b = jnp.asarray(np.random.default_rng(6).standard_normal(60))
    cfg = SolveConfig.for_dtype(DT, max_steps=3, cond_bound=1e6)
    with pytest.raises(RuntimeError, match="max_steps"):
        solvers.cg_solve(lambda v: jnp.asarray(a) @ v, b, config=cfg)
    _, info = solvers.cg_solve_with_info(lambda v: jnp.asarray(a) @ v, b, config=cfg)
    assert not bool(info.converged)
    assert int(info.steps) == 3
    assert float(info.residual_norm) > cfg.rtol * float(jnp.linalg.norm(b))


def test_cg_under_jit_and_nonconvergence_under_jit() -> None:
    """cg_solve works under jit; under jit a non-converged solve still raises (error_if), naming max_steps."""
    a = jnp.asarray(_spd(40, 7, 1e2))
    b = jnp.asarray(np.random.default_rng(8).standard_normal(40))
    cfg = SolveConfig.for_dtype(DT, max_steps=MAX_STEPS, cond_bound=1e2)
    x = jax.jit(lambda rhs: solvers.cg_solve(lambda v: a @ v, rhs, config=cfg))(b)
    assert float(jnp.linalg.norm(b - a @ x)) <= cfg.rtol * float(jnp.linalg.norm(b)) + 80 * np.finfo(DT).eps * float(
        jnp.linalg.norm(a, 2) * jnp.linalg.norm(x)
    )
    bad = SolveConfig.for_dtype(DT, max_steps=2, cond_bound=1e2)
    with pytest.raises(RuntimeError, match="max_steps"):
        jax.jit(lambda rhs: solvers.cg_solve(lambda v: a @ v, rhs, config=bad))(b)


def test_cg_reverse_mode_is_implicit_and_matches_dense() -> None:
    """Reverse mode through cg_solve (lineax implicit adjoint, no reverse through while_loop) equals the dense gradient.

    d/db and d/dtheta of f = w . x with A(theta) = A0 + theta I, x = A^-1 b: df/db = A^-1 w, df/dtheta = -x . A^-1 w.
    """
    n = 30
    a0 = jnp.asarray(_spd(n, 9, 1e2))
    b = jnp.asarray(np.random.default_rng(10).standard_normal(n))
    w = jnp.asarray(np.random.default_rng(11).standard_normal(n))
    cond = 1e2 + 1.0
    cfg = SolveConfig.for_dtype(DT, max_steps=MAX_STEPS, cond_bound=cond)

    def f(rhs: jax.Array, theta: jax.Array) -> jax.Array:
        x = solvers.cg_solve(lambda v: a0 @ v + theta * v, rhs, config=cfg)
        return jnp.dot(w, x)

    gb, gt = jax.jit(jax.grad(f, argnums=(0, 1)))(b, jnp.asarray(1.0))
    am = np.asarray(a0) + np.eye(n)
    x = np.linalg.solve(am, np.asarray(b))
    lam = np.linalg.solve(am, np.asarray(w))
    gb_ref, gt_ref = lam, -float(x @ lam)
    scale_b = float(np.linalg.norm(gb_ref))
    assert float(np.max(np.abs(np.asarray(gb) - gb_ref))) <= cond * cfg.rtol * scale_b * 10.0
    assert abs(float(gt) - gt_ref) <= cond * cfg.rtol * abs(gt_ref) * 10.0 + 10.0 * n * np.finfo(DT).eps
    # forward mode agrees with reverse mode (adjoint identity) at round-off scaled by the stopping rule
    _, jt = jax.jvp(lambda t: f(b, t), (jnp.asarray(1.0),), (jnp.asarray(1.0),))
    assert abs(float(jt) - float(gt)) <= cond * cfg.rtol * abs(gt_ref) * 10.0 + 10.0 * n * np.finfo(DT).eps


# ---------------------------------------------------------------- circulants


def _fourier_diag_2d(a: np.ndarray, ny: int, nx: int) -> np.ndarray:
    """Real diagonal of F* A F for the unitary 2D Fourier basis: the Frobenius-optimal BCCB eigenvalues."""
    fy = np.fft.fft(np.eye(ny)) / np.sqrt(ny)
    fx = np.fft.fft(np.eye(nx)) / np.sqrt(nx)
    f = np.kron(fy, fx)
    return np.real(np.diag(f.conj().T @ a @ f)).reshape(ny, nx)


@pytest.mark.parametrize(("ny", "nx"), [(6, 6), (5, 8), (7, 4)])
def test_chan_eigenvalues_are_frobenius_optimal(ny: int, nx: int) -> None:
    """Chan's tensor-form circulant eigenvalues equal diag(F* A F), the Frobenius-optimal BCCB projection of A."""
    a, lags = _bttb(ny, nx, rng_len=2.5, nugget=0.0)
    got = np.asarray(solvers.chan_circulant_eigenvalues(jnp.asarray(lags)))
    assert_array_roundoff(got, _fourier_diag_2d(a, ny, nx), n_ops=ny * nx, dtype=DT, label=f"chan_eig {ny}x{nx}")


def test_chan_is_linear_and_handles_leading_epoch_axis() -> None:
    """Chan(a L1 + b L2) = a Chan(L1) + b Chan(L2) (basis of the sum preconditioner); leading axes are per-epoch."""
    _, l1 = _bttb(8, 8, 2.0, 0.0)
    _, l2 = _bttb(8, 8, 4.0, 0.0)
    stack = jnp.stack([jnp.asarray(l1), jnp.asarray(l2)])
    both = solvers.chan_circulant_eigenvalues(stack)
    assert both.shape == (2, 8, 8)
    mix = solvers.chan_circulant_eigenvalues(2.0 * stack[0] + 3.0 * stack[1])
    assert_array_roundoff(mix, 2.0 * both[0] + 3.0 * both[1], n_ops=64, dtype=DT, label="chan_linearity")
    assert_array_roundoff(both[0], solvers.chan_circulant_eigenvalues(stack[0]), n_ops=64, dtype=DT, label="chan_epoch")


def test_chan_positive_for_spd_and_strang_can_be_indefinite() -> None:
    """Chan's circulant of an SPD matrix is SPD; Strang's (central lags copied) is indefinite on a hand-built case."""
    a, lags = _bttb(10, 10, 4.0, 0.0)
    assert float(np.linalg.eigvalsh(a)[0]) > 0.0
    assert float(jnp.min(solvers.chan_circulant_eigenvalues(jnp.asarray(lags)))) > 0.0
    t = jnp.asarray([[3.0, 0.6, -0.5, 1.1, 0.3, -0.3]])  # SPD Toeplitz (min eigenvalue 0.41), Strang minimum -0.3
    n = 6
    dense = np.array([[float(t[0, abs(i - j)]) for j in range(n)] for i in range(n)])
    assert float(np.linalg.eigvalsh(dense)[0]) > 0.0
    strang = np.asarray(solvers.strang_circulant_eigenvalues(t[None]))
    chan = np.asarray(solvers.chan_circulant_eigenvalues(t[None]))
    assert float(strang.min()) < 0.0 < float(chan.min())


def test_strang_matches_central_lag_copy() -> None:
    """Strang circulant first column copies lags 0..n/2 and mirrors them; eigenvalues are its real FFT."""
    t = np.array([5.0, 3.0, 2.0, 1.5, 1.0, 0.5, 0.25])
    n = t.size
    col = np.array([t[j] if j <= n // 2 else t[n - j] for j in range(n)])
    got = np.asarray(solvers.strang_circulant_eigenvalues(jnp.asarray(t)[None, :][None]))[0, 0]
    assert_array_roundoff(got, np.real(np.fft.fft(col)), n_ops=n, dtype=DT, label="strang_eig")


def test_preconditioner_applies_inverse_circulant() -> None:
    """circulant_preconditioner(eig) maps v (flattened epoch, ny, nx) to the inverse of the BCCB matrix applied to v."""
    ny, nx, ne = 6, 5, 2
    rng = np.random.default_rng(12)
    eig = jnp.asarray(1.0 + rng.random((ne, ny, nx)))
    v = rng.standard_normal(ne * ny * nx)
    got = np.asarray(solvers.circulant_preconditioner(eig)(jnp.asarray(v)))
    ref = np.real(np.fft.ifft2(np.fft.fft2(v.reshape(ne, ny, nx)) / np.asarray(eig))).ravel()
    assert_array_roundoff(got, ref, n_ops=ny * nx, dtype=DT, label="prec_apply")


def test_preconditioner_nonpositive_eigenvalue_raises() -> None:
    """A non-positive eigenvalue raises ValueError naming the smallest eigenvalue (hand-built indefinite lag array)."""
    t = jnp.asarray([[3.0, 0.6, -0.5, 1.1, 0.3, -0.3]])[None]
    eig = solvers.strang_circulant_eigenvalues(t)
    smallest = float(jnp.min(eig))
    assert smallest < 0.0
    with pytest.raises(ValueError, match="smallest eigenvalue") as err:
        solvers.circulant_preconditioner(eig)
    assert f"{smallest:.3e}" in str(err.value)


def test_diagonal_circulant_eigenvalues_is_per_epoch_mean() -> None:
    """The Chan circulant of a diagonal D is mean(D) I: the per-epoch mean broadcast to (epoch, ny, nx)."""
    var = jnp.asarray(np.random.default_rng(13).random((3, 4, 5)) + 0.5)
    got = solvers.diagonal_circulant_eigenvalues(var)
    assert got.shape == (3, 4, 5)
    ref = np.broadcast_to(np.asarray(var).mean(axis=(1, 2), keepdims=True), (3, 4, 5))
    assert_array_roundoff(got, ref, n_ops=20, dtype=DT, label="diag_circulant")


# ---------------------------------------------------------------- SLQ


def test_slq_exact_on_diagonal_with_breakdown() -> None:
    """Breakdown is masked: a diagonal matrix with 3 distinct eigenvalues gives exact probe estimates, no NaN.

    Lanczos breaks down at step 3; every Rademacher probe estimate z' log(A) z equals sum log d (zero variance).
    """
    n = 30
    d = np.repeat([0.5, 2.0, 7.0], n // 3)
    mv = lambda v: jnp.asarray(d) * v  # noqa: E731
    probes = solvers.LogdetProbes(key=jax.random.key(1), n_probe=6, lanczos_steps=10)
    est = np.asarray(solvers.slq_estimates(mv, n, probes, dtype=DT))
    assert np.all(np.isfinite(est))
    for e in est:
        assert_roundoff(
            e - float(np.sum(np.log(d))),
            scale=float(np.sum(np.abs(np.log(d)))),
            n_ops=n * 10,
            dtype=DT,
            label="slq_breakdown",
        )


def test_slq_full_steps_unbiased_and_deterministic() -> None:
    """With lanczos_steps = n there is no truncation: estimates are unbiased for logdet (5 SE), key-deterministic."""
    n = 40
    a = jnp.asarray(_spd(n, 14, 40.0))
    exact = float(np.linalg.slogdet(np.asarray(a))[1])
    probes = solvers.LogdetProbes(key=jax.random.key(2), n_probe=400, lanczos_steps=n)
    est = solvers.slq_estimates(lambda v: a @ v, n, probes, dtype=DT)
    assert est.shape == (400,)
    assert_statistical(np.asarray(est), target=exact, label="slq_full_steps")
    again = solvers.slq_estimates(lambda v: a @ v, n, probes, dtype=DT)
    assert bool(jnp.all(est == again))
    other = solvers.LogdetProbes(key=jax.random.key(3), n_probe=400, lanczos_steps=n)
    assert not bool(jnp.all(est == solvers.slq_estimates(lambda v: a @ v, n, other, dtype=DT)))


def test_slq_truncation_estimate_is_same_probes_m_vs_2m() -> None:
    """The truncation estimate T = |mean SLQ_m - mean SLQ_2m| uses the same probes (design 3.1, 7 C08).

    T equals the difference of two separate runs, and the error of the m-step mean is within 5 SE plus T.
    """
    n = 100
    m = 6
    a = jnp.asarray(_spd(n, 15, 40.0))
    exact = float(np.linalg.slogdet(np.asarray(a))[1])
    key = jax.random.key(4)
    res = solvers.slq(lambda v: a @ v, n, solvers.LogdetProbes(key=key, n_probe=200, lanczos_steps=m), dtype=DT)
    e_m = solvers.slq_estimates(
        lambda v: a @ v, n, solvers.LogdetProbes(key=key, n_probe=200, lanczos_steps=m), dtype=DT
    )
    e_2m = solvers.slq_estimates(
        lambda v: a @ v, n, solvers.LogdetProbes(key=key, n_probe=200, lanczos_steps=2 * m), dtype=DT
    )
    t_ref = abs(float(jnp.mean(e_m)) - float(jnp.mean(e_2m)))
    assert_roundoff(
        float(res.truncation) - t_ref, scale=abs(exact), n_ops=n * 4 * m, dtype=DT, label="slq_T_vs_separate"
    )
    assert_roundoff(
        float(res.mean) - float(jnp.mean(e_m)), scale=abs(exact), n_ops=n * 4 * m, dtype=DT, label="slq_mean"
    )
    assert float(res.truncation) > 0.0
    se = float(res.std_error)
    assert se > 0.0
    assert_within_band(
        float(res.mean),
        ref=exact,
        band=5.0 * se + float(res.truncation),
        label="slq_err_within_5se_plus_T",
        band_kind="proposed",
    )


def test_slq_truncation_vanishes_when_converged() -> None:
    """When m steps already span the Krylov space (m = n/2 breakdown case), T is at round-off."""
    n = 30
    d = np.repeat([0.5, 2.0, 7.0], n // 3)
    probes = solvers.LogdetProbes(key=jax.random.key(5), n_probe=4, lanczos_steps=5)
    res = solvers.slq(lambda v: jnp.asarray(d) * v, n, probes, dtype=DT)
    assert_roundoff(
        float(res.truncation), scale=float(np.sum(np.abs(np.log(d)))), n_ops=n * 10, dtype=DT, label="slq_T_zero"
    )


def test_slq_size_check_and_jit() -> None:
    """Function slq raises ValueError when lanczos_steps > n and runs under jit with identical results."""
    a = jnp.asarray(_spd(12, 16, 5.0))
    with pytest.raises(ValueError, match="lanczos_steps"):
        solvers.slq_logdet(
            lambda v: a @ v, 12, solvers.LogdetProbes(key=jax.random.key(0), n_probe=2, lanczos_steps=13), dtype=DT
        )
    probes = solvers.LogdetProbes(key=jax.random.key(6), n_probe=5, lanczos_steps=12)
    eager = solvers.slq_logdet(lambda v: a @ v, 12, probes, dtype=DT)
    jitted = jax.jit(lambda p: solvers.slq_logdet(lambda v: a @ v, 12, p, dtype=DT))(probes)
    assert_roundoff(float(eager) - float(jitted), scale=abs(float(eager)), n_ops=12 * 12 * 4, dtype=DT, label="slq_jit")


def test_slq_probes_are_sequential_not_vmapped() -> None:
    """The probe axis is a lax.map (scan), never a vmap: a scan over probes and no probe-batched matvec."""
    n = 16
    a = jnp.asarray(_spd(n, 17, 5.0))
    probes = solvers.LogdetProbes(key=jax.random.key(7), n_probe=5, lanczos_steps=4)
    jaxpr = str(jax.make_jaxpr(lambda p: solvers.slq_estimates(lambda v: a @ v, n, p, dtype=DT))(probes))
    assert "scan" in jaxpr
    assert f"f64[5,{n}]" not in jaxpr
