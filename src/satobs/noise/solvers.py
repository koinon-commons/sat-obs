"""Matrix-free solvers of satobs.noise: CG, stochastic Lanczos quadrature, circulant builders (phase-04 design 3.2a).

Discretization: none; these are algorithms on a caller-supplied ``matvec`` of a symmetric positive definite operator.
AD modes: ``cg_solve`` is differentiable in reverse and forward mode through lineax's implicit adjoint (never reverse
mode through ``lax.while_loop``); ``slq_*`` use ``lax.map`` over probes and ``lax.scan`` over Lanczos steps and carry no
declared derivative (the operators that call them attach the trace-of-inverse derivative of design 5.1).
Claimed invariants: none here. Known limitations: ``DENSE_LIMIT`` is not enforced here; callers solve above it.

Notes
-----
Conjugate gradients stops when ``||b - A x||_2 <= atol + rtol ||b||_2`` (lineax ``CG`` with the 2-norm, not the default
max-norm, so the design's defect bound ``<= rtol ||b||`` is the 2-norm one). ``lineax.CG`` takes a ``preconditioner``
option, so the fallback local PCG of design 3.2 is not needed. T. Chan 1988, SIAM J. Sci. Stat. Comput. 9(4) and
Strang 1986, Stud. Appl. Math. 74 are TO BE READ FROM PRIMARY SOURCE by the auditor; the Chan eigenvalues here are the
diagonal of ``F* A F`` (the Frobenius-optimal circulant) which the unit tests verify against a dense matrix. SLQ follows
Ubaru, Chen and Saad 2017, SIAM J. Matrix Anal. Appl. 38(4) (TO BE READ FROM PRIMARY SOURCE).
"""

# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Float

from satobs.noise.operator import SolveConfig, SolveInfo

__all__ = [
    "LogdetProbes",
    "SlqResult",
    "cg_solve",
    "cg_solve_unchecked",
    "cg_solve_with_info",
    "chan_circulant_eigenvalues",
    "circulant_preconditioner",
    "diagonal_circulant_eigenvalues",
    "slq",
    "slq_estimates",
    "slq_logdet",
    "strang_circulant_eigenvalues",
]

_REGIME = (
    "regimes (design 3.2a): (i) a SumCovariance of a turbulence term and a named IndependentPixelNoise or "
    "DecorrelationNoise term with variance at least 1e-2 of the turbulence sill; (ii) a bare turbulence operator, "
    "family exponential or Matern 3/2 with range_ at most 10 pixel spacings, or Matern 5/2 with range_ at most 5. "
    "Add a named nugget through SumCovariance"
)


# --------------------------------------------------------------------------- probes


class LogdetProbes(eqx.Module):
    """Explicit PRNG key and static sizes of the stochastic Lanczos quadrature (``logdet()`` takes no key).

    Parameters
    ----------
    key
        PRNG key (typed key or raw uint32 pair) from which the ``n_probe`` Rademacher probes are drawn.
    n_probe
        Number of probes, at least 1 (static).
    lanczos_steps
        Lanczos steps m per probe, at least 1 (static); must not exceed the operator size (``check_size``).
    """

    key: Array
    n_probe: int = eqx.field(static=True)
    lanczos_steps: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static sizes (eqx hook)."""
        if self.n_probe < 1:
            raise ValueError(f"n_probe must be at least 1, got {self.n_probe}")
        if self.lanczos_steps < 1:
            raise ValueError(f"lanczos_steps must be at least 1, got {self.lanczos_steps}")

    def check_size(self, n: int) -> None:
        """Raise ``ValueError`` when ``lanczos_steps > n`` (the Krylov space has dimension at most n)."""
        if self.lanczos_steps > n:
            raise ValueError(f"lanczos_steps={self.lanczos_steps} exceeds the operator size n={n}")


# --------------------------------------------------------------------------- conjugate gradients


def _is_traced(x: Array) -> bool:
    """Return True when ``x`` is an abstract tracer (jit, grad or vmap), so Python-level checks cannot run."""
    try:
        float(jnp.sum(x))
    except jax.errors.JAXTypeError:
        return True
    return False


def _two_norm(x: Array) -> Array:
    return cast("Array", jnp.linalg.norm(x))


def _operator(matvec: Callable[[Array], Array], like: Array) -> lx.FunctionLinearOperator:
    return lx.FunctionLinearOperator(
        matvec, jax.ShapeDtypeStruct(like.shape, like.dtype), tags=lx.positive_semidefinite_tag
    )


def _cg(
    matvec: Callable[[Float[Array, " n"]], Float[Array, " n"]],
    b: Float[Array, " n"],
    config: SolveConfig,
    preconditioner: Callable[[Float[Array, " n"]], Float[Array, " n"]] | None,
    scale_ref: Float[Array, " n"] | None = None,
) -> tuple[Float[Array, " n"], Array, Array, Array]:
    """Return ``(x, steps, residual_norm, converged)`` as arrays (traceable).

    lineax tests ``atol + rtol |b_i|`` componentwise, which divides 0 by 0 for a right-hand side with exact zeros
    (unit vector, sparse column, block-structured system) and can stop at once with a wrong solution. The stopping scale
    is therefore the scalar ``atol_eff = config.atol + config.rtol ||scale_ref||_2`` passed with ``rtol = 0``, i.e. the
    design 3.1 rule ``||b - A x||_2 <= rtol ||b||_2`` (``scale_ref`` defaults to ``b``). For ``b`` exactly zero the
    solution is x = 0 with steps 0 and converged True; the solve runs on a safe nonzero stand-in so derivatives stay
    finite.
    """
    ref = b if scale_ref is None else scale_ref
    ref_norm = _two_norm(ref)
    # With scale_ref given, the zero test and the scale depend on the known scale_ref only; b is never inspected, so the
    # solve is linear (transposable) in b. Without scale_ref, b is its own scale.
    zero = ref_norm == 0.0
    b_in = jnp.where(zero, jnp.ones_like(b), b) if scale_ref is None else b
    scale = jax.lax.stop_gradient(config.atol + config.rtol * jnp.where(zero, 1.0, ref_norm))
    options: dict[str, Any] = {}
    if preconditioner is not None:
        options["preconditioner"] = _operator(preconditioner, b)
    solver = lx.CG(rtol=0.0, atol=cast("Any", scale), norm=_two_norm, max_steps=config.max_steps)
    sol = lx.linear_solve(_operator(matvec, b), b_in, solver, options=options, throw=False)
    x_raw = cast("Array", sol.value)
    x = jnp.where(zero, jnp.zeros_like(x_raw), x_raw)
    steps = jnp.where(zero, 0, cast("Array", sol.stats["num_steps"]))
    residual = _two_norm(b - matvec(x))
    return x, steps, residual, (sol.result == lx.RESULTS.successful) | zero


def cg_solve_unchecked(
    matvec: Callable[[Float[Array, " n"]], Float[Array, " n"]],
    b: Float[Array, " n"],
    *,
    config: SolveConfig,
    preconditioner: Callable[[Float[Array, " n"]], Float[Array, " n"]] | None = None,
    scale_ref: Float[Array, " n"] | None = None,
) -> tuple[Float[Array, " n"], Array, Array, Array]:
    """Solve ``A x = b`` by CG without raising; return arrays ``(x, steps, residual_norm, converged)``.

    The stopping rule is ``||b - A x||_2 <= atol + rtol ||scale_ref||_2`` with ``scale_ref`` defaulting to ``b``. Pass
    ``scale_ref`` when ``b`` is not the natural scale, for example the tangent solve of a custom JVP
    ``A t = dr - dA x``: the scale is then the known primal right-hand side, not the unknown tangent. Traceable under
    jit, vmap and reverse mode (lineax implicit adjoint; the linear solve is transposable in ``b``). The caller is
    responsible for checking ``converged``; the checked variants are ``cg_solve`` and ``cg_solve_with_info``.
    """
    return _cg(matvec, b, config, preconditioner, scale_ref)


def cg_solve_with_info(
    matvec: Callable[[Float[Array, " n"]], Float[Array, " n"]],
    b: Float[Array, " n"],
    *,
    config: SolveConfig,
    preconditioner: Callable[[Float[Array, " n"]], Float[Array, " n"]] | None = None,
) -> tuple[Float[Array, " n"], SolveInfo]:
    """Solve ``A x = b`` by (preconditioned) CG and return ``(x, SolveInfo(steps, residual_norm, rtol, converged))``.

    Outside jit only (``SolveInfo`` holds Python scalars). Never raises on non-convergence: ``info.converged`` is False
    and ``info.steps == max_steps``. The residual norm is the true 2-norm ``||b - A x||``. Differentiable through
    lineax's implicit adjoint (``x`` only).

    Parameters
    ----------
    matvec
        Symmetric positive definite linear map (may close over traced parameters).
    b
        Right-hand side.
    config
        Stopping rule; ``max_steps`` is the algorithmic cap.
    preconditioner
        Optional map applying ``M^-1`` (symmetric positive definite), for example ``circulant_preconditioner(...)``.

    Raises
    ------
    ValueError
        When called under jit (use ``cg_solve``).
    """
    x, steps, res, ok = _cg(matvec, b, config, preconditioner)
    if _is_traced(ok):
        raise ValueError("cg_solve_with_info returns Python diagnostics and cannot run under jit; use cg_solve")
    return x, SolveInfo(steps=int(steps), residual_norm=float(res), rtol=config.rtol, converged=bool(ok))


def cg_solve(
    matvec: Callable[[Float[Array, " n"]], Float[Array, " n"]],
    b: Float[Array, " n"],
    *,
    config: SolveConfig,
    preconditioner: Callable[[Float[Array, " n"]], Float[Array, " n"]] | None = None,
) -> Float[Array, " n"]:
    """Solve ``A x = b`` by (preconditioned) CG; raise ``RuntimeError`` naming ``max_steps`` if it does not converge.

    Outside jit the message carries the diagnostics (steps, residual norm, rtol); under jit the raise is an
    ``eqx.error_if`` with the same text without the numbers. See ``cg_solve_with_info`` for the arguments.

    Raises
    ------
    RuntimeError
        When the stopping rule is not met within ``config.max_steps`` steps.
    """
    x, steps, res, ok = _cg(matvec, b, config, preconditioner)
    base = f"conjugate gradients did not converge within max_steps={config.max_steps}; {_REGIME}"
    if _is_traced(ok):
        return cast("Array", eqx.error_if(x, jnp.logical_not(ok), base))
    if not bool(ok):
        raise RuntimeError(
            f"{base}. steps={int(steps)}, residual_norm={float(res):.3e}, "
            f"rtol={config.rtol:.3e}, ||b||={float(_two_norm(b)):.3e}"
        )
    return x


# --------------------------------------------------------------------------- circulants


def _axis_gather(lags: Array, index: Array, axis: int) -> Array:
    return jnp.take(lags, index, axis=axis)


def _weights(n: int, dtype: Any, axis: int, ndim: int) -> tuple[Array, Array, Array]:
    """Chan weights ``(n-j)/n``, ``j/n`` and the mirrored lag index ``(n-j) mod n`` along ``axis``."""
    j = jnp.arange(n)
    shape = [1] * ndim
    shape[axis] = n
    w0 = ((n - j) / n).astype(dtype).reshape(shape)
    w1 = (j / n).astype(dtype).reshape(shape)
    return w0, w1, (n - j) % n


def chan_circulant_eigenvalues(lags: Float[Array, "*epoch ny nx"]) -> Float[Array, "*epoch ny nx"]:
    """Eigenvalues of T. Chan's optimal circulant of a BTTB matrix, in tensor form (FFT of size n_s, not 4 n_s).

    ``lags[..., j, k]`` is the covariance at lag ``(j, k)`` with ``j, k >= 0``, symmetric in sign. Per axis the first
    circulant column is ``((n - j) t_j + j t_{n-j}) / n`` (the mean over the matrix diagonals that wrap onto lag j);
    the tensor product of the two axes is the Frobenius-closest block-circulant with circulant blocks, whose
    eigenvalues are the real 2D FFT. The map is linear in ``lags``, so the circulant of a sum is the sum of circulants.
    Leading axes (epochs) are independent blocks. Positivity is checked by ``circulant_preconditioner``.
    """
    ny, nx = lags.shape[-2], lags.shape[-1]
    out = lags
    for axis, n in ((-2, ny), (-1, nx)):
        w0, w1, mirror = _weights(n, lags.dtype, axis % lags.ndim, lags.ndim)
        out = w0 * out + w1 * _axis_gather(out, mirror, axis % lags.ndim)
    return jnp.real(jnp.fft.fft2(out, axes=(-2, -1)))


def strang_circulant_eigenvalues(lags: Float[Array, "*epoch ny nx"]) -> Float[Array, "*epoch ny nx"]:
    """Eigenvalues of Strang's circulant (central lags copied and mirrored per axis); may be indefinite.

    Same layout as ``chan_circulant_eigenvalues``. Strang's circulant is the named alternative, not used by default.
    """
    out = lags
    for axis in (-2, -1):
        a = axis % lags.ndim
        n = lags.shape[a]
        j = jnp.arange(n)
        out = _axis_gather(out, jnp.where(j <= n // 2, j, n - j), a)
    return jnp.real(jnp.fft.fft2(out, axes=(-2, -1)))


def diagonal_circulant_eigenvalues(variance: Float[Array, "epoch ny nx"]) -> Float[Array, "epoch ny nx"]:
    """Chan circulant of a diagonal ``D``: ``mean(D) I`` per epoch, broadcast to the input shape."""
    mean = jnp.mean(variance, axis=(-2, -1), keepdims=True)
    return jnp.broadcast_to(mean, variance.shape)


def circulant_preconditioner(
    eigenvalues: Float[Array, "epoch ny nx"],
) -> Callable[[Float[Array, " n"]], Float[Array, " n"]]:
    """Return ``v -> C^-1 v`` for the block-circulant ``C`` with these per-epoch eigenvalues (one FFT, one inverse FFT).

    ``v`` is flattened in (epoch, ny, nx) C order. Cost per application is two FFTs of size ``ny nx`` per epoch.

    Raises
    ------
    ValueError
        When a concrete eigenvalue is not strictly positive, naming the smallest eigenvalue. Under jit the check cannot
        run (traced values); callers build the eigenvalues outside jit or accept that the guarantee is documentary.
    """
    if not _is_traced(eigenvalues):
        smallest = float(jnp.min(eigenvalues))
        if not smallest > 0.0:
            raise ValueError(
                f"circulant preconditioner is not positive definite: smallest eigenvalue {smallest:.3e} <= 0; "
                "Chan's circulant of a positive definite matrix is positive definite, so the matrix is not (Strang's "
                "circulant can be indefinite); use preconditioner 'none' or add a named nugget"
            )
    shape = eigenvalues.shape

    def apply(v: Float[Array, " n"]) -> Float[Array, " n"]:
        y = jnp.fft.fft2(v.reshape(shape), axes=(-2, -1)) / eigenvalues
        return jnp.real(jnp.fft.ifft2(y, axes=(-2, -1))).reshape(v.shape)

    return apply


# --------------------------------------------------------------------------- stochastic Lanczos quadrature


class SlqResult(eqx.Module):
    """SLQ output: per-probe m-step estimates, their mean, the probe standard error and the truncation estimate T."""

    estimates: Float[Array, " probe"]
    mean: Float[Array, ""]
    std_error: Float[Array, ""]
    truncation: Float[Array, ""]


def _lanczos_pair(
    matvec: Callable[[Array], Array], z: Array, steps: int, m: int, tiny_tol: Array
) -> tuple[Array, Array]:
    """Run ``steps`` full-reorthogonalized Lanczos steps from ``z / ||z||``; return the m- and ``steps``-step estimates.

    Estimates are ``||z||^2 sum_j (e1' u_j)^2 log(theta_j)`` for the leading m x m and steps x steps blocks of the
    Lanczos tridiagonal (nested, so one run serves both). After a masked breakdown the remaining diagonal entries are 1
    and couplings 0: they add eigenvalue 1 with log 1 = 0, so there is no division by zero and no NaN.
    """
    n = z.shape[0]
    znorm2 = jnp.vdot(z, z)
    v0 = z / jnp.sqrt(znorm2)
    basis = jnp.zeros((steps, n), dtype=z.dtype).at[0].set(v0)
    one = jnp.ones((), dtype=z.dtype)

    def body(carry: tuple[Array, Array, Array], i: Array) -> tuple[tuple[Array, Array, Array], tuple[Array, Array]]:
        basis, beta_prev, active = carry
        v = basis[i]
        w = matvec(v)
        alpha = jnp.vdot(w, v)
        w = w - alpha * v - beta_prev * basis[jnp.maximum(i - 1, 0)] * (i > 0)
        for _ in range(2):  # "twice is enough": full reorthogonalization against the stored basis
            w = w - basis.T @ (basis @ w)
        beta = cast("Array", jnp.linalg.norm(w))
        still = active & (beta > tiny_tol * jnp.maximum(jnp.abs(alpha), one))
        safe = jnp.where(still, beta, one)
        nxt = jnp.where(still, w / safe, jnp.zeros_like(w))
        basis = basis.at[jnp.minimum(i + 1, steps - 1)].set(jnp.where(i + 1 < steps, nxt, basis[steps - 1]))
        beta_out = jnp.where(still, beta, jnp.zeros_like(beta))
        alpha_out = jnp.where(active, alpha, one)
        return (basis, beta_out, still), (alpha_out, beta_out)

    (_, _, _), (alphas, betas) = jax.lax.scan(
        body, (basis, jnp.zeros((), z.dtype), jnp.ones((), dtype=bool)), jnp.arange(steps)
    )

    def quad(k: int) -> Array:
        t = jnp.diag(alphas[:k]) + jnp.diag(betas[: k - 1], 1) + jnp.diag(betas[: k - 1], -1)
        eig = cast("tuple[Array, Array]", jnp.linalg.eigh(t))
        theta, u = eig
        return znorm2 * jnp.sum(u[0] ** 2 * jnp.log(jnp.where(theta > 0, theta, one)))

    return quad(m), quad(steps)


def _slq_pair(matvec: Callable[[Array], Array], n: int, probes: LogdetProbes, dtype: Any) -> tuple[Array, Array]:
    probes.check_size(n)
    m = probes.lanczos_steps
    steps = min(2 * m, n)
    # breakdown threshold: n unit round-offs of the dtype times the diagonal scale (derived, not a free constant)
    tol = jnp.asarray(n * np.finfo(np.dtype(dtype)).eps, dtype=dtype)
    keys = jax.random.split(probes.key, probes.n_probe)

    def one(key: Array) -> tuple[Array, Array]:
        z = jnp.where(jax.random.bernoulli(key, shape=(n,)), 1.0, -1.0).astype(dtype)
        return _lanczos_pair(matvec, z, steps, m, tol)

    return cast("tuple[Array, Array]", jax.lax.map(one, keys))


def slq_estimates(
    matvec: Callable[[Float[Array, " n"]], Float[Array, " n"]], n: int, probes: LogdetProbes, *, dtype: Any
) -> Float[Array, " probe"]:
    """Per-probe m-step SLQ estimates of ``log det A`` (Rademacher probes, ``lax.map``, full reorthogonalization).

    Parameters
    ----------
    matvec
        Symmetric positive definite map of size ``n``.
    n
        Operator size (static); ``probes.lanczos_steps <= n`` is checked.
    probes
        Key and static sizes. The output is deterministic for a fixed key.
    dtype
        Floating dtype of the probes and the Lanczos recurrence.

    Raises
    ------
    ValueError
        When ``probes.lanczos_steps > n``.
    """
    return _slq_pair(matvec, n, probes, dtype)[0]


def slq(
    matvec: Callable[[Float[Array, " n"]], Float[Array, " n"]], n: int, probes: LogdetProbes, *, dtype: Any
) -> SlqResult:
    """SLQ ``log det`` with the truncation estimate ``T = |mean SLQ_m - mean SLQ_2m|`` on the same probes.

    ``SLQ_2m`` uses ``min(2m, n)`` steps of the same Lanczos run (the m-step tridiagonal is the leading block of the
    2m-step one), so T estimates the truncation error of the m-step mean and not the probe noise. ``std_error`` is the
    across-probe standard error of the m-step estimates (zero for a single probe).
    """
    est_m, est_2m = _slq_pair(matvec, n, probes, dtype)
    k = probes.n_probe
    se = jnp.std(est_m, ddof=1) / jnp.sqrt(k) if k > 1 else jnp.zeros((), dtype=est_m.dtype)
    return SlqResult(
        estimates=est_m,
        mean=jnp.mean(est_m),
        std_error=se,
        truncation=jnp.abs(jnp.mean(est_m) - jnp.mean(est_2m)),
    )


def slq_logdet(
    matvec: Callable[[Float[Array, " n"]], Float[Array, " n"]], n: int, probes: LogdetProbes, *, dtype: Any
) -> Float[Array, ""]:
    """Mean of the per-probe SLQ estimates of ``log det A`` (see ``slq_estimates``)."""
    return jnp.mean(slq_estimates(matvec, n, probes, dtype=dtype))
