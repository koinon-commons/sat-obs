"""Stationary turbulent-atmosphere covariance on a regular grid and on scattered points (phase-04 design 3.2, 3.4).

Discretization: grid operator is block-Toeplitz with Toeplitz blocks (BTTB), applied exactly by circulant embedding
of size (2 ny)(2 nx) with FFTs; the points operator evaluates the kernel on the fly in row blocks (``lax.map`` over
blocks of ``block_rows`` rows, memory ``O(block_rows n)``). Epochs are independent (``I_epoch (x) C_s``), the stacked
vector is ordered ``vec(epoch, pixel)`` with row-major pixels (D10). Design order: exact (round-off) for ``matvec``,
``dense`` and ``sample``; ``solve`` is conjugate gradients to the stated ``rtol``; ``logdet`` is stochastic Lanczos
quadrature (SLQ), so ``is_exact_logdet`` is False. AD modes: ``matvec`` and ``sample`` jvp, vjp, hvp; ``solve`` and
``logdet`` jvp, vjp only (implicit adjoint and probe trace, second order raises ``ValueError``); coordinates are static
data. Claimed invariants: covariance_spd, operator_consistency, covariance_transform. Known limitations: sill and
``range_`` positive (no nugget: white noise enters only through ``IndependentPixelNoise``); half-integer Matern
smoothness only; the embedding must be nonnegative definite for ``sample`` (raises, never clips); the points operator
samples by dense Cholesky for ``n_pixel <= DENSE_LIMIT`` only.

Notes
-----
Working parameterisation (design 3.4): ``range_`` is the length rho of the kernel written in ``r = h / rho`` and
``sill`` is the total variance at zero lag, ``C(0) = sill``, no nugget. Exponential:
``C(h) = sill exp(-h / rho)``. Matern
(Stein 1999; Rasmussen and Williams 2006 ch. 4):
``C(h) = sill 2^(1 - nu) / Gamma(nu) (sqrt(2 nu) r)^nu K_nu(sqrt(2 nu) r)``, whose half-integer reductions with
``s = sqrt(2 nu) r`` are ``exp(-s)``, ``(1 + s) exp(-s)`` and ``(1 + s + s^2 / 3) exp(-s)``; nu = 1/2 is the
exponential family. The reductions are re-derived independently in
``tests/verification/noise/test_kernel_bessel.py``.

The structure function of a stationary zero-mean field is ``D(h) = E[(x(p) - x(p + h))^2] = 2 (C(0) - C(h))``
(DERIVED; registry ``lohman_simons2005``: ``C_n = sigma^2 - S / 2``). Power-law regimes of the atmospheric structure
function (Hanssen 2001, exponent 5/3, eq. 4.7.10; registry ``hanssen2001``) have no finite sill and are not
implemented; exponential and Matern forms with a finite sill are the supported surrogates over the tile scale.
``emardson2003`` (Emardson, Simons and Webb 2003, Table 1) gives the empirical neutral-delay scaling and enters through
the metadata references and the docs only.

Sampling by circulant embedding (Wood and Chan 1994; Dietrich and Newsam 1997, TO BE READ FROM PRIMARY SOURCE): with
embedding eigenvalues ``lam = fft2(c)`` of size ``M = 4 ny nx``, ``y = Re fft2(sqrt(lam / M) (a + i b))`` with ``a, b``
independent standard normal has covariance ``c`` (derivation in ``sample``). Eigenvalues below ``-tol`` raise, where
``tol = log2(M) u sum|c|`` is the FFT round-off bound on an eigenvalue; eigenvalues in ``[-tol, 0)`` are round-off
and enter as 0 (the dropped variance is at most ``M tol``, below the sample round-off).
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax, equinox and lineax signatures (docs/decisions/tooling.md)
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, ClassVar, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from satobs.core.interfaces import ModelMetadata
from satobs.geometry import conventions
from satobs.geometry.grid import RegularGrid
from satobs.noise.operator import (
    DENSE_LIMIT,
    AbstractNoiseOperator,
    SolveConfig,
    SolveInfo,
)
from satobs.noise.solvers import (
    LogdetProbes,
    SlqResult,
    cg_solve,
    cg_solve_unchecked,
    cg_solve_with_info,
    chan_circulant_eigenvalues,
    circulant_preconditioner,
    slq,
    slq_estimates,
    slq_logdet,
)

__all__ = [
    "FAMILIES",
    "MATERN_NU",
    "TURBULENCE_NON_SMOOTH",
    "TurbulenceOnGrid",
    "TurbulenceOnPoints",
    "covariance_function",
    "embedding_eigenvalues",
    "empirical_structure_function",
    "structure_function",
]

FAMILIES: tuple[str, ...] = ("exponential", "matern")
"""Kernel families. Matern smoothness nu is one of ``MATERN_NU`` (static); nu = 1/2 is the exponential family."""

MATERN_NU: tuple[float, ...] = (0.5, 1.5, 2.5)
"""Supported half-integer smoothness: ``jax.scipy.special`` has no differentiable K_nu; closed forms are elementary."""

_EXPONENTIAL_NU = MATERN_NU[0]
_S_SILL = "sill=0: covariance singular, logdet=-inf"
_S_RANGE = "range_=0: pixels decouple, kernel kink"
_S_EMBED = "circulant embedding eigenvalue=0: sample undefined"
TURBULENCE_NON_SMOOTH: tuple[str, ...] = (_S_SILL, _S_RANGE, _S_EMBED)
_NA = "n/a: covariance operator on a stack-ordered vector, no reference point"
_NA_DATE = "n/a: covariance operator on a stack-ordered vector, no reference date"
_TERMS: tuple[str, ...] = ("turbulent_atmosphere",)
_EMBED_MSG = "a nonnegative definite embedding is required"


def _conventions(kind: str) -> dict[str, str]:
    out = conventions.standard_conventions(reference_point=_NA, reference_date=_NA_DATE)
    out["error_terms"] = ",".join(_TERMS)
    out["vector_order"] = "vec(epoch, pixel), pixel row-major p = i nx + j (D10); epochs independent"
    out["sill"] = "total variance at zero lag, C(0) = sill, no nugget (m^2)"
    out["range_"] = "length rho of the kernel in r = h / rho; exponential C = sill exp(-h / rho) (metres)"
    out["geometry"] = kind
    return out


def _metadata(key: str, name: str, kind: str) -> ModelMetadata:
    return ModelMetadata(
        key=key,
        name=name,
        references=("doi:10.1007/0-306-47633-9", "doi:10.1029/2002JB001781", "doi:10.1029/2004GC000841"),
        ad_modes=("jvp", "vjp", "hvp"),
        non_smooth=TURBULENCE_NON_SMOOTH,
        invariants=("covariance_spd", "operator_consistency", "covariance_transform"),
        validity={"sill": (0.0, math.inf), "range_": (0.0, math.inf)},
        conventions=_conventions(kind),
    )


_GRID_META = _metadata(
    "noise.turbulence_grid",
    "Stationary turbulent-atmosphere covariance on a regular grid (circulant embedding)",
    "grid",
)
_POINTS_META = _metadata(
    "noise.turbulence_points",
    "Stationary turbulent-atmosphere covariance on scattered points (blocked kernel)",
    "points",
)


# --------------------------------------------------------------------------- kernel forms


def _check_family(family: str, nu: float) -> None:
    """Raise ``ValueError`` for an unknown family or an unsupported smoothness."""
    if family not in FAMILIES:
        raise ValueError(f"family={family!r}; expected one of {FAMILIES}")
    if nu not in MATERN_NU:
        raise ValueError(f"nu={nu!r}; only half-integer smoothness {MATERN_NU} is implemented")
    if family == "exponential" and nu != _EXPONENTIAL_NU:
        raise ValueError(f"family 'exponential' is nu={_EXPONENTIAL_NU}; got nu={nu!r}")


def _correlation(r: Float[Array, "*b"], family: str, nu: float) -> Float[Array, "*b"]:
    """Return the unit-sill kernel ``C(h) / sill`` at ``r = h / rho`` (closed half-integer Matern forms)."""
    _check_family(family, nu)
    s = math.sqrt(2.0 * nu) * r
    if nu == MATERN_NU[0]:
        poly = jnp.ones_like(s)
    elif nu == MATERN_NU[1]:
        poly = 1.0 + s
    else:
        poly = 1.0 + s + s * s / 3.0
    return poly * jnp.exp(-s)


def covariance_function(
    h: Float[Array, "*b"], sill: Float[Array, ""], range_: Float[Array, ""], *, family: str, nu: float
) -> Float[Array, "*b"]:
    """Covariance ``C(h)`` of the stationary field at lag distance ``h >= 0`` (``C(0) = sill``, rho = ``range_``).

    Parameters
    ----------
    h
        Lag distances (metres), nonnegative.
    sill
        Total variance at zero lag (m^2), positive.
    range_
        Length rho of the kernel in ``r = h / rho`` (metres), positive.
    family, nu
        ``"exponential"`` with ``nu = 1/2``, or ``"matern"`` with ``nu`` in ``MATERN_NU``.

    Raises
    ------
    ValueError
        For an unknown family or unsupported ``nu``.
    """
    return sill * _correlation(h / range_, family, nu)


def structure_function(
    h: Float[Array, "*b"], sill: Float[Array, ""], range_: Float[Array, ""], *, family: str, nu: float
) -> Float[Array, "*b"]:
    """Structure function ``D(h) = E[(x(p) - x(p + h))^2] = 2 (C(0) - C(h))`` of the same stationary field (DERIVED)."""
    return 2.0 * (sill - covariance_function(h, sill, range_, family=family, nu=nu))


def _is_tracer(x: Any) -> bool:
    """Return True when ``x`` is an abstract tracer (jit, grad, vmap), so Python-level value checks cannot run."""
    try:
        float(jnp.sum(x))
    except jax.errors.JAXTypeError:
        return True
    return False


def _check_positive(sill: Array, range_: Array) -> None:
    """Concrete validation of the parameters (skipped under tracing)."""
    if _is_tracer(sill) or _is_tracer(range_):
        return
    if not float(sill) > 0.0 or not float(range_) > 0.0:
        raise ValueError(f"sill and range_ must be positive; got sill={float(sill)}, range_={float(range_)}")


def _dtype_of(x: Array) -> Any:
    return jnp.result_type(x, float)


# --------------------------------------------------------------------------- grid lags and the embedding


def _wrapped_lags(n: int) -> Int[Array, " m"]:
    """Integer lags of a size-2n embedding axis: 0, 1, ..., n, n - 1, ..., 1 (entry n is unused by the matvec)."""
    k = jnp.arange(2 * n)
    return jnp.minimum(k, 2 * n - k)


def _lag_distances(grid: RegularGrid, ky: Array, kx: Array) -> Array:
    """Distance of integer lags ``(ky, kx)`` (broadcast to ``(len(ky), len(kx))``) on the grid spacings."""
    return jnp.sqrt((ky[:, None] * abs(grid.dy)) ** 2 + (kx[None, :] * abs(grid.dx)) ** 2)


def embedding_eigenvalues(
    grid: RegularGrid, sill: Float[Array, ""], range_: Float[Array, ""], *, family: str, nu: float
) -> Float[Array, "my mx"]:
    """Eigenvalues of the (2 ny, 2 nx) block-circulant embedding of the grid covariance (real FFT of the lag array)."""
    h = _lag_distances(grid, _wrapped_lags(grid.ny), _wrapped_lags(grid.nx))
    c = covariance_function(jax.lax.stop_gradient(h), sill, range_, family=family, nu=nu)
    return jnp.real(jnp.fft.fft2(c))


def _embedding_tolerance(grid: RegularGrid, sill: Array, range_: Array, family: str, nu: float, dtype: Any) -> Array:
    """FFT round-off bound on one embedding eigenvalue: ``log2(M) u sum|c|`` with ``M = 4 ny nx``."""
    h = _lag_distances(grid, _wrapped_lags(grid.ny), _wrapped_lags(grid.nx))
    c = covariance_function(jax.lax.stop_gradient(h), sill, range_, family=family, nu=nu)
    m = 4 * grid.ny * grid.nx
    u = float(np.finfo(np.dtype(dtype)).eps) / 2.0
    return math.log2(m) * u * jnp.sum(jnp.abs(c))


def _apply_embedding(lam: Array, x: Float[Array, "epoch ny nx"]) -> Float[Array, "epoch ny nx"]:
    """Apply the BTTB covariance to each epoch block: zero-pad to (2 ny, 2 nx), multiply in Fourier space, crop."""
    ny, nx = x.shape[-2], x.shape[-1]
    padded = jnp.zeros((*x.shape[:-2], 2 * ny, 2 * nx), dtype=x.dtype).at[..., :ny, :nx].set(x)
    y = jnp.fft.ifft2(jnp.fft.fft2(padded, axes=(-2, -1)) * lam, axes=(-2, -1))
    return jnp.real(y)[..., :ny, :nx]


# --------------------------------------------------------------------------- empirical structure function


def empirical_structure_function(
    x: Float[Array, "epoch pixel"],
    grid: RegularGrid,
    stable: Bool[Array, " pixel"],
    lags: tuple[int, ...],
    *,
    direction: tuple[int, int] = (0, 1),
) -> tuple[Float[Array, " lag"], Int[Array, " lag"]]:
    """Empirical structure function ``mean((x(p) - x(p + k d))^2)`` over pairs fully inside the grid and both stable.

    Parameters
    ----------
    x
        Values, ``(epoch, pixel)``, pixels row-major on ``grid``. Entries at unstable pixels are never read.
    grid
        The grid (shape only; spacings enter through the lag distances computed by the caller).
    stable
        Pixels admitted to a pair (both members must be stable).
    lags
        Integer lags ``k >= 0`` in units of the step ``direction`` (static).
    direction
        Nonnegative integer step ``(d_row, d_col)`` per lag unit: ``(0, 1)`` along x (default), ``(1, 0)`` along y,
        ``(1, 1)`` diagonal (distance ``k sqrt(dx^2 + dy^2)`` for square pixels).

    Returns
    -------
    values, counts
        Per-lag mean squared difference over all epochs and admissible pairs, and the pair counts (pairs times
        epochs). A lag with no admissible pair has count 0 and value NaN.
    """
    dr, dc = direction
    if dr < 0 or dc < 0 or (dr == 0 and dc == 0):
        raise ValueError(f"direction must be a nonzero step with nonnegative components, got {direction}")
    if any(k < 0 for k in lags):
        raise ValueError(f"lags must be nonnegative integers, got {lags}")
    ny, nx = grid.ny, grid.nx
    xg = x.reshape(x.shape[0], ny, nx)
    sg = stable.reshape(ny, nx)
    values: list[Array] = []
    counts: list[Array] = []
    for k in lags:
        a, b = k * dr, k * dc
        if a >= ny or b >= nx:
            values.append(jnp.asarray(jnp.nan, dtype=x.dtype))
            counts.append(jnp.asarray(0))
            continue
        ok = sg[a:, b:] & sg[: ny - a, : nx - b]
        d = jnp.where(ok, xg[:, a:, b:] - xg[:, : ny - a, : nx - b], 0.0)
        cnt = jnp.sum(ok) * x.shape[0]
        values.append(jnp.where(cnt > 0, jnp.sum(d * d) / jnp.maximum(cnt, 1), jnp.nan))
        counts.append(cnt)
    return jnp.stack(values), jnp.stack(counts)


# --------------------------------------------------------------------------- derivative guards


def _theta_leaves(op: Any) -> Any:
    """Select the differentiable parameters ``(sill, range_)`` of an operator pytree."""
    return op.sill, op.range_


@jax.custom_jvp
def _first_order_barrier(*values: Array) -> tuple[Array, ...]:
    """Identity on its arguments whose own derivative raises ``ValueError``.

    The first-order rules of ``solve`` and ``logdet`` pass their parameters through it before any solver call, so a
    second derivative (the rule differentiated again, eagerly or inside a staged jaxpr under jit) meets the barrier
    first and fails with a clear message instead of an error from inside lineax.
    """
    return values


@_first_order_barrier.defjvp
def _first_order_barrier_jvp(primals: tuple[Array, ...], tangents: tuple[Array, ...]) -> tuple[Any, Any]:
    raise ValueError(
        "second-order derivative (hvp) of solve and logdet of a turbulence operator is an undeclared AD mode: "
        "the CG solve uses the implicit adjoint and the SLQ logdet the probe trace, first order only"
    )


def _solve_theta(op: Any, sill: Array, range_: Array, b: Array) -> Array:
    mv, pre = op._operator_actions(sill, range_)
    return cg_solve(mv, b, config=op.solve_config, preconditioner=pre)


@jax.custom_jvp
def _solve_op(op: Any, b: Float[Array, " n"]) -> Float[Array, " n"]:
    """``C(theta)^-1 b`` by (preconditioned) CG; first-order derivative by the implicit adjoint (custom rule below)."""
    return _solve_theta(op, op.sill, op.range_, b)


@_solve_op.defjvp
def _solve_op_jvp(primals: tuple[Any, Array], tangents: tuple[Any, Array]) -> tuple[Array, Array]:
    """``dx = C^-1 (db - dC x)`` with ``dC x`` the forward derivative of the matvec in (sill, range_)."""
    op, b = primals
    top, tb = tangents
    sill, range_, b = _first_order_barrier(op.sill, op.range_, b)
    op = eqx.tree_at(_theta_leaves, op, (sill, range_))
    x = _solve_op(op, b)

    def apply(s: Array, r: Array) -> Array:
        return op._operator_actions(s, r)[0](x)

    dcx = jax.jvp(apply, (op.sill, op.range_), (top.sill, top.range_))[1]
    # The tangent solve must be transposable in the (unknown) tangent right-hand side, and `cg_solve` raises through
    # eqx.error_if (not transposable). `custom_linear_solve` is linear in its right-hand side by construction and
    # transposes by applying the (symmetric) solve to a known cotangent, so the unchecked CG only ever sees known
    # vectors; its stopping scale is the known primal right-hand side `b`. The primal solve `x` is the checked one.
    mv, pre = op._operator_actions(op.sill, op.range_)

    def solve(_: Callable[[Array], Array], v: Array) -> Array:
        return cg_solve_unchecked(mv, v, config=op.solve_config, preconditioner=pre, scale_ref=b)[0]

    dx = jax.lax.custom_linear_solve(mv, tb - dcx, solve, symmetric=True)
    return x, dx


def _probe_vectors(probes: LogdetProbes, n: int, dtype: Any) -> Array:
    """Rademacher probes ``(n_probe, n)`` drawn exactly as ``solvers.slq_estimates`` draws them (same key split)."""
    keys = jax.random.split(probes.key, probes.n_probe)

    def one(k: Array) -> Array:
        return jnp.where(jax.random.bernoulli(k, shape=(n,)), 1.0, -1.0).astype(dtype)

    return jax.vmap(one)(keys)


def _logdet_theta(op: Any, sill: Array, range_: Array) -> Array:
    mv = op._operator_actions(sill, range_)[0]
    return slq_logdet(mv, op.size, op.probes, dtype=_dtype_of(sill))


@jax.custom_jvp
def _logdet_op(op: Any) -> Array:
    """SLQ ``logdet C(theta)``; first-order derivative ``tr(C^-1 dC)`` by the same probes (custom rule below)."""
    return _logdet_theta(op, op.sill, op.range_)


@_logdet_op.defjvp
def _logdet_op_jvp(primals: tuple[Any], tangents: tuple[Any]) -> tuple[Array, Array]:
    """``d logdet = mean_i z_i^T C^-1 (dC z_i)`` over the Rademacher probes of the SLQ estimate (DERIVED)."""
    (op,) = primals
    (top,) = tangents
    sill, range_ = _first_order_barrier(op.sill, op.range_)
    op = eqx.tree_at(_theta_leaves, op, (sill, range_))
    dtype = _dtype_of(op.sill)
    mv, pre = op._operator_actions(op.sill, op.range_)
    z = _probe_vectors(op.probes, op.size, dtype)

    def one(zi: Array) -> Array:
        w = cg_solve(mv, zi, config=op.solve_config, preconditioner=pre)

        def apply(s: Array, r: Array) -> Array:
            return op._operator_actions(s, r)[0](zi)

        dcz = jax.jvp(apply, (op.sill, op.range_), (top.sill, top.range_))[1]
        return jnp.vdot(w, dcz)

    tangent = jnp.mean(jax.lax.map(one, z))
    return _logdet_theta(op, op.sill, op.range_), tangent


def _logdet_estimates(op: Any) -> Float[Array, " probe"]:
    mv = op._operator_actions(op.sill, op.range_)[0]
    return slq_estimates(mv, op.size, op.probes, dtype=_dtype_of(op.sill))


# --------------------------------------------------------------------------- grid operator


class TurbulenceOnGrid(AbstractNoiseOperator):
    """Stationary turbulent-atmosphere covariance ``I_epoch (x) C_s`` on a regular grid, applied by FFT.

    Parameters
    ----------
    grid
        The regular grid (static); pixels row-major, spacings ``|dx|``, ``|dy|`` set the lag distances.
    sill
        Total variance at zero lag ``C(0)`` (m^2), positive.
    range_
        Kernel length rho (metres), positive; see the module notes.
    family, nu
        ``"exponential"`` with ``nu = 1/2`` or ``"matern"`` with ``nu`` in ``MATERN_NU`` (static).
    n_epoch
        Number of independent epochs (static).
    solve_config
        CG stopping rule; ``max_steps = 500`` for every iterative grid operator (design 3.2a), ``rtol`` from
        ``SolveConfig.for_dtype`` with the caller's ``cond_bound``.
    probes
        Key and sizes of the SLQ ``logdet``.
    """

    grid: RegularGrid = eqx.field(static=True)
    sill: Float[Array, ""]
    range_: Float[Array, ""]
    family: str = eqx.field(static=True)
    nu: float = eqx.field(static=True)
    n_epoch: int = eqx.field(static=True)
    solve_config: SolveConfig
    probes: LogdetProbes
    metadata: ClassVar[ModelMetadata] = _GRID_META  # pyright: ignore[reportIncompatibleVariableOverride]  # CP2 fallback

    def __check_init__(self) -> None:
        """Validate the static configuration and, when concrete, the parameters."""
        _check_family(self.family, self.nu)
        if self.n_epoch < 1:
            raise ValueError(f"n_epoch must be at least 1, got {self.n_epoch}")
        _check_positive(self.sill, self.range_)
        self.probes.check_size(self.size)

    # ---- interface properties -------------------------------------------------------------------------
    @property
    def size(self) -> int:
        """Operator dimension ``n_epoch ny nx``."""
        return self.n_epoch * self.grid.ny * self.grid.nx

    @property
    def included_error_terms(self) -> tuple[str, ...]:
        """``("turbulent_atmosphere",)``."""
        return _TERMS

    @property
    def is_exact_logdet(self) -> bool:
        """False: ``logdet`` is a stochastic Lanczos quadrature estimate."""
        return False

    # ---- internals ------------------------------------------------------------------------------------
    def _lags(self, sill: Array, range_: Array) -> Float[Array, "ny nx"]:
        """Covariance at the nonnegative integer lags ``(j, k)``, ``j < ny``, ``k < nx``."""
        h = _lag_distances(self.grid, jnp.arange(self.grid.ny), jnp.arange(self.grid.nx))
        return covariance_function(jax.lax.stop_gradient(h), sill, range_, family=self.family, nu=self.nu)

    def _operator_actions(
        self, sill: Array, range_: Array
    ) -> tuple[Callable[[Array], Array], Callable[[Array], Array]]:
        """Return ``(matvec, preconditioner)`` for the given parameters; the eigenvalues are computed once."""
        lam = embedding_eigenvalues(self.grid, sill, range_, family=self.family, nu=self.nu)
        shape = (self.n_epoch, self.grid.ny, self.grid.nx)

        def matvec(x: Array) -> Array:
            return _apply_embedding(lam, x.reshape(shape)).reshape(x.shape)

        chan = chan_circulant_eigenvalues(self._lags(sill, range_))
        eig = jnp.broadcast_to(chan, shape)
        return matvec, circulant_preconditioner(eig)

    # ---- interface ------------------------------------------------------------------------------------
    def _circulant_eigenvalues(self) -> Float[Array, "epoch ny nx"]:
        """T. Chan optimal circulant eigenvalues of the spatial block, repeated for each epoch (design 3.2a)."""
        chan = chan_circulant_eigenvalues(self._lags(self.sill, self.range_))
        return jnp.broadcast_to(chan, (self.n_epoch, self.grid.ny, self.grid.nx))

    def matvec(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        """Apply ``I_epoch (x) C_s`` exactly (2D FFT of size 4 ny nx per epoch)."""
        lam = embedding_eigenvalues(self.grid, self.sill, self.range_, family=self.family, nu=self.nu)
        return _apply_embedding(lam, x.reshape(self.n_epoch, self.grid.ny, self.grid.nx)).reshape(x.shape)

    def solve(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        """Apply ``C^-1`` by Chan-preconditioned CG; ``RuntimeError`` naming ``max_steps`` if it does not converge."""
        return _solve_op(self, x)

    def solve_with_info(self, x: Float[Array, " n"]) -> tuple[Float[Array, " n"], SolveInfo]:
        """Return ``(solution, SolveInfo)``; outside jit, non-convergence is reported in ``info`` and never raises."""
        mv, pre = self._operator_actions(self.sill, self.range_)
        return cg_solve_with_info(mv, x, config=self.solve_config, preconditioner=pre)

    def logdet(self) -> Float[Array, ""]:
        """Stochastic Lanczos quadrature estimate of ``log det C`` (deterministic for the fixed probe key)."""
        return _logdet_op(self)

    def logdet_estimates(self) -> Float[Array, " probe"]:
        """Per-probe SLQ estimates (their mean is ``logdet()``), for ``assert_statistical``."""
        return _logdet_estimates(self)

    def logdet_slq(self) -> SlqResult:
        """SLQ result with the probe standard error and the truncation estimate ``T`` (``m`` against ``2m`` steps)."""
        mv = self._operator_actions(self.sill, self.range_)[0]
        return slq(mv, self.size, self.probes, dtype=_dtype_of(self.sill))

    def sample(self, key: PRNGKeyArray) -> Float[Array, " n"]:
        """Draw ``N(0, C)`` by circulant embedding, one independent field per epoch.

        Raises
        ------
        ValueError
            When an embedding eigenvalue is below ``-tol`` (the embedding is not nonnegative definite; never clipped).
            Under jit the check is an ``eqx.error_if`` (``EqxRuntimeError``).
        """
        ny, nx = self.grid.ny, self.grid.nx
        dtype = _dtype_of(self.sill)
        lam = embedding_eigenvalues(self.grid, self.sill, self.range_, family=self.family, nu=self.nu)
        tol = _embedding_tolerance(self.grid, self.sill, self.range_, self.family, self.nu, dtype)
        lam_min = jnp.min(lam)
        msg = (
            f"{_EMBED_MSG}: circulant embedding of the {ny} by {nx} grid has a negative eigenvalue; "
            "reduce range_ relative to the grid extent or use a smoother family"
        )
        if _is_tracer(lam_min):
            lam = eqx.error_if(lam, lam_min < -tol, msg)
        elif float(lam_min) < -float(tol):
            raise ValueError(f"{msg} (smallest eigenvalue {float(lam_min):.3e} < -{float(tol):.3e})")
        # Y = fft2(W), W_m = sqrt(lam_m / M) xi_m, xi = a + i b:
        # E[Y_k conj(Y_k')] = 2 (1/M) sum_m lam_m exp(-2 pi i m (k - k')) = 2 c_{k-k'}
        # and E[xi_m xi_m'] = 0, so Re Y has covariance c (and so has Im Y, an unused second draw).
        pos = lam > 0.0
        root = jnp.where(pos, jnp.sqrt(jnp.where(pos, lam, 1.0)), 0.0) / math.sqrt(4 * ny * nx)
        z = jax.random.normal(key, (self.n_epoch, 2 * ny, 2 * nx, 2), dtype=dtype)
        w = root * (z[..., 0] + 1j * z[..., 1])
        return jnp.real(jnp.fft.fft2(w, axes=(-2, -1)))[..., :ny, :nx].reshape(self.size)

    def dense(self) -> Float[Array, "n n"]:
        """Dense ``I_epoch (x) C_s`` (``ValueError`` naming ``DENSE_LIMIT`` when ``n > DENSE_LIMIT``)."""
        if self.size > DENSE_LIMIT:
            raise ValueError(f"dense() needs n={self.size} <= DENSE_LIMIT={DENSE_LIMIT}; use matvec, solve or sample")
        ny, nx = self.grid.ny, self.grid.nx
        iy, ix = jnp.divmod(jnp.arange(ny * nx), nx)
        ky = jnp.abs(iy[:, None] - iy[None, :]) * abs(self.grid.dy)
        kx = jnp.abs(ix[:, None] - ix[None, :]) * abs(self.grid.dx)
        h = jax.lax.stop_gradient(jnp.sqrt(ky**2 + kx**2))
        c = covariance_function(h, self.sill, self.range_, family=self.family, nu=self.nu)
        return jnp.kron(jnp.eye(self.n_epoch, dtype=c.dtype), c)

    def empirical_structure_function(
        self, x: Float[Array, "epoch pixel"], lags: tuple[int, ...], *, direction: tuple[int, int] = (0, 1)
    ) -> Float[Array, " lag"]:
        """Empirical structure function of ``x`` on this grid with every pixel stable (values only)."""
        stable = jnp.ones((self.grid.ny * self.grid.nx,), dtype=bool)
        return empirical_structure_function(x, self.grid, stable, lags, direction=direction)[0]


# --------------------------------------------------------------------------- scattered points


class TurbulenceOnPoints(AbstractNoiseOperator):
    """Stationary turbulent-atmosphere covariance ``I_epoch (x) C_s`` on scattered pixels, kernel evaluated in blocks.

    ``matvec`` is O(n^2) time and O(``block_rows`` n) memory (``lax.map`` over row blocks, each block checkpointed so
    reverse mode stores no kernel block). ``solve`` is unpreconditioned CG (design 3.2a: points have no Toeplitz
    structure; add a named nugget through ``SumCovariance`` outside the regime). ``sample`` uses a dense Cholesky for
    ``n_pixel <= DENSE_LIMIT`` and raises above it naming ``TurbulenceOnGrid``. Parameters as for ``TurbulenceOnGrid``,
    with ``points`` ``(pixel, 2)`` coordinates (static data, never differentiated) and ``block_rows`` (static).
    """

    points: Float[Array, "pixel 2"]
    sill: Float[Array, ""]
    range_: Float[Array, ""]
    family: str = eqx.field(static=True)
    nu: float = eqx.field(static=True)
    n_epoch: int = eqx.field(static=True)
    block_rows: int = eqx.field(static=True)
    solve_config: SolveConfig
    probes: LogdetProbes
    metadata: ClassVar[ModelMetadata] = _POINTS_META  # pyright: ignore[reportIncompatibleVariableOverride]  # CP2 fallback

    def __check_init__(self) -> None:
        """Validate the static configuration and, when concrete, the parameters."""
        _check_family(self.family, self.nu)
        if self.n_epoch < 1:
            raise ValueError(f"n_epoch must be at least 1, got {self.n_epoch}")
        if self.block_rows < 1:
            raise ValueError(f"block_rows must be at least 1, got {self.block_rows}")
        if jnp.ndim(self.points) != 2 or jnp.shape(self.points)[1] != 2:
            raise ValueError(f"points shape {jnp.shape(self.points)}; expected (pixel, 2)")
        _check_positive(self.sill, self.range_)
        self.probes.check_size(self.size)

    @property
    def n_pixel(self) -> int:
        """Number of pixels per epoch."""
        return int(jnp.shape(self.points)[0])

    @property
    def size(self) -> int:
        """Operator dimension ``n_epoch n_pixel``."""
        return self.n_epoch * self.n_pixel

    @property
    def included_error_terms(self) -> tuple[str, ...]:
        """``("turbulent_atmosphere",)``."""
        return _TERMS

    @property
    def is_exact_logdet(self) -> bool:
        """False: ``logdet`` is a stochastic Lanczos quadrature estimate."""
        return False

    # ---- internals ------------------------------------------------------------------------------------
    def _distances(self, rows: Array, cols: Array) -> Array:
        """Euclidean distances between two point sets, with no gradient flowing to the coordinates."""
        d2 = jnp.sum((rows[:, None, :] - cols[None, :, :]) ** 2, axis=-1)
        pos = d2 > 0.0
        return jax.lax.stop_gradient(jnp.where(pos, jnp.sqrt(jnp.where(pos, d2, 1.0)), 0.0))

    def _kernel_block(self, sill: Array, range_: Array, rows: Array, cols: Array) -> Array:
        return covariance_function(self._distances(rows, cols), sill, range_, family=self.family, nu=self.nu)

    def _operator_actions(
        self, sill: Array, range_: Array
    ) -> tuple[Callable[[Array], Array], Callable[[Array], Array] | None]:
        """Return ``(matvec, None)``: the points operator has no preconditioner."""
        pts = jax.lax.stop_gradient(self.points)
        n_pix = self.n_pixel
        b = min(self.block_rows, n_pix)
        n_blocks = -(-n_pix // b)
        padded = jnp.zeros((n_blocks * b, 2), dtype=pts.dtype).at[:n_pix].set(pts)
        starts = jnp.arange(n_blocks) * b

        @jax.checkpoint
        def block(start: Array, xs: Array) -> Array:
            rows = jax.lax.dynamic_slice(padded, (start, 0), (b, 2))
            return self._kernel_block(sill, range_, rows, pts) @ xs

        def matvec(x: Array) -> Array:
            xs = x.reshape(self.n_epoch, n_pix).T
            out = jax.lax.map(lambda s: block(s, xs), starts)  # pyright: ignore[reportUnknownLambdaType]  # (blocks, b, epoch)
            return out.reshape(n_blocks * b, self.n_epoch)[:n_pix].T.reshape(x.shape)

        return matvec, None  # pyright: ignore[reportReturnType]

    # ---- interface ------------------------------------------------------------------------------------
    def matvec(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        """Apply ``I_epoch (x) C_s`` exactly, kernel blocks evaluated on the fly."""
        return self._operator_actions(self.sill, self.range_)[0](x)

    def solve(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        """Apply ``C^-1`` by unpreconditioned CG; ``RuntimeError`` naming ``max_steps`` if not converged."""
        return _solve_op(self, x)

    def solve_with_info(self, x: Float[Array, " n"]) -> tuple[Float[Array, " n"], SolveInfo]:
        """Return ``(solution, SolveInfo)``; outside jit, non-convergence is reported in ``info`` and never raises."""
        mv = self._operator_actions(self.sill, self.range_)[0]
        return cg_solve_with_info(mv, x, config=self.solve_config)

    def logdet(self) -> Float[Array, ""]:
        """Stochastic Lanczos quadrature estimate of ``log det C`` (deterministic for the fixed probe key)."""
        return _logdet_op(self)

    def logdet_estimates(self) -> Float[Array, " probe"]:
        """Per-probe SLQ estimates (their mean is ``logdet()``), for ``assert_statistical``."""
        return _logdet_estimates(self)

    def logdet_slq(self) -> SlqResult:
        """SLQ result with the probe standard error and the truncation estimate ``T`` (``m`` against ``2m`` steps)."""
        mv = self._operator_actions(self.sill, self.range_)[0]
        return slq(mv, self.size, self.probes, dtype=_dtype_of(self.sill))

    def _spatial_dense(self) -> Float[Array, "pixel pixel"]:
        pts = jax.lax.stop_gradient(self.points)
        return self._kernel_block(self.sill, self.range_, pts, pts)

    def sample(self, key: PRNGKeyArray) -> Float[Array, " n"]:
        """Draw ``N(0, C)`` by dense Cholesky of the spatial block, one independent field per epoch.

        Raises
        ------
        ValueError
            When ``n_pixel > DENSE_LIMIT`` (use ``TurbulenceOnGrid`` for large regular grids) or, outside jit, when the
            Cholesky factor is not finite (the spatial block is numerically singular).
        """
        if self.n_pixel > DENSE_LIMIT:
            raise ValueError(
                f"TurbulenceOnPoints.sample needs n_pixel={self.n_pixel} <= DENSE_LIMIT={DENSE_LIMIT}; "
                "sample a regular grid with TurbulenceOnGrid (circulant embedding)"
            )
        chol = jnp.linalg.cholesky(self._spatial_dense())
        if not _is_tracer(chol) and not bool(jnp.all(jnp.isfinite(chol))):
            raise ValueError("spatial covariance is not numerically positive definite; Cholesky failed")
        z = jax.random.normal(key, (self.n_pixel, self.n_epoch), dtype=_dtype_of(self.sill))
        return cast("Array", (chol @ z).T.reshape(self.size))

    def dense(self) -> Float[Array, "n n"]:
        """Dense ``I_epoch (x) C_s`` (``ValueError`` naming ``DENSE_LIMIT`` when ``n > DENSE_LIMIT``)."""
        if self.size > DENSE_LIMIT:
            raise ValueError(f"dense() needs n={self.size} <= DENSE_LIMIT={DENSE_LIMIT}; use matvec, solve or sample")
        c = self._spatial_dense()
        return jnp.kron(jnp.eye(self.n_epoch, dtype=c.dtype), c)
