"""Hyperparameter estimation of the turbulent-atmosphere covariance from non-deforming pixels (phase-04 design 3.10).

Discretization: none for the REML estimator (dense Cholesky of the stable-pixel covariance, ``m <= DENSE_LIMIT`` stable
pixels per epoch); the structure-function estimator bins squared differences of grid neighbours along the two axes.
AD modes: none declared (plain functions; the optimizer is not differentiated through, the objective is differentiated
once for the gradient and once for the Hessian that gives the standard errors). Claimed invariants: none (a
``HyperparameterEstimate`` is plain final data, not a registered model). Known limitations: dense path only
(``ValueError`` naming ``estimate_turbulence_structure_function`` above the limit); half-integer Matern smoothness; a
nugget that is truly zero has no interior optimum (its log runs to minus infinity and ``converged`` is False); the
reported standard errors are inverse-Hessian diagnostics, and those of the structure-function fit treat the pair
counts as independent, so they understate the uncertainty (neither is a gate).

Notes
-----
Model (design 3.4, 3.10): epochs are independent replicates sharing one ``(sill, range_)``; the stable-pixel vector
of one epoch is ``N(0, C_s)`` with ``C_s = sill r(h / range_) [+ nugget I]``, plus the marginalized nuisances
``A S A^T`` of ``noise.lowrank`` (a ramp, a stratified delay) whose priors are fixed by the caller. The restricted
likelihood is the marginal likelihood of the data after integrating the nuisance coefficients out; with no nuisance
the mean is the known zero of the model and the objective is the Gaussian log likelihood. The negative log
likelihood, constants dropped, is

``0.5 (E logdet C_s + sum_e y_e^T C_s^-1 y_e)``  (no nuisance),  ``0.5 (logdet C + y^T C^-1 y)``  (stacked, nuisance),

minimized over ``(log sill, log range_[, log nugget])`` by Optimistix BFGS; the optimizer is never differentiated
through. Unstable pixels are removed by index selection (the ``ApplyMask`` pushforward ``S C S^T`` of the dense
covariance, tested against ``dense_array_pushforward`` in the unit tests) and never read. The structure-function
estimator minimizes ``sum_k n_k (d_k - D(h_k))^2 / (4 D(h_k)^2)`` over the same log parameters, with ``d_k`` the
empirical structure function of ``turbulence.empirical_structure_function`` and ``Var d_k = 2 D^2 / n_k`` for
Gaussian increments.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax, optimistix and equinox signatures (docs/decisions/tooling.md)
from __future__ import annotations

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
from jaxtyping import Array, Bool, Float

from satobs.core.interfaces import DisplacementStack, Provenance
from satobs.geometry.grid import RegularGrid
from satobs.noise.dense import DenseCovariance
from satobs.noise.lowrank import AbstractNuisanceBasis, LowRankPlusBase
from satobs.noise.turbulence import (
    FAMILIES,
    MATERN_NU,
    covariance_function,
    empirical_structure_function,
    structure_function,
)
from satobs.obs.provenance import propagate
from satobs.obs.stack import MAX_DENSE as DENSE_LIMIT  # the dense limit of the design (noise.operator.DENSE_LIMIT)

__all__ = [
    "HyperparameterEstimate",
    "empirical_structure_function",
    "estimate_turbulence_reml",
    "estimate_turbulence_structure_function",
]

_TERM_TURBULENCE = "turbulent_atmosphere"
_TERM_NUGGET = "independent_pixel_noise"
_NUGGET_INIT_RATIO = 0.1  # optimizer start of the nugget, a fraction of the starting sill (not a model)
_BFGS_RTOL = 1e-10  # optimizer stopping rule in log parameters (numerical setting, float64)
_BFGS_ATOL = 1e-10
_MAX_STEPS = 256
_DENSE_MSG = "use estimate_turbulence_structure_function for tiles above the dense limit"


class HyperparameterEstimate(eqx.Module):
    """Estimated hyperparameters of the turbulence covariance with inverse-Hessian standard errors.

    Parameters
    ----------
    sill, range_
        Estimated total variance at zero lag (m^2) and kernel length (metres).
    nugget
        Estimated white-noise variance (m^2) when fitted, else None.
    sill_se, range_se
        Delta-method standard errors from the inverse Hessian in log parameters (diagnostics, not a gate).
    n_pixels_used, family, nu, method, converged
        Stable pixels per epoch, kernel family and smoothness, ``"reml"`` or ``"structure_function"``, optimizer success
        (static plain Python values).
    included_error_terms
        Error terms of the fitted model, in ``ERROR_TERMS`` vocabulary.
    provenance
        ``propagate(stack.provenance)``; never newly constructed.
    """

    sill: Float[Array, ""]
    range_: Float[Array, ""]
    nugget: Float[Array, ""] | None
    sill_se: Float[Array, ""]
    range_se: Float[Array, ""]
    n_pixels_used: int = eqx.field(static=True)
    family: str = eqx.field(static=True)
    nu: float = eqx.field(static=True)
    method: str = eqx.field(static=True)
    converged: bool = eqx.field(static=True)
    included_error_terms: tuple[str, ...] = eqx.field(static=True)
    provenance: Provenance = eqx.field(static=True)


# --------------------------------------------------------------------------- shared preparation


def _check_family(family: str, nu: float) -> None:
    if family not in FAMILIES:
        raise ValueError(f"family={family!r}; expected one of {FAMILIES}")
    if nu not in MATERN_NU:
        raise ValueError(f"nu={nu!r}; only half-integer smoothness {MATERN_NU} is implemented")


def _check_init(init: tuple[float, float]) -> None:
    if len(init) != 2 or not all(math.isfinite(v) and v > 0.0 for v in init):
        raise ValueError(f"init must be two finite positive numbers (sill, range_), got {init}")


def _stable_indices(stack: DisplacementStack, grid: RegularGrid, stable: Bool[Array, " pixel"]) -> np.ndarray:
    """Return the stable pixel indices, validating shapes and that every stable entry is valid in every epoch."""
    n_pixel = grid.ny * grid.nx
    if tuple(jnp.shape(stack.values))[1:] != (n_pixel,):
        raise ValueError(f"stack.values has shape {tuple(jnp.shape(stack.values))}; the grid has {n_pixel} pixels")
    mask = np.asarray(stable)
    if mask.shape != (n_pixel,) or mask.dtype != np.bool_:
        raise ValueError(f"stable must be a boolean mask of shape ({n_pixel},), got {mask.shape} {mask.dtype}")
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        raise ValueError("no stable pixel: the mask excludes every pixel")
    if not bool(np.all(np.asarray(stack.spec.mask)[:, idx])):
        raise ValueError("a stable pixel is invalid (masked in spec.mask) in some epoch; missing data is not supported")
    return idx


def _distances(grid: RegularGrid, idx: np.ndarray) -> Float[Array, "m m"]:
    """Pairwise distances (metres) of the selected row-major pixels, spacings ``|dx|``, ``|dy|``."""
    iy, ix = np.divmod(idx, grid.nx)
    x = ix * abs(grid.dx)
    y = iy * abs(grid.dy)
    return jnp.asarray(np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :]), dtype=float)


def _se_from_cov(cov: Array, sill: Array, range_: Array) -> tuple[Array, Array]:
    """Delta-method standard errors in natural units from a covariance of the log parameters."""
    return sill * jnp.sqrt(cov[0, 0]), range_ * jnp.sqrt(cov[1, 1])


def _record(
    stack: DisplacementStack,
    theta: Array,
    cov: Array,
    *,
    fit_nugget: bool,
    m: int,
    family: str,
    nu: float,
    method: str,
    converged: bool,
    terms: tuple[str, ...],
) -> HyperparameterEstimate:
    sill, rng = jnp.exp(theta[0]), jnp.exp(theta[1])
    sill_se, range_se = _se_from_cov(cov, sill, rng)
    return HyperparameterEstimate(
        sill=sill,
        range_=rng,
        nugget=jnp.exp(theta[2]) if fit_nugget else None,
        sill_se=sill_se,
        range_se=range_se,
        n_pixels_used=m,
        family=family,
        nu=nu,
        method=method,
        converged=converged,
        included_error_terms=terms,
        provenance=propagate(stack.provenance),
    )


def _minimise(objective: Any, theta0: Array, args: Any) -> tuple[Array, Array]:
    """BFGS on ``objective(theta, args)``; returns the optimum and whether the solver reports success."""
    sol = optx.minimise(
        objective,
        optx.BFGS(rtol=_BFGS_RTOL, atol=_BFGS_ATOL),
        theta0,
        args=args,
        max_steps=_MAX_STEPS,
        throw=False,
    )
    return sol.value, sol.result == optx.RESULTS.successful


# --------------------------------------------------------------------------- REML


def _nuisance_columns(
    nuisance: tuple[AbstractNuisanceBasis, ...], n_epoch: int, n_pixel: int, idx: np.ndarray
) -> tuple[Float[Array, "n q"] | None, Float[Array, " q"] | None, tuple[str, ...]]:
    """Return the stable-row design, the column priors and the error terms of the nuisances, or Nones."""
    if not nuisance:
        return None, None, ()
    designs: list[Array] = []
    priors: list[Array] = []
    terms: list[str] = []
    for basis in nuisance:
        if basis.n_epoch != n_epoch:
            raise ValueError(f"nuisance has n_epoch={basis.n_epoch} but the stack has {n_epoch} epochs")
        design = basis.design()
        if jnp.shape(design)[0] != n_epoch * n_pixel:
            raise ValueError(
                f"nuisance design has {jnp.shape(design)[0]} rows; expected n_epoch * n_pixel = {n_epoch * n_pixel}"
            )
        q = jnp.shape(design)[1]
        designs.append(design.reshape(n_epoch, n_pixel, q)[:, idx, :].reshape(n_epoch * idx.size, q))
        priors.append(basis.column_prior_variance())
        terms.extend(t for t in basis.terms if t not in terms)
    return jnp.concatenate(designs, axis=1), jnp.concatenate(priors), tuple(terms)


def _reml_nll(
    theta: Array,
    args: tuple[Array, Array, Array | None, Array | None],
    *,
    family: str,
    nu: float,
    fit_nugget: bool,
    terms: tuple[str, ...],
) -> Array:
    """Negative log marginal likelihood (constants dropped) in log parameters ``(sill, range_[, nugget])``."""
    y, dist, design, prior = args
    n_epoch, m = y.shape
    c = covariance_function(dist, jnp.exp(theta[0]), jnp.exp(theta[1]), family=family, nu=nu)
    if fit_nugget:
        c = c + jnp.exp(theta[2]) * jnp.eye(m, dtype=c.dtype)
    if design is None or prior is None:
        chol = jnp.linalg.cholesky(c)
        z = jax.scipy.linalg.solve_triangular(chol, y.T, lower=True)
        return 0.5 * (2.0 * n_epoch * jnp.sum(jnp.log(jnp.diag(chol))) + jnp.sum(z * z))
    base_terms = (_TERM_TURBULENCE, _TERM_NUGGET) if fit_nugget else (_TERM_TURBULENCE,)
    base = DenseCovariance.from_matrix(jnp.kron(jnp.eye(n_epoch, dtype=c.dtype), c), terms=base_terms)
    op = LowRankPlusBase(base=base, design=design, prior_variance=prior, terms=terms)
    v = y.reshape(-1)
    return 0.5 * (op.logdet() + v @ op.solve(v))


@eqx.filter_jit
def _fit_reml(
    theta0: Array,
    y: Array,
    dist: Array,
    design: Array | None,
    prior: Array | None,
    *,
    family: str,
    nu: float,
    fit_nugget: bool,
    terms: tuple[str, ...],
) -> tuple[Array, Array, Array]:
    """Optimize the REML objective; return ``(theta, success flag, covariance of theta)``."""
    args = (y, dist, design, prior)

    def objective(theta: Array, a: Any) -> Array:
        return _reml_nll(theta, a, family=family, nu=nu, fit_nugget=fit_nugget, terms=terms)

    theta, ok = _minimise(objective, theta0, args)

    def at_args(t: Array) -> Array:
        return objective(t, args)

    return theta, jnp.asarray(ok), jnp.linalg.inv(jax.hessian(at_args)(theta))


def estimate_turbulence_reml(
    stack: DisplacementStack,
    grid: RegularGrid,
    stable: Bool[Array, " pixel"],
    *,
    family: str,
    nu: float,
    nuisance: tuple[AbstractNuisanceBasis, ...],
    fit_nugget: bool,
    init: tuple[float, float],
) -> HyperparameterEstimate:
    """Estimate ``(sill, range_)`` by restricted maximum likelihood over the stable pixels.

    Parameters
    ----------
    stack
        Displacement stack, ``(epoch, pixel)`` row-major on ``grid``; entries at unstable pixels are never read.
    grid
        The regular grid of the pixels (spacings give the lag distances).
    stable
        Required boolean mask of the non-deforming pixels; the estimator never decides deformation itself.
    family, nu
        ``"exponential"`` with ``nu = 1/2`` or ``"matern"`` with ``nu`` in ``MATERN_NU``.
    nuisance
        Nuisance bases marginalized with their stated priors (each ``n_epoch`` equal to the stack's), possibly empty.
    fit_nugget
        Required; True adds a fitted white-noise variance, named ``independent_pixel_noise`` in the included terms.
    init
        Starting ``(sill, range_)``, positive, in the units of the data (optimizer start only).

    Returns
    -------
    HyperparameterEstimate
        With ``method="reml"``.

    Raises
    ------
    ValueError
        On a bad mask, family, init or nuisance, no stable pixel, a stable pixel that is invalid in some epoch, or more
        stable pixels per epoch than ``DENSE_LIMIT`` (the message names ``estimate_turbulence_structure_function``).
    """
    _check_family(family, nu)
    _check_init(init)
    idx = _stable_indices(stack, grid, stable)
    n_epoch = int(jnp.shape(stack.values)[0])
    m = int(idx.size)
    design, prior, nuisance_terms = _nuisance_columns(nuisance, n_epoch, grid.ny * grid.nx, idx)
    if m > DENSE_LIMIT or (design is not None and n_epoch * m > DENSE_LIMIT):
        raise ValueError(
            f"{m} stable pixels per epoch exceeds the dense path (DENSE_LIMIT={DENSE_LIMIT}); {_DENSE_MSG}"
        )
    y = jnp.asarray(stack.values)[:, idx]
    start = [math.log(init[0]), math.log(init[1])]
    if fit_nugget:
        start.append(math.log(init[0] * _NUGGET_INIT_RATIO))
    terms = (_TERM_TURBULENCE, *nuisance_terms, *((_TERM_NUGGET,) if fit_nugget else ()))
    theta, ok, cov = _fit_reml(
        jnp.asarray(start, dtype=y.dtype),
        y,
        _distances(grid, idx),
        design,
        prior,
        family=family,
        nu=nu,
        fit_nugget=fit_nugget,
        terms=nuisance_terms,
    )
    return _record(
        stack,
        theta,
        cov,
        fit_nugget=fit_nugget,
        m=m,
        family=family,
        nu=nu,
        method="reml",
        converged=bool(ok),
        terms=terms,
    )


# --------------------------------------------------------------------------- structure function


def _sf_objective(theta: Array, args: tuple[Array, Array, Array], *, family: str, nu: float) -> Array:
    """Half chi-square of the binned empirical structure function against the model, weights ``n_k / (2 D_k^2)``."""
    d, counts, h = args
    model = structure_function(h, jnp.exp(theta[0]), jnp.exp(theta[1]), family=family, nu=nu)
    return jnp.sum(counts * (d - model) ** 2 / (4.0 * model**2))


@eqx.filter_jit
def _fit_structure_function(
    d: Array, counts: Array, h: Array, family: str, nu: float, init: tuple[float, float]
) -> tuple[Array, Array]:
    """Weighted least squares of ``d`` (at distances ``h``, pair counts ``counts``); returns ``(theta, ok)``."""
    theta0 = jnp.log(jnp.asarray(init, dtype=d.dtype))

    def objective(theta: Array, a: Any) -> Array:
        return _sf_objective(theta, a, family=family, nu=nu)

    theta, ok = _minimise(objective, theta0, (d, counts.astype(d.dtype), h))
    return theta, jnp.asarray(ok)


@eqx.filter_jit
def _sf_covariance(theta: Array, d: Array, counts: Array, h: Array, family: str, nu: float) -> Array:

    def at_data(t: Array) -> Array:
        return _sf_objective(t, (d, counts.astype(d.dtype), h), family=family, nu=nu)

    return jnp.linalg.inv(jax.hessian(at_data)(theta))


def estimate_turbulence_structure_function(
    stack: DisplacementStack,
    grid: RegularGrid,
    stable: Bool[Array, " pixel"],
    *,
    family: str,
    nu: float,
    lags: tuple[int, ...],
) -> HyperparameterEstimate:
    """Estimate ``(sill, range_)`` by weighted least squares of the binned empirical structure function.

    For tiles too large for ``estimate_turbulence_reml`` (no dense limit). Pairs along the x and the y axis at the
    integer ``lags`` (grid steps, each at least 1) are used, both members stable; distances are ``k |dx|`` and
    ``k |dy|``. Lags with no admissible pair are dropped. The start is the sample variance of the stable values and
    the largest lag distance.

    Parameters
    ----------
    stack, grid, stable, family, nu
        As in ``estimate_turbulence_reml``.
    lags
        Positive integer lags (static).

    Returns
    -------
    HyperparameterEstimate
        With ``method="structure_function"`` and no nugget.

    Raises
    ------
    ValueError
        On a bad mask, family or lags, no stable pixel, or fewer than two usable lag bins.
    """
    _check_family(family, nu)
    if len(lags) == 0 or any(k < 1 for k in lags):
        raise ValueError(f"lags must be a non-empty tuple of integers at least 1, got {lags}")
    idx = _stable_indices(stack, grid, stable)
    x = jnp.asarray(stack.values)
    mask = jnp.asarray(stable)
    parts_d: list[Array] = []
    parts_c: list[Array] = []
    parts_h: list[Array] = []
    for direction, spacing in (((0, 1), abs(grid.dx)), ((1, 0), abs(grid.dy))):
        d, c = empirical_structure_function(x, grid, mask, lags, direction=direction)
        parts_d.append(d)
        parts_c.append(c)
        parts_h.append(jnp.asarray([k * spacing for k in lags], dtype=d.dtype))
    d_all, c_all, h_all = (jnp.concatenate(p) for p in (parts_d, parts_c, parts_h))
    keep = np.asarray(c_all) > 0
    if int(np.count_nonzero(keep)) < 2:
        raise ValueError("fewer than two lag bins have an admissible pair; widen lags or the stable mask")
    d_k, c_k, h_k = d_all[keep], c_all[keep], h_all[keep]
    var0 = float(jnp.var(x[:, idx]))
    init = (var0 if var0 > 0.0 else 1.0, float(jnp.max(h_k)))
    theta, ok = _fit_structure_function(d_k, c_k, h_k, family, nu, init)
    cov = _sf_covariance(theta, d_k, c_k, h_k, family, nu)
    return _record(
        stack,
        theta,
        cov,
        fit_nugget=False,
        m=int(idx.size),
        family=family,
        nu=nu,
        method="structure_function",
        converged=bool(ok),
        terms=(_TERM_TURBULENCE,),
    )
