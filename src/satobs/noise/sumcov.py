"""Sum of independent covariance terms with a CG solve and SLQ logdet (phase-04 design 3.1, 3.2, 3.2a; wave 2a).

Discretization: none; ``C = sum_k C_k`` with every term an ``AbstractNoiseOperator`` of the same size ``n`` and the sum
never formed except by ``dense()`` (n at most ``DENSE_LIMIT``). Design order: ``matvec`` (sum of the terms' matvecs),
``dense`` and ``sample`` (sum of the terms' samples at ``jax.random.split(key, n_terms)``, independent terms) are exact
to round-off; ``solve`` is ALWAYS conjugate gradients to ``solve_config.rtol`` (never an exact path, at every n);
``logdet`` is the Cholesky one for ``n <= DENSE_LIMIT`` (exact, ``is_exact_logdet`` True) and stochastic Lanczos
quadrature above it (``is_exact_logdet`` False). AD modes: jvp, vjp, hvp for ``matvec``, ``sample``, ``dense`` and the
dense-path ``logdet``; ``solve`` and the SLQ ``logdet`` are first order only (implicit adjoint and probe trace; the
second derivative raises ``ValueError``). Claimed invariants: covariance_spd, operator_consistency,
covariance_transform. Known limitations: ``dense()`` needs ``n <= DENSE_LIMIT``; ``sample`` is as limited as the
terms' samplers; low-rank terms are never members (they wrap a sum by Woodbury); convergence of ``solve`` is
guaranteed only in the regimes of design 3.2a (a named nugget of at least 1e-2 of the turbulence sill).

Notes
-----
Preconditioner (design 3.2a, DERIVED): T. Chan's optimal circulant is a linear function of the matrix it approximates
(the Frobenius-closest circulant, ``diag(F* A F)`` in the Fourier basis ``F``), so the circulant of a sum is the sum of
the circulants of the terms: ``circulant_eigenvalues()`` adds the per-epoch ``(epoch, ny, nx)`` eigenvalue arrays of the
terms and the preconditioner solve is one forward and one inverse FFT per epoch (``solvers.circulant_preconditioner``,
which raises ``ValueError`` naming the smallest eigenvalue when the sum is not strictly positive). Which terms have a
circulant is the term's own statement: ``TurbulenceOnGrid`` (Chan eigenvalues), ``IndependentPixelNoise`` constructed
with a ``layout`` and ``DecorrelationNoise`` with one (the diagonal's per-epoch mean) and nested sums of such terms.
A term that returns None (``DenseCovariance``, ``TurbulenceOnPoints``, the epoch-coupling ``KroneckerCovariance`` and
``TemporalCovariance``, a layout-less ``IndependentPixelNoise`` and ``IndependentEpochs``, which has no ``(ny, nx)``
layout so the design's constant array cannot be shaped) makes ``preconditioner="circulant_sum"`` a ``ValueError`` at
construction naming the term; ``preconditioner="none"`` runs unpreconditioned CG (the design's points case). There is no
silent partial circulant: dropping a term would make the preconditioner an approximation of a different matrix.

``solve`` carries a custom first-order rule ``dx = C^-1 (db - dC x)`` (``dC x`` is the forward derivative of the matvec
in the float leaves of the terms) with the tangent solve done by ``solvers.cg_solve_unchecked`` (stopping scale
``||b||`` of the known primal right-hand side; the checked ``cg_solve`` raises
through ``eqx.error_if``, which is not transposable). The SLQ logdet rule is ``d logdet = mean_i z_i' C^-1 (dC z_i)``
over the Rademacher probes of the estimate (DERIVED, as for the turbulence operators). Both pass their parameters
through ``_first_order_barrier`` so a second derivative raises a clear ``ValueError``.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy, equinox and lineax signatures (docs/decisions/tooling.md)
from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from satobs.core.interfaces import ModelMetadata
from satobs.geometry import conventions
from satobs.noise.operator import DENSE_LIMIT, AbstractNoiseOperator, SolveConfig, SolveInfo
from satobs.noise.solvers import (
    LogdetProbes,
    SlqResult,
    cg_solve,
    cg_solve_unchecked,
    cg_solve_with_info,
    circulant_preconditioner,
    slq,
    slq_estimates,
    slq_logdet,
)

__all__ = ["PRECONDITIONERS", "SINGULAR", "SumCovariance"]

SINGULAR = "singular input matrix: Cholesky fails"
PRECONDITIONERS: tuple[str, ...] = ("circulant_sum", "none")
"""Allowed ``SumCovariance.preconditioner`` values."""
_NA = "n/a: scalar line-of-sight field; no projection inside noise models"


def _conventions() -> dict[str, str]:
    out = conventions.standard_conventions(
        reference_point="n/a: operator describes the unreferenced field; apply obs.reference_point through transform",
        reference_date="n/a: operator describes the unreferenced field; apply obs.reference_epoch through transform",
    )
    out["los_vector"] = _NA
    out["los_sign"] = "n/a: covariance is invariant under sign conversion (M = +-I gives M C M^T = C)"
    for key in ("look_side", "incidence", "heading"):
        out[key] = _NA
    out["angle_units"] = "n/a: no phase inputs; covariance in squared metres"
    out["vec_order"] = "row-major (epoch, pixel) as every term, n = epoch * pixel"
    out["units"] = "m^2 of line-of-sight displacement"
    return out


# --------------------------------------------------------------------------- derivative rules


@jax.custom_jvp
def _first_order_barrier(*values: Array) -> tuple[Array, ...]:
    """Identity whose own derivative raises ``ValueError`` (second order of CG and SLQ is undeclared)."""
    return values


@_first_order_barrier.defjvp
def _first_order_barrier_jvp(primals: tuple[Array, ...], tangents: tuple[Array, ...]) -> tuple[Any, Any]:
    raise ValueError(
        "second-order derivative (hvp) of solve and logdet of a SumCovariance is an undeclared AD mode: the CG solve "
        "uses the implicit adjoint and the SLQ logdet the probe trace, first order only"
    )


def _params(op: Any) -> tuple[Any, Any, Any]:
    """Return ``(params, static, treedef)``: the float-array leaves of ``op``, the rest and the leaf structure."""
    params, static = eqx.partition(op, eqx.is_inexact_array)
    _, treedef = jax.tree_util.tree_flatten(params)
    return params, static, treedef


def _barrier(op: Any, *extra: Array) -> tuple[Any, tuple[Array, ...]]:
    """Pass the float leaves of ``op`` and ``extra`` through the first-order barrier; return ``(op, extra)``."""
    params, static, treedef = _params(op)
    leaves = jax.tree_util.tree_leaves(params)
    out = _first_order_barrier(*leaves, *extra)
    op = eqx.combine(jax.tree_util.tree_unflatten(treedef, out[: len(leaves)]), static)
    return op, tuple(out[len(leaves) :])


def _matvec_tangent(op: Any, top: Any, x: Array) -> Array:
    """Forward derivative of ``p -> C(p) x`` along the tangent ``top`` of the float leaves of ``op``."""
    params, static, _ = _params(op)
    tparams = eqx.filter(top, eqx.is_inexact_array)

    def apply(p: Any) -> Array:
        return eqx.combine(p, static).matvec(x)

    return jax.jvp(apply, (params,), (tparams,))[1]


@jax.custom_jvp
def _solve_op(op: Any, b: Float[Array, " n"]) -> Float[Array, " n"]:
    """``C^-1 b`` by (preconditioned) CG; first-order derivative by the implicit adjoint (custom rule below)."""
    return cg_solve(op.matvec, b, config=op.solve_config, preconditioner=op._preconditioner())


@_solve_op.defjvp
def _solve_op_jvp(primals: tuple[Any, Array], tangents: tuple[Any, Array]) -> tuple[Array, Array]:
    """``dx = C^-1 (db - dC x)`` with ``dC x`` the forward derivative of the matvec in the terms' float leaves."""
    op, b = primals
    top, tb = tangents
    op, (b,) = _barrier(op, b)
    x = _solve_op(op, b)
    dcx = _matvec_tangent(op, top, x)
    # the tangent solve must be transposable: `cg_solve` raises through eqx.error_if (not transposable), so the
    # unchecked lineax solve is used here; the primal solve `x` above is the checked one
    dx = cg_solve_unchecked(
        op.matvec, tb - dcx, config=op.solve_config, preconditioner=op._preconditioner(), scale_ref=b
    )[0]
    return x, dx


def _probe_vectors(probes: LogdetProbes, n: int, dtype: Any) -> Array:
    """Rademacher probes ``(n_probe, n)`` drawn exactly as ``solvers.slq_estimates`` draws them (same key split)."""
    keys = jax.random.split(probes.key, probes.n_probe)

    def one(k: Array) -> Array:
        return jnp.where(jax.random.bernoulli(k, shape=(n,)), 1.0, -1.0).astype(dtype)

    return jax.vmap(one)(keys)


def _dtype(op: Any) -> Any:
    leaves = jax.tree_util.tree_leaves(eqx.filter(op, eqx.is_inexact_array))
    return jnp.result_type(*leaves) if leaves else jnp.result_type(float)


@jax.custom_jvp
def _logdet_slq(op: Any) -> Array:
    """SLQ ``logdet C``; first-order derivative ``tr(C^-1 dC)`` by the same probes (custom rule below)."""
    return slq_logdet(op.matvec, op.size, op.probes, dtype=_dtype(op))


@_logdet_slq.defjvp
def _logdet_slq_jvp(primals: tuple[Any], tangents: tuple[Any]) -> tuple[Array, Array]:
    """``d logdet = mean_i z_i' C^-1 (dC z_i)`` over the Rademacher probes of the SLQ estimate (DERIVED)."""
    (op,) = primals
    (top,) = tangents
    op, _ = _barrier(op)
    z = _probe_vectors(op.probes, op.size, _dtype(op))
    pre = op._preconditioner()

    def one(zi: Array) -> Array:
        w = cg_solve(op.matvec, zi, config=op.solve_config, preconditioner=pre)
        return jnp.vdot(w, _matvec_tangent(op, top, zi))

    return _logdet_slq(op), jnp.mean(jax.lax.map(one, z))


# --------------------------------------------------------------------------- operator


class SumCovariance(AbstractNoiseOperator):
    """``C = sum_k C_k`` of independent terms of one size (registry key ``noise.sum``).

    Parameters
    ----------
    terms
        Noise operators of equal ``size``; at least one.
    preconditioner
        ``"circulant_sum"`` (sum of the terms' Chan circulants; every term must provide one) or ``"none"``
        (unpreconditioned CG; the only valid setting when a term has no circulant, see the module notes).
    solve_config
        CG stopping rule (``max_steps = 500`` for iterative grid operators, ``rtol`` from ``SolveConfig.for_dtype``
        with the caller's ``cond_bound`` of the SUM).
    probes
        Key and sizes of the SLQ ``logdet`` (used above ``DENSE_LIMIT``); ``lanczos_steps`` at most ``n``.

    Raises
    ------
    ValueError
        For no terms, terms of different sizes, an unknown ``preconditioner``, ``"circulant_sum"`` with a term that
        has no circulant (or circulants of different shapes), or ``probes.lanczos_steps > n``.
    TypeError
        If a term is not an ``AbstractNoiseOperator``.
    """

    terms: tuple[AbstractNoiseOperator, ...]
    preconditioner: str = eqx.field(static=True)
    solve_config: SolveConfig
    probes: LogdetProbes
    metadata: ClassVar[ModelMetadata] = ModelMetadata(  # pyright: ignore[reportIncompatibleVariableOverride]
        key="noise.sum",
        name="Sum of independent covariance terms",
        references=(),
        ad_modes=("jvp", "vjp", "hvp"),
        non_smooth=(SINGULAR,),
        invariants=("covariance_spd", "operator_consistency", "covariance_transform"),
        validity={},
        conventions=_conventions(),
    )

    def __check_init__(self) -> None:
        """Validate the terms, their sizes, the preconditioner name and the circulants it needs."""
        if len(self.terms) < 1:
            raise ValueError("SumCovariance needs at least one term")
        for i, t in enumerate(self.terms):
            if not isinstance(t, AbstractNoiseOperator):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise TypeError(f"terms[{i}] must be an AbstractNoiseOperator, got {type(t).__name__}")
        sizes = [t.size for t in self.terms]
        if len(set(sizes)) != 1:
            raise ValueError(f"all terms must have the same size, got sizes {sizes}")
        if self.preconditioner not in PRECONDITIONERS:
            raise ValueError(f"preconditioner must be one of {PRECONDITIONERS}, got {self.preconditioner!r}")
        self.probes.check_size(self.size)
        if self.preconditioner == "circulant_sum":
            shapes = []
            for i, t in enumerate(self.terms):
                eig = t.circulant_eigenvalues()
                if eig is None:
                    raise ValueError(
                        f"preconditioner 'circulant_sum' needs a circulant for every term, but terms[{i}] "
                        f"({type(t).__name__}) has none (circulant_eigenvalues() is None); use preconditioner='none' "
                        "(unpreconditioned CG)"
                    )
                shapes.append(tuple(jnp.shape(eig)))
            if len(set(shapes)) != 1:
                raise ValueError(f"term circulants have different (epoch, ny, nx) shapes: {shapes}")

    # ---- interface properties -------------------------------------------------------------------------
    @property
    def size(self) -> int:
        """Operator dimension ``n`` (common to all terms)."""
        return self.terms[0].size

    @property
    def included_error_terms(self) -> tuple[str, ...]:
        """Union of the terms' error terms in first-seen order."""
        return tuple(dict.fromkeys(e for t in self.terms for e in t.included_error_terms))

    @property
    def is_exact_logdet(self) -> bool:
        """True on the dense path (``n <= DENSE_LIMIT``), False when ``logdet`` is the SLQ estimate."""
        return self.size <= DENSE_LIMIT

    def _circulant_eigenvalues(self) -> Float[Array, "epoch ny nx"] | None:
        """Sum of the terms' Chan circulant eigenvalues, or None when any term has none (module notes)."""
        eigs = [t.circulant_eigenvalues() for t in self.terms]
        if any(e is None for e in eigs):
            return None
        return functools.reduce(jnp.add, [e for e in eigs if e is not None])

    def _preconditioner(self) -> Callable[[Float[Array, " n"]], Float[Array, " n"]] | None:
        """``v -> C_circ^-1 v`` for ``preconditioner = "circulant_sum"``, else None (``ValueError`` if not positive)."""
        if self.preconditioner == "none":
            return None
        eig = self.circulant_eigenvalues()
        assert eig is not None  # guaranteed at construction
        return circulant_preconditioner(eig)

    def _check_vector(self, x: Float[Array, " n"]) -> None:
        if x.shape[0] != self.size:
            raise ValueError(f"vector length {x.shape[0]} does not match the operator size {self.size}")

    # ---- operations -----------------------------------------------------------------------------------
    def matvec(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        """Return ``sum_k C_k x``."""
        self._check_vector(x)
        return functools.reduce(jnp.add, [t.matvec(x) for t in self.terms])

    def solve(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        """Apply ``C^-1`` by CG (preconditioned or not); ``RuntimeError`` naming ``max_steps`` if it stalls."""
        self._check_vector(x)
        return _solve_op(self, x)

    def solve_with_info(self, x: Float[Array, " n"]) -> tuple[Float[Array, " n"], SolveInfo]:
        """Return ``(solution, SolveInfo)``; outside jit, non-convergence is reported in ``info`` and never raises."""
        self._check_vector(x)
        return cg_solve_with_info(self.matvec, x, config=self.solve_config, preconditioner=self._preconditioner())

    def logdet(self) -> Float[Array, ""]:
        """Exact ``2 sum log diag(chol)`` for ``n <= DENSE_LIMIT``; the SLQ estimate above it (probe key is fixed)."""
        if self.size <= DENSE_LIMIT:
            return 2.0 * jnp.sum(jnp.log(jnp.diagonal(jnp.linalg.cholesky(self.dense()))))
        return _logdet_slq(self)

    def logdet_estimates(self) -> Float[Array, " probe"]:
        """Per-probe SLQ estimates (their mean is the above-limit ``logdet()``), for ``assert_statistical``."""
        return slq_estimates(self.matvec, self.size, self.probes, dtype=_dtype(self))

    def logdet_slq(self) -> SlqResult:
        """SLQ result with the probe standard error and the truncation estimate ``T`` (``m`` against ``2m`` steps)."""
        return slq(self.matvec, self.size, self.probes, dtype=_dtype(self))

    def sample(self, key: PRNGKeyArray) -> Float[Array, " n"]:
        """Return ``sum_k sample_k(key_k)`` with ``key_k`` from ``jax.random.split(key, n_terms)``."""
        keys = jax.random.split(key, len(self.terms))
        return functools.reduce(jnp.add, [t.sample(keys[i]) for i, t in enumerate(self.terms)])

    def dense(self) -> Float[Array, "n n"]:
        """Return the sum of the terms' dense matrices.

        Raises
        ------
        ValueError
            If n > ``DENSE_LIMIT``.
        """
        if self.size > DENSE_LIMIT:
            raise ValueError(f"n={self.size} exceeds DENSE_LIMIT={DENSE_LIMIT}; dense() is not built")
        return functools.reduce(jnp.add, [t.dense() for t in self.terms])
