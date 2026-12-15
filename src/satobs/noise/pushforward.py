"""Pushforward ``M C M^T`` of a covariance operator through a linear map (phase-04 design 3.1, 3.3; wave 2b).

Discretization: none; ``C`` is the covariance of a base operator ``x ~ N(0, C)`` and the output is the covariance of
``M x`` for a ``LinearMap`` ``M`` of static shape ``(m, n)``. The identity ``Cov(M x) = M C M^T`` is DERIVED
(linearity of the expectation; Lohman and Simons 2005, doi:10.1029/2004GC000841, apply it to downsampling). Design
order: exact (round-off only). ``matvec`` and ``sample`` are matrix-free for any ``m``; ``dense``, ``solve`` and
``logdet`` form the ``m`` by ``m`` matrix and factor its support block, so they need ``m <= DENSE_LIMIT``
(``ValueError`` naming it otherwise), and ``solve_config`` and ``probes`` are inert placeholders kept so the record
matches the other operators. AD modes: those of the base through the fixed map (the map is data). Claimed invariants:
covariance_spd, operator_consistency, covariance_transform. Known limitations: the nonzero rows of ``M`` must have
full row rank (checked for concrete dense maps; asserted by the tests for the Phase 01 transforms); a chain of
pushforwards keeps the original base and one composed map.

Notes
-----
Masked support (design 3.3): ``support = any(M != 0, axis=1)``, ``D = diag(support)``. The operator
``A = D (M C M^T) D + (I - D)`` is symmetric positive definite on the full space and every method follows from it with
static shapes: ``matvec(x) = M C M^T x`` (exactly 0 off support), ``solve(x) = A^-1 (D x)``, ``logdet = logdet A`` (the
identity block adds 0), ``sample(key) = M base.sample(key)``, ``dense()`` the full matrix with zero rows and columns off
support. Chained pushforwards flatten: ``pf.transform(M2)`` is a pushforward of the original base by ``M2 M1`` acting on
the zero-padded ``M1 C M1^T``, never on the regularised ``A``, and its support is computed from the product.
``ReferenceFrame`` records the reference pixel and epoch of the output and the registry keys of the transforms applied.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy and equinox signatures (docs/decisions/tooling.md)
from __future__ import annotations

from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cho_solve
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from satobs.core.interfaces import ModelMetadata, StackSpec
from satobs.geometry import conventions
from satobs.noise.arraymap import map_from_transform, output_support, restrict_rows
from satobs.noise.linear_map import LinearMap
from satobs.noise.operator import DENSE_LIMIT, AbstractNoiseOperator, SolveConfig
from satobs.noise.solvers import LogdetProbes
from satobs.obs.reference import ReferenceEpoch, ReferencePoint
from satobs.obs.stack import AbstractStackTransform

__all__ = [
    "SINGULAR",
    "PushforwardCovariance",
    "ReferenceFrame",
    "dense_array_pushforward",
    "transform_by_stack_transform",
]

SINGULAR = "singular input matrix: Cholesky fails"
"""Declared non-smooth string (design 5.2): dense inputs only; derived classes inherit their parts."""
DENSE_ROUTE = "dense_array"
"""Entry of ``ReferenceFrame.applied`` for the dense-array route of ``transform``."""
_NA = "n/a: scalar line-of-sight field; no projection inside noise models"


def _conventions() -> dict[str, str]:
    out = conventions.standard_conventions(
        reference_point="n/a: PushforwardCovariance.frame carries the pixel index of an applied ReferencePoint",
        reference_date="n/a: PushforwardCovariance.frame carries the epoch index of an applied ReferenceEpoch",
    )
    out["los_vector"] = _NA
    out["los_sign"] = "n/a: covariance is invariant under sign conversion (M = +-I gives M C M^T = C)"
    for key in ("look_side", "incidence", "heading"):
        out[key] = _NA
    out["angle_units"] = "n/a: no phase inputs; covariance in squared metres"
    out["vec_order"] = "row-major (epoch, pixel), m = output epoch * output pixel"
    out["units"] = "m^2 of line-of-sight displacement"
    return out


class ReferenceFrame(eqx.Module):
    """Static plain data: reference pixel and epoch of an output and the registry keys of the transforms applied."""

    reference_point: int | None = eqx.field(static=True)
    reference_date: int | None = eqx.field(static=True)
    applied: tuple[str, ...] = eqx.field(static=True)


def _concrete(x: Any) -> bool:
    return not isinstance(x, jax.core.Tracer)  # pyright: ignore[reportAttributeAccessIssue]


def _support_of(linear_map: LinearMap) -> Bool[Array, " m"]:
    """Return ``any(M != 0, axis=1)``: from the dense array when present, else row by row through the adjoint."""
    if linear_map.dense is not None:
        return jnp.any(linear_map.dense != 0.0, axis=1)
    m = linear_map.shape[0]
    eye = jnp.eye(m, dtype=linear_map.dtype)

    def row(e: Array) -> Array:
        return jnp.any(linear_map.rmatvec(e) != 0.0)

    return jax.lax.map(row, eye)


class PushforwardCovariance(AbstractNoiseOperator):
    """Covariance ``M C M^T`` of ``M x`` for ``x ~ N(0, C)``, with the masked-support semantics of design 3.3.

    Build with ``dense_array_pushforward`` (through ``op.transform(M)``) or ``transform_by_stack_transform``; direct
    construction is for tests. ``base`` is never itself a ``PushforwardCovariance`` when built through those functions.
    """

    base: AbstractNoiseOperator
    map: LinearMap
    support: Bool[Array, " m"]
    solve_config: SolveConfig
    probes: LogdetProbes
    frame: ReferenceFrame
    metadata: ClassVar[ModelMetadata] = ModelMetadata(  # pyright: ignore[reportIncompatibleVariableOverride]
        key="noise.pushforward",
        name="Pushforward of a covariance through a linear map",
        references=("doi:10.1029/2004GC000841",),
        ad_modes=("jvp", "vjp", "hvp"),
        non_smooth=(SINGULAR,),
        invariants=("covariance_spd", "operator_consistency", "covariance_transform"),
        validity={},
        conventions=_conventions(),
    )

    def __check_init__(self) -> None:
        """Validate that the map, the base and the support agree in shape (all static)."""
        m, n = self.map.shape
        if self.base.size != n:
            raise ValueError(f"PushforwardCovariance: base size {self.base.size} but map shape {self.map.shape}")
        if jnp.shape(self.support) != (m,):
            raise ValueError(f"PushforwardCovariance: support shape {jnp.shape(self.support)}; expected ({m},)")

    # ---- report ---------------------------------------------------------------------------------------------
    @property
    def size(self) -> int:
        """Output dimension m."""
        return int(self.map.shape[0])

    @property
    def included_error_terms(self) -> tuple[str, ...]:
        """The error terms of the base."""
        return self.base.included_error_terms

    @property
    def is_exact_logdet(self) -> bool:
        """The log-determinant comes from the support-block Cholesky factor: exact."""
        return True

    # ---- internals ------------------------------------------------------------------------------------------
    def _require_dense(self, what: str) -> None:
        if self.size > DENSE_LIMIT:
            raise ValueError(f"{what} needs the m by m matrix: m={self.size} exceeds DENSE_LIMIT={DENSE_LIMIT}")

    def _gram(self) -> Float[Array, "m m"]:
        """Return ``M C M^T`` symmetrised (zero rows and columns off support); the dense formula when possible."""
        lm = self.map
        if lm.dense is not None and self.base.size <= DENSE_LIMIT:
            s = lm.dense @ self.base.dense() @ lm.dense.T
        else:
            eye = jnp.eye(self.size, dtype=lm.dtype)

            def column(e: Array) -> Array:
                return lm.matvec(self.base.matvec(lm.rmatvec(e)))

            s = jax.lax.map(column, eye)
        return 0.5 * (s + s.T)

    def _regularised(self) -> Float[Array, "m m"]:
        """Return ``A = D S D + (I - D)`` of design 3.3."""
        s = self._gram()
        d = self.support
        return jnp.where(d[:, None] & d[None, :], s, 0.0) + jnp.diag(jnp.where(d, 0.0, 1.0).astype(s.dtype))

    # ---- operator methods -----------------------------------------------------------------------------------
    def matvec(self, x: Float[Array, " m"]) -> Float[Array, " m"]:
        """Return ``M C M^T x`` (matrix-free; entries off the support are exactly 0)."""
        return self.map.matvec(self.base.matvec(self.map.rmatvec(x)))

    def solve(self, x: Float[Array, " m"]) -> Float[Array, " m"]:
        """Return ``A^-1 (D x)``: the support-submatrix inverse, 0 off support (``m <= DENSE_LIMIT``)."""
        self._require_dense("solve")
        chol = jnp.linalg.cholesky(self._regularised())
        y = cho_solve((chol, True), jnp.where(self.support, x, 0.0))
        return jnp.where(self.support, y, 0.0)

    def logdet(self) -> Float[Array, ""]:
        """Return ``logdet A``, the log-determinant of the support principal submatrix (``m <= DENSE_LIMIT``)."""
        self._require_dense("logdet")
        chol = jnp.linalg.cholesky(self._regularised())
        return 2.0 * jnp.sum(jnp.log(jnp.diagonal(chol)))

    def sample(self, key: PRNGKeyArray) -> Float[Array, " m"]:
        """Return ``M base.sample(key)`` (exactly 0 off support)."""
        return self.map.matvec(self.base.sample(key))

    def dense(self) -> Float[Array, "m m"]:
        """Return the full m by m matrix with zero rows and columns off support.

        Raises
        ------
        ValueError
            If m > ``DENSE_LIMIT``.
        """
        self._require_dense("dense")
        return self._gram()


# ---- construction -------------------------------------------------------------------------------------------------


def _placeholders() -> tuple[SolveConfig, LogdetProbes]:
    """Inert ``solve_config`` and ``probes`` (the pushforward solves through the support-block Cholesky factor)."""
    return (
        SolveConfig.for_dtype(np.float64, max_steps=1, cond_bound=1.0),
        LogdetProbes(key=jax.random.key(0), n_probe=1, lanczos_steps=1),
    )


def _check_full_row_rank(lm: LinearMap, support: Bool[Array, " m"]) -> None:
    """Raise ``ValueError`` when a concrete dense map has linearly dependent nonzero rows (``M C M^T`` singular)."""
    if lm.dense is None or not _concrete(lm.dense) or not _concrete(support):
        return
    rows = np.asarray(lm.dense)[np.asarray(support)]
    if rows.shape[0] > 0 and np.linalg.matrix_rank(rows) < rows.shape[0]:
        raise ValueError("the nonzero rows of the map are not of full row rank: M C M^T is singular on its support")


def _pushforward(
    op: AbstractNoiseOperator,
    step: LinearMap,
    support: Bool[Array, " m"] | None,
    *,
    applied: str,
    reference_point: int | None,
    reference_date: int | None,
) -> PushforwardCovariance:
    """Apply ``step`` to ``op``; a pushforward ``op`` is flattened and the support recomputed from the product."""
    if step.shape[1] != op.size:
        raise ValueError(f"linear map shape {step.shape} does not match the operator size n={op.size}")
    if isinstance(op, PushforwardCovariance):
        full = step @ op.map
        sup = _support_of(full)
        _check_full_row_rank(full, sup)
        prior = op.frame
        frame = ReferenceFrame(
            reference_point if reference_point is not None else prior.reference_point,
            reference_date if reference_date is not None else prior.reference_date,
            (*prior.applied, applied),
        )
        return PushforwardCovariance(op.base, full, sup, op.solve_config, op.probes, frame)
    config, probes = _placeholders()
    frame = ReferenceFrame(reference_point, reference_date, (applied,))
    sup = _support_of(step) if support is None else support
    _check_full_row_rank(step, sup)
    return PushforwardCovariance(op, step, sup, config, probes, frame)


def dense_array_pushforward(op: AbstractNoiseOperator, linear_map: Float[Array, "m n"]) -> PushforwardCovariance:
    """Return the pushforward of ``op`` by the dense ``(m, n)`` array ``linear_map`` (the body of ``op.transform``).

    ``support = any(M != 0, axis=1)``. The frame has no reference pixel or date and ``applied = ("dense_array",)``; a
    pushforward ``op`` is flattened into a pushforward of its base by the product map. ``solve_config`` and ``probes``
    are inert placeholders: ``solve`` and ``logdet`` use the support-block Cholesky factor.

    Raises
    ------
    ValueError
        If the array is not 2-D with ``n = op.size`` columns, ``m > DENSE_LIMIT``, or (concrete maps) the nonzero rows
        of the map, composed with that of a pushforward ``op``, are not of full row rank.
    """
    a = jnp.asarray(linear_map)
    if a.ndim != 2 or a.shape[1] != op.size:
        raise ValueError(f"linear_map shape {a.shape}; expected a 2-D array with n={op.size} columns")
    if a.shape[0] > DENSE_LIMIT:
        raise ValueError(
            f"output size m={a.shape[0]} exceeds DENSE_LIMIT={DENSE_LIMIT}; use transform_by_stack_transform"
        )
    return _pushforward(
        op, LinearMap.from_dense(a), None, applied=DENSE_ROUTE, reference_point=None, reference_date=None
    )


def transform_by_stack_transform(
    op: AbstractNoiseOperator,
    transform: AbstractStackTransform,
    spec: StackSpec,
    *,
    solve_config: SolveConfig,
    probes: LogdetProbes,
    output_rows: Int[Array, " m"] | None = None,
) -> PushforwardCovariance:
    """Return the pushforward of ``op`` by the matrix-free map of a Phase 01 stack transform (design 3.1, 3.3).

    ``op`` may itself be a ``PushforwardCovariance`` whose output is the input of ``transform`` (``spec`` describes that
    input); the result then flattens to a pushforward of the original base. ``output_rows`` (concrete) keeps only those
    rows of the map, so a square map such as ``ReferencePoint`` can be examined above ``DENSE_LIMIT`` through an m by m
    output. ``ReferencePoint`` and ``ReferenceEpoch`` set the frame's reference pixel and epoch; other transforms
    inherit the frame of ``op``. ``solve_config`` and ``probes`` are stored (inert for the support-block solves).

    Raises
    ------
    TypeError
        If the transform class has no array action (``noise.arraymap``).
    ValueError
        If the transform is inconsistent with ``spec``, the map input size differs from ``op.size`` or ``output_rows``
        is invalid.
    """
    lm = map_from_transform(transform, spec)
    support = output_support(transform, spec)
    if output_rows is not None:
        rows = np.asarray(output_rows)
        lm = restrict_rows(lm, rows)
        support = support[jnp.asarray(rows)]
    key = type(transform).metadata.key
    pixel = transform.pixel if isinstance(transform, ReferencePoint) else None
    epoch = transform.epoch if isinstance(transform, ReferenceEpoch) else None
    out = _pushforward(op, lm, support, applied=key, reference_point=pixel, reference_date=epoch)
    return PushforwardCovariance(out.base, out.map, out.support, solve_config, probes, out.frame)
