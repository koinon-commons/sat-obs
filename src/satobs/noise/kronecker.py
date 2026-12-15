"""Separable space-time covariance ``C = A (x) B`` on ``vec(epoch, pixel)`` (phase-04 design 3.1, 3.2; wave 1b).

Discretization: none; ``A`` (temporal, ``n_epoch`` by ``n_epoch``) and ``B`` (spatial, ``n_pixel`` by ``n_pixel``) are
any ``AbstractNoiseOperator``, and ``C`` is never formed except by ``dense()`` (n at most ``DENSE_LIMIT``). Vectors are
row-major ``(epoch, pixel)``, ``n = n_epoch n_pixel``, so with ``X`` the ``(n_epoch, n_pixel)`` reshape of ``x``
``C x = A X B^T`` (``B`` symmetric). Exact paths (round-off only): matvec applies ``A`` to the epoch axis and ``B`` to
the pixel axis, solve is the Kronecker of the factors' solves (``C^-1 = A^-1 (x) B^-1``), logdet is
``n_pixel logdet(A) + n_epoch logdet(B)`` (DERIVED: the eigenvalues of ``C`` are the products ``a_i b_j``, so
``log det C = sum_ij (log a_i + log b_j)``), and sample is ``L_A Z L_B^T`` with ``Z`` standard normal and ``L`` the
Cholesky factors (``Cov vec(L_A Z L_B^T) = A (x) B`` by ``vec`` of a matrix product; DERIVED). AD modes: jvp, vjp,
hvp for matvec, solve, logdet, sample and dense in the factor matrices; smooth away from a singular factor. Claimed
invariants: covariance_spd, operator_consistency, covariance_transform. Known limitations: ``sample`` factors each
operand by a dense Cholesky, so each factor must have size at most ``DENSE_LIMIT`` (``ValueError`` otherwise);
``dense()`` needs ``n <= DENSE_LIMIT``; the logdet is exact only if both factors' logdets are exact; no circulant
structure because the operator couples epochs (design 3.2a), so ``circulant_eigenvalues`` is None.

Notes
-----
Error terms included: the first-seen-order union of the temporal then the spatial factor's terms. The operator-level
imports are ``operator`` only (design import table); convention text is repeated from ``dense`` for that reason.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy and equinox signatures (docs/decisions/tooling.md)
from __future__ import annotations

from typing import ClassVar

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from satobs.core.interfaces import ModelMetadata
from satobs.geometry import conventions
from satobs.noise.operator import DENSE_LIMIT, AbstractNoiseOperator

__all__ = ["KroneckerCovariance"]

SINGULAR = "singular input matrix: Cholesky fails"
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
    out["vec_order"] = "row-major (epoch, pixel), n = epoch * pixel"
    out["units"] = "m^2 of line-of-sight displacement"
    return out


def _cholesky(op: AbstractNoiseOperator, name: str) -> Float[Array, "k k"]:
    if op.size > DENSE_LIMIT:
        raise ValueError(
            f"sample needs a dense Cholesky of the {name} factor, but its size {op.size} exceeds DENSE_LIMIT="
            f"{DENSE_LIMIT}; sample the factors separately or use a grid operator"
        )
    return jnp.linalg.cholesky(op.dense())


class KroneckerCovariance(AbstractNoiseOperator):
    """``C = temporal (x) spatial`` on ``vec(epoch, pixel)`` (registry key ``noise.kronecker``).

    Parameters
    ----------
    temporal
        Operator of size ``n_epoch`` (the epoch factor ``A``).
    spatial
        Operator of size ``n_pixel`` (the pixel factor ``B``).

    Raises
    ------
    TypeError
        If an operand is not an ``AbstractNoiseOperator``.
    """

    temporal: AbstractNoiseOperator
    spatial: AbstractNoiseOperator
    metadata: ClassVar[ModelMetadata] = ModelMetadata(  # pyright: ignore[reportIncompatibleVariableOverride]
        key="noise.kronecker",
        name="Separable (Kronecker) space-time covariance",
        references=(),
        ad_modes=("jvp", "vjp", "hvp"),
        non_smooth=(SINGULAR,),
        invariants=("covariance_spd", "operator_consistency", "covariance_transform"),
        validity={},
        conventions=_conventions(),
    )

    def __check_init__(self) -> None:
        """Both operands must be noise operators."""
        for name in ("temporal", "spatial"):
            if not isinstance(getattr(self, name), AbstractNoiseOperator):
                raise TypeError(f"{name} must be an AbstractNoiseOperator, got {type(getattr(self, name)).__name__}")

    @property
    def n_epoch(self) -> int:
        """Size of the temporal factor."""
        return self.temporal.size

    @property
    def n_pixel(self) -> int:
        """Size of the spatial factor."""
        return self.spatial.size

    @property
    def size(self) -> int:
        """Operator dimension ``n_epoch n_pixel``."""
        return self.n_epoch * self.n_pixel

    @property
    def included_error_terms(self) -> tuple[str, ...]:
        """Union of the factors' error terms, temporal first, in first-seen order."""
        return tuple(dict.fromkeys((*self.temporal.included_error_terms, *self.spatial.included_error_terms)))

    @property
    def is_exact_logdet(self) -> bool:
        """Exact exactly when both factors' logdets are."""
        return self.temporal.is_exact_logdet and self.spatial.is_exact_logdet

    def _apply(
        self,
        first: AbstractNoiseOperator,
        second: AbstractNoiseOperator,
        x: Float[Array, " n"],
        method: str,
    ) -> Float[Array, " n"]:
        if x.shape[0] != self.size:
            raise ValueError(f"vector length {x.shape[0]} does not match n_epoch * n_pixel = {self.size}")
        grid = x.reshape(self.n_epoch, self.n_pixel)
        over_epoch = jax.vmap(getattr(first, method), in_axes=1, out_axes=1)(grid)
        return jax.vmap(getattr(second, method))(over_epoch).reshape(-1)

    def matvec(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        """Return ``C x = vec(A X B^T)`` by applying the factors along their axes."""
        return self._apply(self.temporal, self.spatial, x, "matvec")

    def solve(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        """Return ``C^-1 x = vec(A^-1 X B^-T)``, the Kronecker of the factors' solves."""
        return self._apply(self.temporal, self.spatial, x, "solve")

    def logdet(self) -> Float[Array, ""]:
        """Return ``n_pixel logdet(A) + n_epoch logdet(B)``."""
        return self.n_pixel * self.temporal.logdet() + self.n_epoch * self.spatial.logdet()

    def sample(self, key: PRNGKeyArray) -> Float[Array, " n"]:
        """Return ``vec(L_A Z L_B^T)`` with ``Z`` standard normal from ``key`` (Cholesky factors of dense factors).

        Raises
        ------
        ValueError
            If a factor is larger than ``DENSE_LIMIT``.
        """
        la, lb = _cholesky(self.temporal, "temporal"), _cholesky(self.spatial, "spatial")
        z = jax.random.normal(key, (self.n_epoch, self.n_pixel), dtype=la.dtype)
        return (la @ z @ lb.T).reshape(-1)

    def dense(self) -> Float[Array, "n n"]:
        """Return ``kron(A, B)``.

        Raises
        ------
        ValueError
            If n > ``DENSE_LIMIT``.
        """
        if self.size > DENSE_LIMIT:
            raise ValueError(f"n={self.size} exceeds DENSE_LIMIT={DENSE_LIMIT}; dense() is not built")
        return jnp.kron(self.temporal.dense(), self.spatial.dense())
