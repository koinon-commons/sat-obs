"""Dense covariance and the named independent-pixel diagonal (phase-04 design 3.1, 6; wave 1a).

Discretization: none; the operator is an explicit n by n matrix (n at most ``DENSE_LIMIT``) or a diagonal. Exact paths:
matvec by matmul, solve and logdet and sample by the Cholesky factor. Design order: exact (round-off only). AD modes:
jvp, vjp, hvp for matvec, solve, logdet, sample and dense in the matrix (``DenseCovariance``) or the variance
(``IndependentPixelNoise``); both are smooth away from a singular matrix. Claimed invariants: covariance_spd,
operator_consistency, covariance_transform. Known limitations: ``DenseCovariance`` is the reference oracle and is
limited to n <= ``DENSE_LIMIT``; the diagonal is never a default (design section 6) and needs a justification.

Notes
-----
``logdet = 2 sum log diag(chol)`` and ``solve = chol^-T chol^-1`` are DERIVED (standard Cholesky identities, no source
needed). ``IndependentPixelNoise`` optionally carries ``layout = (n_epoch, ny, nx)``, which only serves
``circulant_eigenvalues`` (the Chan circulant of a diagonal D is mean(D) I per epoch block, design 3.2a); without it
the operator has no grid structure and reports ``None``. Error terms included: ``DenseCovariance`` the ``terms`` it was
built with; ``IndependentPixelNoise`` ``"independent_pixel_noise"``.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy, jax.scipy and equinox signatures (docs/decisions/tooling.md)
from __future__ import annotations

import math
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cho_solve
from jaxtyping import Array, Float, PRNGKeyArray

from satobs.core.interfaces import ModelMetadata
from satobs.geometry import conventions
from satobs.noise.operator import DENSE_LIMIT, ERROR_TERMS, AbstractNoiseOperator

__all__ = ["DenseCovariance", "IndependentPixelNoise", "noise_conventions"]

SINGULAR = "singular input matrix: Cholesky fails"
_NA = "n/a: scalar line-of-sight field; no projection inside noise models"
_PIXEL_TERM = "independent_pixel_noise"


def noise_conventions() -> dict[str, str]:
    """Return the conventions dict of the noise entries: the nine Phase 01 keys plus ``vec_order`` and ``units``."""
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


_INVARIANTS = ("covariance_spd", "operator_consistency", "covariance_transform")
_AD = ("jvp", "vjp", "hvp")


def _concrete(x: Array) -> bool:
    return not isinstance(x, jax.core.Tracer)  # pyright: ignore[reportAttributeAccessIssue]


def _check_terms(terms: tuple[str, ...]) -> None:
    for t in terms:
        if t not in ERROR_TERMS:
            raise ValueError(f"unknown error term {t!r}; expected a subset of {ERROR_TERMS}")
        if t == "pairwise_decorrelation":
            raise ValueError("'pairwise_decorrelation' is never included in Phase 04 (deferred to Phase 05)")
    if len(set(terms)) != len(terms):
        raise ValueError(f"duplicate error terms in {terms}")


class DenseCovariance(AbstractNoiseOperator):
    """Explicit symmetric positive definite covariance with its Cholesky factor (registry key ``noise.dense``).

    Build with ``from_matrix``; ``matrix`` and ``chol`` are array leaves, ``terms`` is static. The test oracle for
    every structured operator, limited to ``n <= DENSE_LIMIT``.
    """

    matrix: Float[Array, "n n"]
    chol: Float[Array, "n n"]
    terms: tuple[str, ...] = eqx.field(static=True)
    metadata: ClassVar[ModelMetadata] = ModelMetadata(  # pyright: ignore[reportIncompatibleVariableOverride]
        key="noise.dense",
        name="Dense covariance with Cholesky factor",
        references=(),
        ad_modes=_AD,
        non_smooth=(SINGULAR,),
        invariants=_INVARIANTS,
        validity={},
        conventions=noise_conventions(),
    )

    def __check_init__(self) -> None:
        """Validate shapes and the error-term names (shapes are static, so this is safe under tracing)."""
        shape = jnp.shape(self.matrix)
        if len(shape) != 2 or shape[0] != shape[1] or jnp.shape(self.chol) != shape:
            raise ValueError(f"matrix and chol must be square and equal, got {shape} and {jnp.shape(self.chol)}")
        if shape[0] > DENSE_LIMIT:
            raise ValueError(f"n={shape[0]} exceeds DENSE_LIMIT={DENSE_LIMIT}")
        _check_terms(self.terms)

    @staticmethod
    def from_matrix(matrix: Float[Array, "n n"], *, terms: tuple[str, ...]) -> DenseCovariance:
        """Build from a symmetric positive definite matrix and the error terms it represents.

        Raises
        ------
        ValueError
            If n > ``DENSE_LIMIT``, the matrix is not square, not symmetric to ``n u max|M|`` (u the unit round-off;
            concrete values only), or the Cholesky factor is not finite (``"singular input matrix: Cholesky fails"``;
            concrete values only), or ``terms`` is not a duplicate-free subset of ``ERROR_TERMS`` without the
            deferred pairwise term.
        """
        shape = tuple(np.shape(matrix))
        if len(shape) != 2 or shape[0] != shape[1]:
            raise ValueError(f"matrix must be square, got shape {shape}")
        if shape[0] > DENSE_LIMIT:
            raise ValueError(f"n={shape[0]} exceeds DENSE_LIMIT={DENSE_LIMIT}; use a structured operator")
        _check_terms(terms)
        m = jnp.asarray(matrix)
        chol = jnp.linalg.cholesky(m)
        if _concrete(m):
            u = float(jnp.finfo(m.dtype).eps) / 2.0
            asym = float(jnp.max(jnp.abs(m - m.T), initial=0.0))
            if asym > shape[0] * u * float(jnp.max(jnp.abs(m), initial=0.0)):
                raise ValueError(f"matrix is not symmetric: max |M - M^T| = {asym:.3e}")
            if not bool(jnp.all(jnp.isfinite(chol))):
                raise ValueError(SINGULAR)
        return DenseCovariance(matrix=m, chol=chol, terms=tuple(terms))

    @property
    def size(self) -> int:
        """Operator dimension n."""
        return int(jnp.shape(self.matrix)[0])

    @property
    def included_error_terms(self) -> tuple[str, ...]:
        """The error terms this matrix was declared to represent."""
        return self.terms

    @property
    def is_exact_logdet(self) -> bool:
        """The log-determinant comes from the Cholesky factor: exact."""
        return True

    def matvec(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        """Return ``C x``."""
        return self.matrix @ x

    def solve(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        """Return ``C^-1 x`` by the Cholesky factor (direct, no iteration)."""
        return cho_solve((self.chol, True), x)

    def logdet(self) -> Float[Array, ""]:
        """Return ``2 sum log diag(chol)``."""
        return 2.0 * jnp.sum(jnp.log(jnp.diagonal(self.chol)))

    def sample(self, key: PRNGKeyArray) -> Float[Array, " n"]:
        """Return ``chol z`` with ``z`` standard normal from ``key``."""
        z = jax.random.normal(key, (self.size,), dtype=self.matrix.dtype)
        return self.chol @ z

    def dense(self) -> Float[Array, "n n"]:
        """Return the matrix."""
        return self.matrix


class IndependentPixelNoise(AbstractNoiseOperator):
    """Diagonal covariance requested by name (registry key ``noise.independent_pixels``).

    Parameters
    ----------
    variance
        Per-entry variances, shape (n,), finite and strictly positive (concrete values are checked).
    justification
        Non-empty statement of why independent noise is wanted (design section 6, rule 1).
    layout
        Optional ``(n_epoch, ny, nx)`` with ``n_epoch ny nx = n``; only used by ``circulant_eigenvalues``.
    """

    variance: Float[Array, " n"]
    justification: str = eqx.field(static=True)
    layout: tuple[int, int, int] | None = eqx.field(static=True, default=None)
    metadata: ClassVar[ModelMetadata] = ModelMetadata(  # pyright: ignore[reportIncompatibleVariableOverride]
        key="noise.independent_pixels",
        name="Named independent-pixel diagonal noise",
        references=(),
        ad_modes=_AD,
        non_smooth=(SINGULAR,),
        invariants=_INVARIANTS,
        validity={},
        conventions=noise_conventions(),
    )

    def __check_init__(self) -> None:
        """Validate justification, variance rank, concrete variance values and the layout."""
        if not self.justification.strip():
            raise ValueError("IndependentPixelNoise requires a non-empty justification (design section 6)")
        if jnp.ndim(self.variance) != 1:
            raise ValueError(f"variance must have shape (n,), got {jnp.shape(self.variance)}")
        if _concrete(self.variance) and not bool(jnp.all(jnp.isfinite(self.variance) & (self.variance > 0.0))):
            raise ValueError("variance must be finite and strictly positive")
        if self.layout is not None and math.prod(self.layout) != jnp.shape(self.variance)[0]:
            raise ValueError(f"layout {self.layout} does not multiply to n={jnp.shape(self.variance)[0]}")

    @property
    def size(self) -> int:
        """Operator dimension n."""
        return int(jnp.shape(self.variance)[0])

    @property
    def included_error_terms(self) -> tuple[str, ...]:
        """``("independent_pixel_noise",)``."""
        return (_PIXEL_TERM,)

    @property
    def is_exact_logdet(self) -> bool:
        """Exact (sum of logs)."""
        return True

    def _circulant_eigenvalues(self) -> Float[Array, "epoch ny nx"] | None:
        """Per-epoch mean variance as a constant (epoch, ny, nx) array when ``layout`` is given, else None."""
        if self.layout is None:
            return None
        n_epoch, ny, nx = self.layout
        mean = jnp.mean(self.variance.reshape(n_epoch, ny * nx), axis=1)
        return jnp.broadcast_to(mean[:, None, None], self.layout)

    def matvec(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        """Return ``variance * x``."""
        return self.variance * x

    def solve(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        """Return ``x / variance``."""
        return x / self.variance

    def logdet(self) -> Float[Array, ""]:
        """Return ``sum log variance``."""
        return jnp.sum(jnp.log(self.variance))

    def sample(self, key: PRNGKeyArray) -> Float[Array, " n"]:
        """Return ``sqrt(variance) z`` with ``z`` standard normal from ``key``."""
        return jnp.sqrt(self.variance) * jax.random.normal(key, (self.size,), dtype=self.variance.dtype)

    def dense(self) -> Float[Array, "n n"]:
        """Return ``diag(variance)``.

        Raises
        ------
        ValueError
            If n > ``DENSE_LIMIT``.
        """
        if self.size > DENSE_LIMIT:
            raise ValueError(f"n={self.size} exceeds DENSE_LIMIT={DENSE_LIMIT}; dense() is not built")
        return jnp.diag(self.variance)
