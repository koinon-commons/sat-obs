"""Temporal covariance: exponential model, named epoch diagonal and ``separable`` (design 3.7, 3.6, 6; wave 1c).

Discretization: none; ``TemporalCovariance`` is the explicit ``n_epoch`` by ``n_epoch`` matrix
``C[i, j] = sill exp(-|t_i - t_j| / tau)`` (epochs in days since 1970-01-01T00:00:00Z, the Phase 01 convention) and
``IndependentEpochs`` is a diagonal. Exact paths (round-off only): matvec by matmul, solve, logdet and sample by the
Cholesky factor for the model, elementwise for the diagonal. AD modes: jvp, vjp, hvp for matvec, solve, logdet, sample
and dense in ``(sill, tau)`` (model) or ``variance`` (diagonal); epochs are coordinates and are never differentiated
(``stop_gradient``). Claimed invariants: covariance_spd, operator_consistency, covariance_transform. Known limitations:
n_epoch at most ``DENSE_LIMIT`` (the factor is a dense matrix; epochs are few); the epochs must be finite and pairwise
distinct (equal epochs make the matrix singular); the only family is the exponential; ``circulant_eigenvalues`` is None
for both operators (they carry no pixel grid, so a stack-level circulant is the caller's, via ``separable``).

Notes
-----
The exponential form is the standard stationary temporal model and is DERIVED symmetric positive definite: it is the
covariance of a stationary Ornstein-Uhlenbeck process, ``exp(-|h| / tau)`` is positive definite on the real line by
Bochner's theorem (its spectral density is the Cauchy density ``2 tau / (1 + (2 pi f tau)^2)``, positive), and distinct
epochs give a strictly positive definite matrix. It is the Markov kernel, so for sorted epochs the inverse is
tridiagonal and ``det C = sill^n prod_i (1 - rho_i^2)`` with ``rho_i = exp(-gap_i / tau)`` (both DERIVED, tested). A
published temporal atmospheric or deformation covariance quoted from a primary source would replace this family; none
is cited here. ``IndependentEpochs`` is requested by name with a justification (design section 6) and reports the term
``"independent_epoch_noise"``; ``n_epoch`` is its length (the variance is a leaf, so it is derived, not a stored int).
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy and equinox signatures (docs/decisions/tooling.md)
from __future__ import annotations

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_solve
from jaxtyping import Array, Float, PRNGKeyArray

from satobs.core.interfaces import ModelMetadata
from satobs.noise.kronecker import KroneckerCovariance
from satobs.noise.operator import DENSE_LIMIT, AbstractNoiseOperator

__all__ = ["SINGULAR", "TAU_ZERO", "IndependentEpochs", "TemporalCovariance", "separable"]

TAU_ZERO = "tau=0: epochs decouple"
SINGULAR = "singular input matrix: Cholesky fails"
FAMILIES = ("exponential",)
_AD = ("jvp", "vjp", "hvp")
_INVARIANTS = ("covariance_spd", "operator_consistency", "covariance_transform")
_TEMPORAL_TERM = "temporal_correlation"
_EPOCH_TERM = "independent_epoch_noise"


def _concrete(x: Array) -> bool:
    return not isinstance(x, jax.core.Tracer)  # pyright: ignore[reportAttributeAccessIssue]


def _conventions() -> dict[str, str]:
    """Return the conventions of the Kronecker entry (the other noise entries' text), so ``dense`` is not imported."""
    return dict(KroneckerCovariance.metadata.conventions)


def _meta(key: str, name: str, non_smooth: str) -> ModelMetadata:
    return ModelMetadata(
        key=key,
        name=name,
        references=(),
        ad_modes=_AD,
        non_smooth=(non_smooth,),
        invariants=_INVARIANTS,
        validity={},
        conventions=_conventions(),
    )


class TemporalCovariance(AbstractNoiseOperator):
    """Stationary exponential temporal covariance ``sill exp(-|t_i - t_j| / tau)`` (registry key ``noise.temporal``).

    Parameters
    ----------
    epochs
        Epoch times in days since 1970-01-01T00:00:00Z, shape ``(n_epoch,)``; finite and pairwise distinct when
        concrete. A coordinate: no gradient flows to it.
    sill
        Dimensionless amplitude factor (the variance of one epoch), finite and strictly positive when concrete.
    tau
        Correlation time in days, finite and strictly positive when concrete.
    family
        Kernel family, static; only ``"exponential"``.

    Raises
    ------
    ValueError
        On a bad shape, ``n_epoch > DENSE_LIMIT``, an unknown family, or (concrete values) non-finite or repeated
        epochs, or a non-positive ``sill`` or ``tau``.
    """

    epochs: Float[Array, " epoch"]
    sill: Float[Array, ""]
    tau: Float[Array, ""]
    family: str = eqx.field(static=True, default="exponential")
    metadata: ClassVar[ModelMetadata] = _meta(  # pyright: ignore[reportIncompatibleVariableOverride]
        "noise.temporal", "Exponential temporal covariance over epochs", TAU_ZERO
    )

    def __check_init__(self) -> None:
        """Validate shapes, the family, and concrete epoch and parameter values."""
        if self.family not in FAMILIES:
            raise ValueError(f"unknown temporal family {self.family!r}; expected one of {FAMILIES}")
        if jnp.ndim(self.epochs) != 1 or jnp.size(self.epochs) < 1:
            raise ValueError(f"epochs must be a non-empty vector, got shape {jnp.shape(self.epochs)}")
        if jnp.shape(self.epochs)[0] > DENSE_LIMIT:
            raise ValueError(f"n_epoch={jnp.shape(self.epochs)[0]} exceeds DENSE_LIMIT={DENSE_LIMIT}")
        for name in ("sill", "tau"):
            if jnp.ndim(getattr(self, name)) != 0:
                raise ValueError(f"{name} must be a scalar, got shape {jnp.shape(getattr(self, name))}")
            v = getattr(self, name)
            if _concrete(v) and not bool(jnp.isfinite(v) & (v > 0.0)):
                raise ValueError(f"{name} must be finite and strictly positive, got {float(v)}")
        if _concrete(self.epochs):
            if not bool(jnp.all(jnp.isfinite(self.epochs))):
                raise ValueError("epochs must be finite")
            e = jnp.sort(self.epochs)
            if e.shape[0] > 1 and not bool(jnp.all(jnp.diff(e) > 0.0)):
                raise ValueError("epochs must be pairwise distinct (equal epochs make the covariance singular)")

    def _matrix(self) -> Float[Array, "n n"]:
        e = jax.lax.stop_gradient(self.epochs)
        return self.sill * jnp.exp(-jnp.abs(e[:, None] - e[None, :]) / self.tau)

    @property
    def size(self) -> int:
        """Operator dimension ``n_epoch``."""
        return int(jnp.shape(self.epochs)[0])

    @property
    def included_error_terms(self) -> tuple[str, ...]:
        """``("temporal_correlation",)``."""
        return (_TEMPORAL_TERM,)

    @property
    def is_exact_logdet(self) -> bool:
        """The log-determinant comes from the Cholesky factor: exact."""
        return True

    def _check_size(self, x: Float[Array, " n"]) -> None:
        if jnp.shape(x)[0] != self.size:
            raise ValueError(f"vector length {jnp.shape(x)[0]} does not match operator size n_epoch = {self.size}")

    def matvec(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        """Return ``C x``."""
        self._check_size(x)
        return self._matrix() @ x

    def solve(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        """Return ``C^-1 x`` by the Cholesky factor (direct, no iteration)."""
        self._check_size(x)
        return cho_solve((jnp.linalg.cholesky(self._matrix()), True), x)

    def logdet(self) -> Float[Array, ""]:
        """Return ``2 sum log diag(chol)``."""
        return 2.0 * jnp.sum(jnp.log(jnp.diagonal(jnp.linalg.cholesky(self._matrix()))))

    def sample(self, key: PRNGKeyArray) -> Float[Array, " n"]:
        """Return ``chol z`` with ``z`` standard normal from ``key``."""
        z = jax.random.normal(key, (self.size,), dtype=self.sill.dtype)
        return jnp.linalg.cholesky(self._matrix()) @ z

    def dense(self) -> Float[Array, "n n"]:
        """Return the matrix ``sill exp(-|dt| / tau)``."""
        return self._matrix()


class IndependentEpochs(AbstractNoiseOperator):
    """Diagonal covariance over epochs requested by name (registry key ``noise.independent_epochs``).

    Parameters
    ----------
    variance
        Per-epoch variances, shape ``(n_epoch,)``, finite and strictly positive (concrete values are checked).
    justification
        Non-empty statement of why independent epochs are wanted (design section 6, rule 1).

    Raises
    ------
    ValueError
        On an empty or blank justification, a variance that is not a positive finite vector, or ``dense()`` above
        ``DENSE_LIMIT``.
    """

    variance: Float[Array, " epoch"]
    justification: str = eqx.field(static=True)
    metadata: ClassVar[ModelMetadata] = _meta(  # pyright: ignore[reportIncompatibleVariableOverride]
        "noise.independent_epochs", "Named independent-epoch diagonal noise", SINGULAR
    )

    def __check_init__(self) -> None:
        """Validate the justification and the variance vector."""
        if not self.justification.strip():
            raise ValueError("IndependentEpochs requires a non-empty justification (design section 6)")
        if jnp.ndim(self.variance) != 1:
            raise ValueError(f"variance must have shape (n_epoch,), got {jnp.shape(self.variance)}")
        if _concrete(self.variance) and not bool(jnp.all(jnp.isfinite(self.variance) & (self.variance > 0.0))):
            raise ValueError("variance must be finite and strictly positive")

    @property
    def n_epoch(self) -> int:
        """Number of epochs."""
        return int(jnp.shape(self.variance)[0])

    @property
    def size(self) -> int:
        """Operator dimension ``n_epoch``."""
        return self.n_epoch

    @property
    def included_error_terms(self) -> tuple[str, ...]:
        """``("independent_epoch_noise",)``."""
        return (_EPOCH_TERM,)

    @property
    def is_exact_logdet(self) -> bool:
        """Exact (sum of logs)."""
        return True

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
        return jnp.sqrt(self.variance) * jax.random.normal(key, (self.n_epoch,), dtype=self.variance.dtype)

    def dense(self) -> Float[Array, "n n"]:
        """Return ``diag(variance)``.

        Raises
        ------
        ValueError
            If ``n_epoch > DENSE_LIMIT``.
        """
        if self.n_epoch > DENSE_LIMIT:
            raise ValueError(f"n={self.n_epoch} exceeds DENSE_LIMIT={DENSE_LIMIT}; dense() is not built")
        return jnp.diag(self.variance)


def separable(temporal: AbstractNoiseOperator, spatial: AbstractNoiseOperator) -> KroneckerCovariance:
    """Return the separable space-time covariance ``temporal (x) spatial`` on ``vec(epoch, pixel)``.

    Raises
    ------
    TypeError
        If an operand is not an ``AbstractNoiseOperator`` (from ``KroneckerCovariance``).
    """
    return KroneckerCovariance(temporal=temporal, spatial=spatial)
