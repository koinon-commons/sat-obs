"""Low-rank-plus-base covariance and nuisance-basis marginalisation (phase-04 design 3.1, 3.5; wave 1b).

``LowRankPlusBase`` is ``C = B + U diag(s) U^T`` with ``B`` a proper SPD noise operator, ``U`` an ``n`` by ``q`` design
(array or ``LinearMap``) and ``s >= 0``. Discretization: none. Exact paths (round-off only), both DERIVED:

* Woodbury, written without ``S^-1`` so that it is smooth at ``s = 0``: with ``G = U^T B^-1 U`` and
  ``M = I + S G``, ``C^-1 = B^-1 - B^-1 U M^-1 S U^T B^-1`` (``M`` is invertible because ``S G`` has the non-negative
  eigenvalues of ``S^(1/2) G S^(1/2)``).
* Matrix determinant lemma: ``log det C = log det B + log det M`` (``det(I + S G) = det(I + S^(1/2) G S^(1/2)) > 0``).

``sample`` is ``B``'s draw plus ``U sqrt(S) z``. AD modes: jvp, vjp, hvp for solve, logdet and dense in the base
matrix and ``prior_variance``; smooth away from a singular base. Claimed invariants: covariance_spd,
operator_consistency, covariance_transform. Known limitations: ``q <= DENSE_LIMIT`` (the capacitance is dense);
``solve`` and ``logdet`` do ``q`` base solves per call; ``dense()`` needs ``n <= DENSE_LIMIT``; the logdet is exact only
if the base's is; ``circulant_eigenvalues`` is None.

``AbstractNuisanceBasis`` (ramp, stratified delay; wave 1c) is NOT an operator: its ``U diag(s) U^T`` is singular for
``q < n``, so it has no ``solve`` or ``logdet``. ``marginal_covariance(base, basis)`` returns ``LowRankPlusBase`` over a
proper SPD base. Column order of an ``"independent"`` basis is epoch-major ``(epoch, coefficient)``.

Notes
-----
Error terms included: the base's terms then the nuisance terms, first-seen order. The imports are ``operator`` and
``linear_map`` only (design import table); convention text is repeated from ``dense`` for that reason.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy and equinox signatures (docs/decisions/tooling.md)
from __future__ import annotations

import abc
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray

from satobs.core.interfaces import ModelMetadata
from satobs.geometry import conventions
from satobs.noise.linear_map import LinearMap
from satobs.noise.operator import DENSE_LIMIT, ERROR_TERMS, AbstractNoiseOperator

__all__ = ["SINGULAR", "AbstractNuisanceBasis", "LowRankPlusBase", "marginal_covariance"]

SINGULAR = "singular input matrix: Cholesky fails"
_NA = "n/a: scalar line-of-sight field; no projection inside noise models"
_COUPLINGS = ("independent", "common")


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


def _concrete(x: Array) -> bool:
    return not isinstance(x, jax.core.Tracer)  # pyright: ignore[reportAttributeAccessIssue]


def _check_terms(terms: tuple[str, ...]) -> None:
    for t in terms:
        if t not in ERROR_TERMS:
            raise ValueError(f"unknown error term {t!r}; expected a subset of {ERROR_TERMS}")
    if len(set(terms)) != len(terms):
        raise ValueError(f"duplicate error terms in {terms}")


def _check_prior(prior_variance: Array) -> None:
    if jnp.ndim(prior_variance) != 1:
        raise ValueError(f"prior_variance must be 1-D, got shape {jnp.shape(prior_variance)}")
    if _concrete(prior_variance) and bool(jnp.any(prior_variance < 0.0)):
        raise ValueError("prior_variance has a negative entry; the nuisance covariance must be positive semidefinite")


class AbstractNuisanceBasis(eqx.Module):
    """Rank-q Gaussian nuisance ``A diag(s) A^T`` described by a design and a required prior variance (not an operator).

    ``prior_variance`` has one entry per coefficient; with ``coupling == "independent"`` every epoch has its own set,
    so the column prior is ``prior_variance`` tiled ``n_epoch`` times (epoch-major), with ``"common"`` it is as given.
    """

    terms: tuple[str, ...] = eqx.field(static=True)
    n_epoch: int = eqx.field(static=True)
    coupling: str = eqx.field(static=True)
    prior_variance: Float[Array, " q"]

    def __check_init__(self) -> None:
        """Validate the static configuration and, when concrete, the prior."""
        _check_terms(self.terms)
        if self.coupling not in _COUPLINGS:
            raise ValueError(f"coupling must be one of {_COUPLINGS}, got {self.coupling!r}")
        if self.n_epoch < 1:
            raise ValueError(f"n_epoch must be at least 1, got {self.n_epoch}")
        _check_prior(self.prior_variance)

    @abc.abstractmethod
    def design(self) -> Float[Array, "n q_total"]:
        """Return the pixel design on ``vec(epoch, pixel)``."""

    def column_prior_variance(self) -> Float[Array, " q_total"]:
        """Return the prior variance of every design column (tiled per epoch when ``coupling == "independent"``)."""
        if self.coupling == "independent":
            return jnp.tile(self.prior_variance, self.n_epoch)
        return self.prior_variance


class LowRankPlusBase(AbstractNoiseOperator):
    """``C = base + U diag(prior_variance) U^T`` (registry key ``noise.low_rank_plus_base``).

    Parameters
    ----------
    base
        Proper SPD operator of size ``n``.
    design
        ``n`` by ``q`` array or ``LinearMap`` ``U``.
    prior_variance
        ``s``, length ``q``, non-negative (checked when concrete).
    terms
        Error terms the low-rank part represents (static; default none).

    Raises
    ------
    TypeError
        If ``base`` is not an ``AbstractNoiseOperator``.
    ValueError
        On a shape mismatch, ``q > DENSE_LIMIT``, a negative prior variance or an unknown error term.
    """

    base: AbstractNoiseOperator
    design: Float[Array, ...] | LinearMap  # anonymous dims: shape errors are ValueErrors from __check_init__
    prior_variance: Float[Array, ...]
    terms: tuple[str, ...] = eqx.field(static=True, default=())
    metadata: ClassVar[ModelMetadata] = ModelMetadata(  # pyright: ignore[reportIncompatibleVariableOverride]
        key="noise.low_rank_plus_base",
        name="Low-rank plus base covariance (Woodbury)",
        references=(),
        ad_modes=("jvp", "vjp", "hvp"),
        non_smooth=(SINGULAR,),
        invariants=("covariance_spd", "operator_consistency", "covariance_transform"),
        validity={},
        conventions=_conventions(),
    )

    def __check_init__(self) -> None:
        """Validate operands and shapes (static, so safe under tracing)."""
        if not isinstance(self.base, AbstractNoiseOperator):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"base must be an AbstractNoiseOperator, got {type(self.base).__name__}")
        shape = self.design.shape if isinstance(self.design, LinearMap) else jnp.shape(self.design)
        if len(shape) != 2:
            raise ValueError(f"design must be 2-D, got shape {tuple(shape)}")
        if shape[0] != self.base.size:
            raise ValueError(f"design has {shape[0]} rows but the base has size {self.base.size}")
        if shape[1] > DENSE_LIMIT:
            raise ValueError(f"rank q={shape[1]} exceeds DENSE_LIMIT={DENSE_LIMIT}")
        _check_prior(self.prior_variance)
        if jnp.shape(self.prior_variance)[0] != shape[1]:
            raise ValueError(
                f"prior_variance has length {jnp.shape(self.prior_variance)[0]}, design has {shape[1]} columns"
            )
        _check_terms(self.terms)

    @property
    def rank(self) -> int:
        """Number of design columns ``q``."""
        return int(jnp.shape(self.prior_variance)[0])

    @property
    def size(self) -> int:
        """Operator dimension ``n``."""
        return self.base.size

    @property
    def included_error_terms(self) -> tuple[str, ...]:
        """The base's terms then the nuisance terms, first-seen order."""
        return tuple(dict.fromkeys((*self.base.included_error_terms, *self.terms)))

    @property
    def is_exact_logdet(self) -> bool:
        """Exact exactly when the base's logdet is."""
        return self.base.is_exact_logdet

    def _check_vector(self, x: Float[Array, " n"]) -> None:
        if jnp.shape(x) != (self.size,):
            raise ValueError(f"vector shape {jnp.shape(x)} does not match operator size {self.size}")

    def _columns(self) -> Float[Array, "n q"]:
        if isinstance(self.design, LinearMap):
            return jax.vmap(self.design.matvec)(jnp.eye(self.rank, dtype=self.prior_variance.dtype)).T
        return self.design

    def _capacitance(self) -> tuple[Float[Array, "n q"], Float[Array, "q q"]]:
        """Return ``B^-1 U`` and ``M = I + S U^T B^-1 U``."""
        u = self._columns()
        biu = jax.vmap(self.base.solve, in_axes=1, out_axes=1)(u)
        m = jnp.eye(self.rank, dtype=biu.dtype) + self.prior_variance[:, None] * (u.T @ biu)
        return biu, m

    def matvec(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        """Return ``B x + U (s * U^T x)``."""
        self._check_vector(x)
        u = self._columns()
        return self.base.matvec(x) + u @ (self.prior_variance * (u.T @ x))

    def solve(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        """Return ``C^-1 x`` by Woodbury (q by q capacitance, dense)."""
        self._check_vector(x)
        u = self._columns()
        biu, m = self._capacitance()
        y = self.base.solve(x)
        w = jnp.linalg.solve(m, self.prior_variance * (u.T @ y))
        return y - biu @ w

    def logdet(self) -> Float[Array, ""]:
        """Return ``log det B + log det(I + S U^T B^-1 U)`` (matrix determinant lemma)."""
        _, m = self._capacitance()
        return self.base.logdet() + jnp.linalg.slogdet(m)[1]

    def sample(self, key: PRNGKeyArray) -> Float[Array, " n"]:
        """Return ``base.sample(k1) + U sqrt(s) z`` with ``(k1, k2) = split(key)`` and ``z`` standard normal."""
        k1, k2 = jax.random.split(key)
        u = self._columns()
        z = jax.random.normal(k2, (self.rank,), dtype=u.dtype)
        return self.base.sample(k1) + u @ (jnp.sqrt(self.prior_variance) * z)

    def dense(self) -> Float[Array, "n n"]:
        """Return ``B + U diag(s) U^T``.

        Raises
        ------
        ValueError
            If n > ``DENSE_LIMIT``.
        """
        if self.size > DENSE_LIMIT:
            raise ValueError(f"n={self.size} exceeds DENSE_LIMIT={DENSE_LIMIT}; dense() is not built")
        u = self._columns()
        return self.base.dense() + (u * self.prior_variance) @ u.T


def marginal_covariance(base: AbstractNoiseOperator, nuisance: AbstractNuisanceBasis) -> LowRankPlusBase:
    """Return the covariance of ``e + A b`` for ``e ~ N(0, base)``, ``b ~ N(0, S)``: ``base + A S A^T``.

    Raises
    ------
    TypeError
        If the operands have the wrong types.
    ValueError
        If the design rows differ from ``base.size``, the columns from the column prior, or (concrete design) the
        design is rank deficient (a nuisance with a null direction is not identifiable from the data).
    """
    if not isinstance(base, AbstractNoiseOperator):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"base must be an AbstractNoiseOperator, got {type(base).__name__}")
    if not isinstance(nuisance, AbstractNuisanceBasis):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"nuisance must be an AbstractNuisanceBasis, got {type(nuisance).__name__}")
    design = nuisance.design()
    prior = nuisance.column_prior_variance()
    if jnp.shape(design)[0] != base.size:
        raise ValueError(f"design has {jnp.shape(design)[0]} rows but the base has size {base.size}")
    if jnp.shape(design)[1] != jnp.shape(prior)[0]:
        raise ValueError(f"design has {jnp.shape(design)[1]} columns but the column prior has {jnp.shape(prior)[0]}")
    if _concrete(design):
        rank = int(np.linalg.matrix_rank(np.asarray(design)))
        if rank < jnp.shape(design)[1]:
            raise ValueError(f"design rank {rank} is below its {jnp.shape(design)[1]} columns (rank-deficient design)")
    return LowRankPlusBase(base=base, design=design, prior_variance=prior, terms=nuisance.terms)
