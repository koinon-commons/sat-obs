"""Topography-correlated stratified delay as a nuisance regression basis (phase-04 design 3.5; wave 1c).

``StratifiedDelay`` is a rank-q Gaussian nuisance ``A diag(s) A^T`` whose design columns are powers of the pixel
height ``h`` in metres: order 1 gives ``h`` (the coefficient is the delay per metre of height), order 2 gives
``h, h^2``. The heights are used as given (not centred or rescaled), so the prior variances ``s`` are per
``(m/m)^2`` for the linear column and per ``(m/m^2)^2`` for the quadratic one; an offset belongs to ``OrbitalRamp``.
It is NOT an operator (the matrix is singular for ``q < n``, so it has no ``solve`` or ``logdet``) and is consumed
through ``satobs.noise.lowrank.marginal_covariance``. With ``coupling == "independent"`` every epoch has its own
coefficients (column order epoch-major ``(epoch, coefficient)``), with ``"common"`` they are shared. Typical
magnitudes of the coefficient are user data and are not quoted here (design section 3.5). Discretization: none.
Exact. AD modes: jvp, vjp, hvp, declared for the composed map ``prior_variance -> marginal_covariance(base, basis)``
(``solve``, ``logdet``, ``dense``); the heights are static data (``stop_gradient``; a coordinate derivative is an
undeclared mode). Claimed invariants: none (the covariance checks run on ``noise.low_rank_plus_base``). Known
limitations: flat terrain (all heights equal to zero, or too few distinct heights for the order) gives a
rank-deficient design that ``marginal_covariance`` rejects.

Notes
-----
Error term: ``stratified_delay``. Imports: ``lowrank`` only (design import table); the convention text is repeated
from ``lowrank`` for that reason.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy and equinox signatures (docs/decisions/tooling.md)
from __future__ import annotations

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from satobs.core.interfaces import ModelMetadata
from satobs.geometry import conventions
from satobs.noise.lowrank import AbstractNuisanceBasis

__all__ = ["ORDERS", "StratifiedDelay"]

ORDERS: tuple[int, ...] = (1, 2)
_NA = "n/a: scalar line-of-sight field; no projection inside noise models"
_RANK_DROP = "prior_variance=0: rank drop"


def _conventions() -> dict[str, str]:
    out = conventions.standard_conventions(
        reference_point="n/a: unreferenced field; apply obs.reference_point through transform",
        reference_date="n/a: unreferenced field; apply obs.reference_epoch through transform",
    )
    out["los_vector"] = _NA
    out["los_sign"] = "n/a: covariance is invariant under sign conversion (M = +-I gives M C M^T = C)"
    for key in ("look_side", "incidence", "heading"):
        out[key] = _NA
    out["angle_units"] = "n/a: no phase inputs; covariance in squared metres"
    out["vec_order"] = "row-major (epoch, pixel), n = epoch * pixel"
    out["units"] = "m^2 of line-of-sight displacement (prior variance per coefficient)"
    return out


class StratifiedDelay(AbstractNuisanceBasis):
    """Delay linear (order 1) or quadratic (order 2) in pixel height (key ``noise.stratified_delay``).

    Parameters
    ----------
    height
        ``(pixel,)`` heights in metres (static data; no gradient flows to them).
    order
        1 (``h``) or 2 (``h, h^2``); static.
    n_epoch, coupling
        Number of epochs and ``"independent"`` or ``"common"`` coefficients.
    prior_variance
        ``(order,)`` prior variance of each coefficient; required, non-negative.

    Raises
    ------
    ValueError
        On an unknown order, coupling or term, a wrong height shape or prior length, or a negative prior variance.
    """

    height: Float[Array, ...]
    order: int = eqx.field(static=True)
    metadata: ClassVar[ModelMetadata] = ModelMetadata(  # pyright: ignore[reportIncompatibleVariableOverride]
        key="noise.stratified_delay",
        name="Stratified delay (topography nuisance basis)",
        references=(),
        ad_modes=("jvp", "vjp", "hvp"),
        non_smooth=(_RANK_DROP,),
        invariants=(),
        validity={},
        conventions=_conventions(),
    )

    def __init__(
        self,
        height: Float[Array, ...],  # anonymous dims: shape errors are ValueErrors from __check_init__
        *,
        order: int,
        n_epoch: int,
        coupling: str,
        prior_variance: Float[Array, ...],
    ) -> None:
        self.terms = ("stratified_delay",)
        self.n_epoch = n_epoch
        self.coupling = coupling
        self.prior_variance = prior_variance
        self.height = height
        self.order = order

    def __check_init__(self) -> None:
        """Validate the order, the height shape and the prior length."""
        if self.order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}, got {self.order}")
        if jnp.ndim(self.height) != 1:
            raise ValueError(f"height must be 1-D, got shape {jnp.shape(self.height)}")
        if jnp.shape(self.prior_variance) != (self.order,):
            raise ValueError(f"prior_variance must have shape ({self.order},) for order {self.order}")

    def pixel_design(self) -> Float[Array, "pixel order"]:
        """Return the single-epoch design: columns ``h`` and (order 2) ``h^2``."""
        h = jax.lax.stop_gradient(self.height)
        return jnp.stack([h**k for k in range(1, self.order + 1)], axis=1)

    def design(self) -> Float[Array, "n q_total"]:
        """Return the design on ``vec(epoch, pixel)``: block diagonal (independent) or tiled (common)."""
        cols = self.pixel_design()
        if self.coupling == "common":
            return jnp.tile(cols, (self.n_epoch, 1))
        return jnp.kron(jnp.eye(self.n_epoch, dtype=cols.dtype), cols)
