"""Orbital ramp as a low-order polynomial nuisance basis (phase-04 design 3.5; wave 1c).

``OrbitalRamp`` is a rank-q Gaussian nuisance ``A diag(s) A^T`` with ``A`` the polynomial design in pixel coordinates.
It is NOT an operator (the matrix is singular for ``q < n``, so it has no ``solve`` or ``logdet``); it is consumed
through ``satobs.noise.lowrank.marginal_covariance``, whose ``LowRankPlusBase`` carries the Woodbury solve and the
determinant lemma.

Coordinates are normalized per axis: ``u = (x - mean(x)) / halfextent(x)`` with ``halfextent = (max - min) / 2``, so
the pixels span ``[-1, 1]`` on each axis, and the coefficients (and their prior variances ``s``, in m^2) refer to the
normalized coordinates. Shifting or scaling the tile therefore leaves the design and the marginal covariance unchanged.
Columns, in order: order 0 ``1``; order 1 ``1, u, v``; order 2 ``1, u, v, u^2, u v, v^2``; ``q = (order + 1)(order + 2)
/ 2`` coefficients per epoch. With ``coupling == "independent"`` every epoch has its own coefficients (column order
epoch-major ``(epoch, coefficient)``), with ``"common"`` they are shared. Discretization: none. Exact (a polynomial
design). AD modes: jvp, vjp, hvp, declared for the composed map ``prior_variance -> marginal_covariance(base, ramp)``
(``solve``, ``logdet``, ``dense``); the pixel coordinates are static data (``stop_gradient``; a coordinate derivative
is an undeclared mode). Claimed invariants: none (the covariance checks run on ``noise.low_rank_plus_base``). Known
limitations: a tile with no extent along an axis, or an order the pixels cannot identify (for example a quadratic on
two distinct values per axis), gives a rank-deficient design that ``marginal_covariance`` rejects.

Notes
-----
Error term: ``orbital_ramp``. Imports: ``lowrank`` only (design import table); convention text is repeated
from ``lowrank`` for that reason.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy and equinox signatures (docs/decisions/tooling.md)
from __future__ import annotations

from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from satobs.core.interfaces import ModelMetadata
from satobs.geometry import conventions
from satobs.noise.lowrank import AbstractNuisanceBasis

__all__ = ["ORDERS", "OrbitalRamp"]

ORDERS: tuple[int, ...] = (0, 1, 2)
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


def _concrete(x: Any) -> bool:
    return not isinstance(x, jax.core.Tracer)  # pyright: ignore[reportAttributeAccessIssue]


def _n_coefficients(order: int) -> int:
    return (order + 1) * (order + 2) // 2


class OrbitalRamp(AbstractNuisanceBasis):
    """Polynomial ramp nuisance of order 0, 1 or 2 in normalized pixel coordinates (key ``noise.orbital_ramp``).

    Parameters
    ----------
    pixels
        ``(pixel, 2)`` coordinates ``(x, y)`` (static data; no gradient flows to them).
    order
        0 (offset), 1 (planar) or 2 (quadratic); static.
    n_epoch, coupling
        Number of epochs and ``"independent"`` or ``"common"`` coefficients.
    prior_variance
        ``(q,)`` prior variance (m^2) of each coefficient of the normalized polynomial; required, non-negative.

    Raises
    ------
    ValueError
        On an unknown order, coupling or term, a wrong shape or prior length, a negative prior variance, or (concrete
        pixels, order at least 1) a tile with no extent along an axis.
    """

    pixels: Float[Array, ...]
    order: int = eqx.field(static=True)
    metadata: ClassVar[ModelMetadata] = ModelMetadata(  # pyright: ignore[reportIncompatibleVariableOverride]
        key="noise.orbital_ramp",
        name="Orbital ramp (polynomial nuisance basis)",
        references=(),
        ad_modes=("jvp", "vjp", "hvp"),
        non_smooth=(_RANK_DROP,),
        invariants=(),
        validity={},
        conventions=_conventions(),
    )

    def __init__(
        self,
        pixels: Float[Array, ...],  # anonymous dims: shape errors are ValueErrors from __check_init__
        *,
        order: int,
        n_epoch: int,
        coupling: str,
        prior_variance: Float[Array, ...],
    ) -> None:
        self.terms = ("orbital_ramp",)
        self.n_epoch = n_epoch
        self.coupling = coupling
        self.prior_variance = prior_variance
        self.pixels = pixels
        self.order = order

    def __check_init__(self) -> None:
        """Validate the order, the pixel shape, the prior length and (concrete) the tile extent."""
        if self.order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}, got {self.order}")
        shape = jnp.shape(self.pixels)
        if len(shape) != 2 or shape[1] != 2:
            raise ValueError(f"pixels must have shape (pixel, 2), got {shape}")
        q = _n_coefficients(self.order)
        if jnp.shape(self.prior_variance) != (q,):
            raise ValueError(f"prior_variance must have shape ({q},) for order {self.order}")
        if self.order >= 1 and _concrete(self.pixels):
            extent = jnp.max(self.pixels, axis=0) - jnp.min(self.pixels, axis=0)
            if bool(jnp.any(extent <= 0.0)):
                raise ValueError("pixels have no extent along an axis; the normalized ramp is undefined")

    def _normalized(self) -> Float[Array, "pixel 2"]:
        p = jax.lax.stop_gradient(self.pixels)
        if self.order == 0:
            return p
        half = 0.5 * (jnp.max(p, axis=0) - jnp.min(p, axis=0))
        return (p - jnp.mean(p, axis=0)) / half

    def pixel_design(self) -> Float[Array, "pixel q"]:
        """Return the single-epoch design: columns ``1, u, v, u^2, u v, v^2`` up to ``order``."""
        uv = self._normalized()
        u, v = uv[:, 0], uv[:, 1]
        cols = [jnp.ones_like(u), u, v, u * u, u * v, v * v][: _n_coefficients(self.order)]
        return jnp.stack(cols, axis=1)

    def design(self) -> Float[Array, "n q_total"]:
        """Return the design on ``vec(epoch, pixel)``: block diagonal (independent) or tiled (common)."""
        cols = self.pixel_design()
        if self.coupling == "common":
            return jnp.tile(cols, (self.n_epoch, 1))
        return jnp.kron(jnp.eye(self.n_epoch, dtype=cols.dtype), cols)
