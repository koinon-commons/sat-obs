"""Line-of-sight unit vectors and constant / per-pixel radar geometries (design phase-01 sections 1, 2.3).

Discretization: none; closed forms. Design order: exact. AD modes: jvp, vjp, hvp for the forward maps (smooth); the
inverse is non-smooth at g_u = +-1 and at the heading branch cut +-pi. Claimed invariants: los_unit_norm,
los_sign_roundtrip, projection_linearity. Known limitations: incidence must lie in [0, pi/2).
Metadata is a ClassVar: interfaces.py uses string annotations, so equinox turns a property override of the
AbstractVar into an init field (verified); this is the documented CP2 fallback.

Notes
-----
(D1) g = (-s sin(theta) cos(alpha), s sin(theta) sin(alpha), cos(theta)), ground-to-satellite, east-north-up.
(D3) theta = arccos(g_u), alpha = atan2(s g_n, -s g_e).
Sign convention: g is always ground-to-satellite; no reference point or date (array functions).

References
----------
Hanssen 2001, doi:10.1007/0-306-47633-9; Wright, Parsons and Lu 2004, doi:10.1029/2003GL018827.
"""

import math
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from satobs.core.interfaces import AbstractGeometry, ModelMetadata
from satobs.geometry import conventions

__all__ = ["ConstantGeometry", "PerPixelGeometry", "incidence_heading_from_los", "los_unit_vector", "orbit_direction"]

_REFS = (
    "doi:10.1007/0-306-47633-9",
    "doi:10.1029/2003GL018827",
    "doi:10.1029/2001GL013174",
)
_INVARIANTS = ("los_unit_norm", "los_sign_roundtrip", "projection_linearity")
_AD = ("jvp", "vjp", "hvp")
_META_CONSTANT = ModelMetadata(
    key="geometry.constant",
    name="Constant line-of-sight geometry",
    references=_REFS,
    ad_modes=_AD,
    non_smooth=(),
    invariants=_INVARIANTS,
    validity={"incidence": (0.0, math.pi / 2)},
    conventions=conventions.standard_conventions(
        reference_point="n/a: pure geometry", reference_date="n/a: pure geometry"
    ),
)
_META_PER_PIXEL = ModelMetadata(
    key="geometry.per_pixel",
    name="Per-pixel line-of-sight geometry",
    references=_REFS,
    ad_modes=_AD,
    non_smooth=(),
    invariants=_INVARIANTS,
    validity={"incidence": (0.0, math.pi / 2)},
    conventions=conventions.standard_conventions(
        reference_point="n/a: pure geometry", reference_date="n/a: pure geometry"
    ),
)


def los_unit_vector(incidence: Float[Array, "*b"], heading: Float[Array, "*b"], look_side: str) -> Float[Array, "*b 3"]:
    """Ground-to-satellite unit vector in (e, n, u), D1: (-s sin t cos a, s sin t sin a, cos t).

    Raises ValueError for a look side outside ``conventions.LOOK_SIDES``.
    """
    s = conventions.look_side_sign(look_side)
    sin_t = jnp.sin(incidence)
    return jnp.stack([-s * sin_t * jnp.cos(heading), s * sin_t * jnp.sin(heading), jnp.cos(incidence)], axis=-1)


def incidence_heading_from_los(
    g: Float[Array, "*b 3"], look_side: str
) -> tuple[Float[Array, "*b"], Float[Array, "*b"]]:
    """Invert D1 (D3): theta = arccos(g_u), alpha = atan2(s g_n, -s g_e), alpha in (-pi, pi].

    Non-smooth at g_u = +-1 (heading undefined) and at alpha = +-pi (branch cut).
    """
    s = conventions.look_side_sign(look_side)
    incidence = jnp.arccos(jnp.clip(g[..., 2], -1.0, 1.0))
    heading = jnp.arctan2(s * g[..., 1], -s * g[..., 0])
    return incidence, heading


def orbit_direction(heading: float) -> str:
    """Return "ascending" if cos(heading) > 0 and "descending" if cos(heading) < 0; otherwise raise ValueError.

    cos(heading) exactly 0 is unreachable for a finite float, so a NaN heading is the case that raises.
    """
    c = math.cos(heading)
    if c > 0:
        return "ascending"
    if c < 0:
        return "descending"
    raise ValueError(f"orbit direction undefined: cos(heading)={c!r} for heading={heading!r}")


def _check_side(look_side: str) -> None:
    if look_side not in conventions.LOOK_SIDES:
        raise ValueError(f"look_side={look_side!r}; expected one of {conventions.LOOK_SIDES}")


def _check_incidence(incidence: Array) -> None:
    try:
        ok = bool(jnp.all(jnp.isfinite(incidence) & (incidence >= 0) & (incidence < math.pi / 2)))
    except jax.errors.TracerBoolConversionError:
        return  # traced values cannot be checked; concrete construction is validated
    if not ok:
        raise ValueError(f"incidence must be finite and in [0, pi/2); got {incidence}")


class ConstantGeometry(AbstractGeometry):
    """One incidence and heading for every pixel (scene-centre geometry)."""

    incidence: Float[Array, ""]
    heading: Float[Array, ""]
    look_side: str = eqx.field(static=True)
    metadata: ClassVar[ModelMetadata] = _META_CONSTANT  # pyright: ignore[reportIncompatibleVariableOverride]  # CP2 fallback: a property is rejected (see below)

    def __check_init__(self) -> None:
        """Validate the look side and a concrete incidence."""
        _check_side(self.look_side)
        _check_incidence(self.incidence)

    def los(self, pixels: Float[Array, "pixel 2"]) -> Float[Array, "pixel 3"]:
        """Return the same ground-to-satellite vector g for every pixel."""
        g = los_unit_vector(self.incidence, self.heading, self.look_side)
        return jnp.broadcast_to(g, (pixels.shape[0], 3))


class PerPixelGeometry(AbstractGeometry):
    """Incidence and heading given per pixel."""

    incidence: Float[Array, " pixel"]
    heading: Float[Array, " pixel"]
    look_side: str = eqx.field(static=True)
    metadata: ClassVar[ModelMetadata] = _META_PER_PIXEL  # pyright: ignore[reportIncompatibleVariableOverride]

    def __check_init__(self) -> None:
        """Validate the look side and a concrete incidence."""
        _check_side(self.look_side)
        _check_incidence(self.incidence)

    def los(self, pixels: Float[Array, "pixel 2"]) -> Float[Array, "pixel 3"]:
        """Per-pixel ground-to-satellite vectors; the pixel count must match the geometry."""
        if pixels.shape[0] != self.incidence.shape[0]:
            raise ValueError(f"pixel count {pixels.shape[0]} != geometry pixel count {self.incidence.shape[0]}")
        return los_unit_vector(self.incidence, self.heading, self.look_side)

    @staticmethod
    def from_los_vectors(g: Float[Array, "pixel 3"], look_side: str) -> "PerPixelGeometry":
        """Build from unit LOS vectors through D3 (heading in (-pi, pi])."""
        incidence, heading = incidence_heading_from_los(g, look_side)
        return PerPixelGeometry(incidence, heading, look_side)
