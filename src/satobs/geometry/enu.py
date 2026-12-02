"""East-north-up frame rotations and LOS projection of ENU vectors (design phase-01 section 2.4).

Discretization: none. AD modes: jvp, vjp, hvp; all maps are smooth. Claimed invariants: R R^T = I, det R = +1,
projection is linear, ``LosProjection`` (provenance_propagation, projection_linearity). Known limitations: dense
``LosProjection.matrix`` is limited to n_in = 3 * epoch * pixel <= 4096.

Notes
-----
(D2) d_los = sigma (g . d), sigma = ``conventions.los_sign_factor(los_sign)``; g is the ground-to-satellite unit vector,
components (e, n, u). ``enu_rotation`` rows are the east, north and up unit vectors in ECEF.
``LosProjection`` applies D2 per (epoch, pixel); ``matrix(spec) = diag(vec(mask)) @ (I kron G)`` acts on
vec(epoch, pixel, 3) row-major with G[p, c] = sigma g_pc, so covariance transforms as M C M^T (Lohman and Simons 2005,
doi:10.1029/2004GC000841). Output sign convention is ``los_sign``; reference point and date carry over from the input;
provenance is the input object. Masked outputs are exactly 0 and NaN under the mask never reaches outputs or gradients.
"""

# Partially Unknown jax.numpy signatures (docs/decisions/tooling.md):
# pyright: reportUnknownMemberType=false

from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from satobs.core.interfaces import LOS_SIGNS, AbstractGeometry, DisplacementStack, ModelMetadata, StackSpec
from satobs.geometry import conventions
from satobs.obs.provenance import propagate
from satobs.obs.stack import MAX_DENSE, AbstractStackTransform, EnuStack

__all__ = ["LosProjection", "ecef_to_enu", "enu_rotation", "enu_to_ecef", "project_to_los"]

_LOS_PROJECTION_METADATA = ModelMetadata(
    key="obs.los_projection",
    name="Line-of-sight projection of an ENU stack (D2)",
    references=("doi:10.1007/0-306-47633-9", "doi:10.1029/2003GL018827", "doi:10.1029/2004GC000841"),
    ad_modes=("jvp", "vjp", "hvp"),
    non_smooth=(),
    invariants=("projection_linearity", "provenance_propagation"),
    validity={},
    conventions=conventions.standard_conventions(),
)


def _check_dense_size(n: int) -> None:
    if n > MAX_DENSE:
        raise ValueError(f"dense operator size n={n} exceeds {MAX_DENSE}")


def project_to_los(
    d_enu: Float[Array, "*b pixel 3"], g: Float[Array, "pixel 3"], los_sign: str
) -> Float[Array, "*b pixel"]:
    """Project ENU displacements onto the LOS with sign convention ``los_sign`` (D2)."""
    sigma = conventions.los_sign_factor(los_sign)
    dot = jnp.sum(d_enu * g, axis=-1)
    return dot if sigma == 1 else -dot


def enu_rotation(lat: Float[Array, "*b"], lon: Float[Array, "*b"]) -> Float[Array, "*b 3 3"]:
    """Rotation matrix whose rows are the east, north and up unit vectors expressed in ECEF."""
    sl, cl = jnp.sin(lat), jnp.cos(lat)
    so, co = jnp.sin(lon), jnp.cos(lon)
    zero = 0.0 * sl
    east = jnp.stack([-so, co, zero], axis=-1)
    north = jnp.stack([-sl * co, -sl * so, cl], axis=-1)
    up = jnp.stack([cl * co, cl * so, sl], axis=-1)
    return jnp.stack([east, north, up], axis=-2)


def ecef_to_enu(
    xyz: Float[Array, "*b 3"], origin_xyz: Float[Array, "3"], lat0: Float[Array, ""], lon0: Float[Array, ""]
) -> Float[Array, "*b 3"]:
    """ENU components (e, n, u) of ``xyz - origin_xyz`` in the frame at (lat0, lon0)."""
    rot = enu_rotation(lat0, lon0)
    return jnp.sum(rot * (xyz - origin_xyz)[..., None, :], axis=-1)


def enu_to_ecef(
    enu: Float[Array, "*b 3"], origin_xyz: Float[Array, "3"], lat0: Float[Array, ""], lon0: Float[Array, ""]
) -> Float[Array, "*b 3"]:
    """ECEF position of ENU offsets ``enu`` from ``origin_xyz`` (inverse of ``ecef_to_enu``)."""
    rot = enu_rotation(lat0, lon0)
    return jnp.sum(rot * enu[..., :, None], axis=-2) + origin_xyz


class LosProjection(AbstractStackTransform):
    """Project an ENU stack onto the LOS of an injected geometry: d_los = sigma (g . d) (D2)."""

    geometry: AbstractGeometry
    los_sign: str = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the output sign convention."""
        if self.los_sign not in LOS_SIGNS:
            raise ValueError(f"LosProjection.los_sign={self.los_sign!r}; expected one of {LOS_SIGNS}")

    metadata: ClassVar[ModelMetadata] = _LOS_PROJECTION_METADATA  # pyright: ignore[reportIncompatibleVariableOverride]  # CP2 fallback

    def __call__(self, field: EnuStack) -> DisplacementStack:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Return the LOS stack in ``los_sign``; masked entries are exactly 0; provenance is the input object."""
        g = self.geometry.los(field.pixels)
        d = jnp.where(field.mask[..., None], field.values, 0.0)
        los = jnp.where(field.mask, project_to_los(d, g, self.los_sign), 0.0)
        spec = StackSpec(
            pixels=field.pixels,
            epochs=field.epochs,
            mask=field.mask,
            los_sign=self.los_sign,
            reference_pixel=field.reference_pixel,
            reference_epoch=field.reference_epoch,
        )
        return DisplacementStack(values=los, spec=spec, provenance=propagate(field.provenance))

    def matrix(self, spec: StackSpec) -> Float[Array, "n m"]:
        """Return the (epoch*pixel, epoch*pixel*3) map ``diag(vec(mask)) @ (I kron G)``, G = sigma g."""
        ne: int = int(jnp.shape(spec.mask)[0])
        npx: int = int(jnp.shape(spec.mask)[1])
        _check_dense_size(3 * ne * npx)
        sigma = conventions.los_sign_factor(self.los_sign)
        g = sigma * self.geometry.los(spec.pixels)
        dtype = jnp.result_type(spec.pixels)
        eye_e = jnp.eye(ne, dtype=dtype)
        eye_p = jnp.eye(npx, dtype=dtype)
        full = (
            eye_e[:, None, :, None, None] * eye_p[None, :, None, :, None] * g[None, None, None, :, :]
        )  # (a, p, b, q, c) = delta_ab delta_pq G[q, c]
        mat = jnp.reshape(full, (ne * npx, ne * npx * 3))
        return jnp.where(jnp.reshape(spec.mask, (-1, 1)), mat, 0.0)
