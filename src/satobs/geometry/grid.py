"""Regular raster grids with pixel-centre registration (design phase-01 D10).

Discretization: none; index arithmetic only. Design order: exact for dyadic origins and spacings (no rounding in
``x0 + (j + 1/2) dx`` or in the division by ``dx``). AD modes: none declared (integer indices, piecewise constant).
Invariants: pixel order is row-major, ``p = i nx + j``; array axis order is (row, col) = (y, x); pixel coordinates are
columns (x, y) = (easting or longitude, northing or latitude) regardless of the EPSG authority axis order.
Known limitations: north-up (unrotated) grids only; the CRS is a label, no projection is performed here.
"""
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import math
import re

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

__all__ = ["RegularGrid", "pad_pixels"]

_EPSG = re.compile(r"EPSG:[0-9]+")


class RegularGrid(eqx.Module):
    """Axis-aligned grid defined by its outer corner ``(x0, y0)`` and signed spacings ``(dx, dy)``.

    Parameters
    ----------
    x0, y0 : float
        Outer-corner (pixel edge) coordinates of pixel (0, 0).
    dx, dy : float
        Signed spacings; ``dy < 0`` for a north-up grid.
    nx, ny : int
        Number of columns and rows.
    crs : str
        Label of the form ``"EPSG:<int>"``.

    Notes
    -----
    (D10) ``x_j = x0 + (j + 1/2) dx`` and ``y_i = y0 + (i + 1/2) dy``. The geotransform is in GDAL order and is
    corner-registered.
    """

    x0: float = eqx.field(static=True)
    y0: float = eqx.field(static=True)
    dx: float = eqx.field(static=True)
    dy: float = eqx.field(static=True)
    nx: int = eqx.field(static=True)
    ny: int = eqx.field(static=True)
    crs: str = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate static configuration."""
        for name in ("x0", "y0", "dx", "dy"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"RegularGrid.{name}={getattr(self, name)!r} is not finite")
        if self.dx == 0 or self.dy == 0:
            raise ValueError(f"RegularGrid spacing must be nonzero, got dx={self.dx}, dy={self.dy}")
        if self.nx < 1 or self.ny < 1:
            raise ValueError(f"RegularGrid needs nx >= 1 and ny >= 1, got nx={self.nx}, ny={self.ny}")
        if _EPSG.fullmatch(self.crs) is None:
            raise ValueError(f"RegularGrid.crs={self.crs!r}; expected 'EPSG:<int>'")

    def centres(self) -> Float[Array, "pixel 2"]:
        """Pixel centres, columns (x, y), flattened row-major (D10)."""
        xs = self.x0 + (jnp.arange(self.nx) + 0.5) * self.dx
        ys = self.y0 + (jnp.arange(self.ny) + 0.5) * self.dy
        x = jnp.tile(xs, self.ny)
        y = jnp.repeat(ys, self.nx)
        return jnp.stack([x, y], axis=-1)

    def row_col(self, xy: Float[Array, "pixel 2"]) -> Int[Array, "pixel 2"]:
        """Integer (row, col) containing each (x, y); values outside the grid are returned unclipped."""
        col = jnp.floor((xy[..., 0] - self.x0) / self.dx)
        row = jnp.floor((xy[..., 1] - self.y0) / self.dy)
        return jnp.stack([row, col], axis=-1).astype(jnp.int_)

    def flat_index(self, row: Int[Array, "*b"], col: Int[Array, "*b"]) -> Int[Array, "*b"]:
        """Row-major flat index ``p = row nx + col``."""
        return row * self.nx + col

    def unflatten(self, values: Float[Array, "*b pixel"]) -> Float[Array, "*b row col"]:
        """Reshape the trailing pixel axis to (row, col) = (ny, nx)."""
        if jnp.ndim(values) < 1 or jnp.shape(values)[-1] != self.nx * self.ny:
            raise ValueError(f"unflatten: trailing pixel axis {jnp.shape(values)}; expected {self.nx * self.ny}")
        return jnp.reshape(values, (*jnp.shape(values)[:-1], self.ny, self.nx))

    def flatten(self, values: Float[Array, "*b row col"]) -> Float[Array, "*b pixel"]:
        """Reshape the trailing (row, col) axes to one row-major pixel axis."""
        if jnp.ndim(values) < 2 or tuple(jnp.shape(values)[-2:]) != (self.ny, self.nx):
            raise ValueError(f"flatten: trailing axes {jnp.shape(values)}; expected (row, col)={(self.ny, self.nx)}")
        return jnp.reshape(values, (*jnp.shape(values)[:-2], self.ny * self.nx))

    def geotransform(self) -> tuple[float, float, float, float, float, float]:
        """GDAL-order corner-registered geotransform ``(x0, dx, 0, y0, 0, dy)``."""
        return (self.x0, self.dx, 0.0, self.y0, 0.0, self.dy)

    @staticmethod
    def from_geotransform(
        gt: tuple[float, float, float, float, float, float], nx: int, ny: int, crs: str
    ) -> RegularGrid:
        """Build from a GDAL geotransform; rotated or skewed transforms raise ValueError."""
        if gt[2] != 0 or gt[4] != 0:
            raise ValueError(f"RegularGrid.from_geotransform: rotation or skew terms {gt[2]}, {gt[4]} must be zero")
        return RegularGrid(x0=gt[0], y0=gt[3], dx=gt[1], dy=gt[5], nx=nx, ny=ny, crs=crs)

    @staticmethod
    def from_centres(xc0: float, yc0: float, dx: float, dy: float, nx: int, ny: int, crs: str) -> RegularGrid:
        """Build from the centre of pixel (0, 0): the corner origin is shifted by half a pixel."""
        return RegularGrid(x0=xc0 - 0.5 * dx, y0=yc0 - 0.5 * dy, dx=dx, dy=dy, nx=nx, ny=ny, crs=crs)


def pad_pixels(points: Float[Array, "k 2"], capacity: int) -> tuple[Float[Array, "pixel 2"], Bool[Array, " pixel"]]:
    """Pad ``k`` points to fixed ``capacity`` with zeros and a validity mask (True = valid).

    Raises
    ------
    OverflowError
        If ``k > capacity``. The check uses static shapes, so it is meaningful outside jit and cheap inside.
    ValueError
        If ``capacity`` is negative.
    """
    k = jnp.shape(points)[0]
    if capacity < 0:
        raise ValueError(f"pad_pixels: capacity={capacity} must be >= 0")
    if k > capacity:
        raise OverflowError(f"pad_pixels: {k} points exceed capacity {capacity}")
    pad = jnp.zeros((capacity - k, 2), dtype=points.dtype)
    return jnp.concatenate([points, pad], axis=0), jnp.arange(capacity) < k
