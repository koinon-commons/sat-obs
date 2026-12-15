"""Data classes returned by the product readers (design phase-02 section 2.4). No I/O, no reference lookups.

Discretization: none. AD modes: none (host-side containers; the arrays are ordinary pytree leaves, the rest is static).
Conventions carried: displacement in metres, ``los_sign`` in ``LOS_SIGNS`` (stored in ``StackSpec``), pixels (x, y) in
the grid CRS with row-major flattening ``p = i nx + j`` (D10), masks True for valid, epochs in float days since
1970-01-01T00:00:00Z. Reference point and date: ``StackSpec.reference_pixel`` (``-1`` when the product states none) and
``StackSpec.reference_epoch`` (the prepended zero epoch; ``ProductInfo.added_reference_epoch`` records its ISO time).
The ``conventions`` dict holds only the nine standard keys, with the optional ``"n/a: "`` overrides. Provenance:
``ProductStack`` uses its stack's; ``StaticLayers`` and ``RasterLayer`` carry their own, all built through
``satobs.io._prov``. Imports: ``core``, ``geometry.grid``, ``geometry.los``. Known limitations: the number of stack
pixels must equal ``grid.nx * grid.ny`` (no cropping); ``ProductInfo.attrs`` is hashed by sorted items so that the
class can sit in a static field.
"""

import dataclasses
import re
from typing import Any

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from satobs.core.interfaces import LOS_SIGNS, DisplacementStack, Provenance
from satobs.geometry import conventions
from satobs.geometry.grid import RegularGrid
from satobs.geometry.los import PerPixelGeometry

__all__ = ["ProductInfo", "ProductStack", "RasterLayer", "StaticLayers"]

_HEX64 = re.compile(r"[0-9a-f]{64}")
_SEPARATORS = ("/", chr(92))


@dataclasses.dataclass(frozen=True)
class ProductInfo:
    """Facts about the source product files (no arrays; never contains a path, URL or credential)."""

    product_name: str
    product_version: str
    native_los_sign: str  # member of LOS_SIGNS: the sign convention of the stored values
    native_unit: str
    native_dtype: str
    file_sha256: tuple[str, ...]  # one per source file, in epoch order
    source_files: tuple[str, ...]  # basenames only
    added_reference_epoch: str | None  # ISO time of the prepended zero epoch, else None
    attrs: dict[str, str] = dataclasses.field(default_factory=dict)  # selected raw attributes, strings

    def __post_init__(self) -> None:
        """Validate the sign, the hash and file lists and their alignment."""
        if self.native_los_sign not in LOS_SIGNS:
            raise ValueError(f"ProductInfo.native_los_sign={self.native_los_sign!r}; expected one of {LOS_SIGNS}")
        if len(self.file_sha256) != len(self.source_files):
            raise ValueError("ProductInfo needs one file_sha256 per source file")
        for h in self.file_sha256:
            if _HEX64.fullmatch(h) is None:
                raise ValueError(f"ProductInfo.file_sha256 entry {h!r} is not 64 lowercase hex characters (sha256)")
        for name in self.source_files:
            if not name or any(c in name for c in _SEPARATORS) or "://" in name:
                raise ValueError(f"ProductInfo.source_files entry {name!r} must be a basename")

    def __hash__(self) -> int:
        """Hash by value, with ``attrs`` as sorted items (a dict field would make the class unhashable)."""
        parts: list[Any] = [getattr(self, f.name) for f in dataclasses.fields(self) if f.name != "attrs"]
        return hash((*parts, tuple(sorted(self.attrs.items()))))


class _FrozenStrMap(dict[str, str]):
    """Hashable str-to-str mapping for static pytree fields (compared and hashed by sorted items)."""

    def __hash__(self) -> int:  # pyright: ignore[reportIncompatibleVariableOverride]
        return hash(tuple(sorted(self.items())))


def _check_pixels(name: str, shape: tuple[int, ...], grid: RegularGrid) -> None:
    want = grid.nx * grid.ny
    if shape[-1] != want:
        raise ValueError(f"{name} has {shape[-1]} pixels; the grid has nx*ny = {want}")


def _check_conventions(conv: dict[str, str]) -> None:
    want = set(conventions.standard_conventions())
    if set(conv) != want:
        raise ValueError(f"conventions keys {sorted(conv)}; expected exactly the standard {sorted(want)}")


class ProductStack(eqx.Module):
    """A displacement stack read from product files, with its grid, source facts and conventions."""

    stack: DisplacementStack
    grid: RegularGrid = eqx.field(static=True)
    info: ProductInfo = eqx.field(static=True)
    conventions: dict[str, str] = eqx.field(static=True)

    def __post_init__(self) -> None:
        """Make the conventions dict hashable so the module can cross ``jax.jit``."""
        object.__setattr__(self, "conventions", _FrozenStrMap(self.conventions))

    def __check_init__(self) -> None:
        """Validate that the stack has one pixel per grid cell and the standard conventions keys."""
        _check_pixels("ProductStack.stack", tuple(jnp.shape(self.stack.spec.pixels)[:1]), self.grid)
        _check_conventions(self.conventions)


class StaticLayers(eqx.Module):
    """Static layers: per-pixel geometry, DEM, layover-shadow codes, a validity mask and the grid."""

    geometry: PerPixelGeometry
    dem: Float[Array, " pixel"]  # metres as stored (the unit is a text fact, recorded in info.attrs)
    layover_shadow: Int[Array, " pixel"]  # class codes as stored; the fill code is masked
    grid: RegularGrid = eqx.field(static=True)
    mask: Bool[Array, " pixel"]  # False where a layer holds a fill value or the LOS vector is non-finite
    info: ProductInfo = eqx.field(static=True)
    provenance: Provenance = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate that every per-pixel layer has nx*ny entries."""
        for name in ("dem", "layover_shadow", "mask"):
            _check_pixels(f"StaticLayers.{name}", tuple(jnp.shape(getattr(self, name))), self.grid)
        _check_pixels("StaticLayers.geometry", tuple(jnp.shape(self.geometry.incidence)), self.grid)


class RasterLayer(eqx.Module):
    """A single 2-D raster layer on a grid; ``values`` and ``mask`` are (row, col) = (ny, nx), mask True for valid."""

    values: Float[Array, "row col"]
    mask: Bool[Array, "row col"]
    grid: RegularGrid = eqx.field(static=True)
    provenance: Provenance = eqx.field(static=True)
    units: str = eqx.field(static=True)  # as stated by the file or the caller, never guessed

    def __check_init__(self) -> None:
        """Validate the (row, col) shapes against the grid and the boolean mask."""
        want = (self.grid.ny, self.grid.nx)
        for name in ("values", "mask"):
            if tuple(jnp.shape(getattr(self, name))) != want:
                raise ValueError(
                    f"RasterLayer.{name} shape {jnp.shape(getattr(self, name))}; expected (row, col)={want}"
                )
        if jnp.asarray(self.mask).dtype != jnp.bool_:
            raise ValueError(f"RasterLayer.mask must be boolean, got {jnp.asarray(self.mask).dtype}")
