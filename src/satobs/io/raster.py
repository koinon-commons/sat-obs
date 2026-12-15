"""Generic raster reader: satobs raster HDF5 layout v1 or GDAL-readable rasters (design phase-02 2.8; P02-C03).

Discretization: none; parsing only. AD modes: none (host-side I/O, not differentiable and not traceable).
Backends are chosen by file signature: (a) satobs raster HDF5 layout v1 through h5py (a 2-D dataset named by the
caller, with dataset attributes ``geotransform`` (GDAL order, corner-registered, design D10), ``crs``
(``"EPSG:<int>"``), optional ``nodata`` and ``units``); (b) any GDAL-readable raster (GeoTIFF and others) through
rasterio, a base dependency. There is no NetCDF backend: a classic NetCDF signature or a netCDF4 file (HDF5 with the
``_NCProperties`` root attribute) raises ``ProductError``.
Conventions: values are returned as float64 (exact for float32 and integers below 2**53; needs ``jax_enable_x64``);
no-data pixels get ``mask=False`` and the value exactly 0; the nodata value comes from the file and is never assumed,
so a non-finite value that the file does not declare as nodata raises ``ProductError``. The nodata value itself is
not stored on ``RasterLayer`` (it has no field; masked pixels are the record). Units are recorded, never guessed: the
caller's ``units``, else the file's stated units, else ``"n/a: product states none"``; a conflict raises
``SpecViolation``.
Provenance: the marker (HDF5 root attribute or GeoTIFF tag ``satobs_synthetic``) gives SYNTHETIC; a file without a
marker that the caller identifies by ``product_name`` and ``product_version`` becomes MEASURED, because the reader
cannot prove authenticity. The tag is never an argument. Readers never open a network connection (URL paths are
rejected). Imports: ``products``, ``geometry.grid``, ``errors``, ``_lazy``, ``_prov``. Known limitations: north-up
grids only (rotation or skew raises ``ProductError``); one band or dataset per call; no resampling.
"""
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false

import os
import pathlib
import re
import warnings
from collections.abc import Mapping
from typing import Any

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning, RasterioError

from satobs.geometry.grid import RegularGrid
from satobs.io import _prov
from satobs.io._lazy import file_sha256, local_path
from satobs.io.errors import ProductError, SpecViolation
from satobs.io.products import RasterLayer

__all__ = ["read_raster"]

_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
_NETCDF3_MAGIC = (b"CDF\x01", b"CDF\x02", b"CDF\x05")
_NO_UNITS = "n/a: product states none"
_EPSG = re.compile(r"EPSG:[0-9]+")


def _text(raw: Any, what: str) -> str:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    if isinstance(raw, np.ndarray) and raw.shape == ():
        raw = raw.item()
    if not isinstance(raw, str):
        raise ProductError(f"{what} must be a string, got {type(raw).__name__}")
    return raw


def _grid(gt: tuple[float, ...], nx: int, ny: int, crs: str) -> RegularGrid:
    if len(gt) != 6:
        raise ProductError(f"geotransform needs 6 values, got {len(gt)}")
    if gt[2] != 0 or gt[4] != 0:
        raise ProductError("rotation or skew terms in the geotransform are not supported (north-up grids only)")
    try:
        return RegularGrid.from_geotransform((gt[0], gt[1], gt[2], gt[3], gt[4], gt[5]), nx, ny, crs)
    except ValueError as err:
        raise ProductError(f"invalid grid: {err}") from err


def _mask_and_zero(values: np.ndarray, nodata: float | None) -> tuple[np.ndarray, np.ndarray]:
    vals = np.asarray(values, dtype=np.float64)
    if nodata is None:
        invalid = np.zeros(vals.shape, dtype=bool)
    elif np.isnan(nodata):
        invalid = np.isnan(vals)
    else:
        invalid = vals == nodata
    if not np.all(np.isfinite(vals[~invalid])):
        raise ProductError("non-finite values that the file does not declare as nodata")
    return np.where(invalid, 0.0, vals), ~invalid


def _units(caller: str | None, stated: str | None) -> str:
    if caller is not None and stated is not None and caller != stated:
        raise SpecViolation(f"caller units {caller!r} conflict with the units {stated!r} stated in the file")
    out = caller if caller is not None else stated
    return _NO_UNITS if out is None else out


_Layer = tuple[np.ndarray, np.ndarray, RegularGrid, str, str | None]  # values, mask, grid, units, marker


def _hdf5_layer(src: pathlib.Path, dataset: str | None, units: str | None) -> _Layer:
    with h5py.File(src, "r") as f:
        if "_NCProperties" in f.attrs:
            raise ProductError("NetCDF4 files are not supported (no NetCDF backend)")
        if dataset is None:
            raise ProductError("the HDF5 layout needs `dataset` (the dataset path) named by the caller")
        node = f.get(dataset)
        if not isinstance(node, h5py.Dataset):
            raise ProductError(f"no dataset {dataset!r} in the file")
        if node.ndim != 2:
            raise ProductError(f"dataset {dataset!r} is {node.ndim}-D; expected 2-D (row, col)")
        attrs: Mapping[str, Any] = dict(node.attrs)
        for need in ("geotransform", "crs"):
            if need not in attrs:
                raise ProductError(f"dataset {dataset!r} lacks the required attribute {need!r}")
        crs = _text(attrs["crs"], "crs")
        if _EPSG.fullmatch(crs) is None:
            raise ProductError(f"crs attribute {crs!r}; expected 'EPSG:<int>'")
        ny, nx = node.shape
        gt = tuple(float(x) for x in np.asarray(attrs["geotransform"], dtype=np.float64).ravel())
        grid = _grid(gt, nx, ny, crs)
        nodata = float(attrs["nodata"]) if "nodata" in attrs else None
        stated = _text(attrs["units"], "units") if "units" in attrs else None
        values, mask = _mask_and_zero(node[()], nodata)
        marker = _prov.marker_from_attrs(dict(f.attrs))
    return values, mask, grid, _units(units, stated), marker


def _gdal_layer(src: pathlib.Path, band: int, units: str | None) -> _Layer:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", NotGeoreferencedWarning)
            ds = rasterio.open(src)
    except (RasterioError, NotGeoreferencedWarning) as err:
        raise ProductError(f"not a georeferenced GDAL raster: {err}") from err
    with ds:
        if not 1 <= band <= ds.count:
            raise ProductError(f"band {band} not in 1..{ds.count}")
        if ds.crs is None or ds.crs.to_epsg() is None:
            raise ProductError("the raster has no EPSG CRS")
        crs = f"EPSG:{ds.crs.to_epsg()}"
        grid = _grid(tuple(ds.transform.to_gdal()), ds.width, ds.height, crs)
        values, mask = _mask_and_zero(ds.read(band), ds.nodata)
        stated = ds.units[band - 1] or ds.tags().get("units")
        marker = _prov.marker_from_attrs(ds.tags())
    return values, mask, grid, _units(units, stated), marker


def read_raster(
    path: str | os.PathLike[str],
    *,
    product_name: str,
    product_version: str,
    dataset: str | None = None,
    band: int = 1,
    units: str | None = None,
) -> RasterLayer:
    """Read one raster layer into a ``RasterLayer`` (float64 values, boolean mask, corner-registered grid).

    Parameters
    ----------
    path : str or os.PathLike
        Local file; URL schemes raise ``ValueError``. The backend follows the file signature.
    product_name, product_version : str
        Caller-supplied identity (required, no defaults). A file WITHOUT the synthetic marker becomes MEASURED with
        this identity: the caller states it is real data and the reader cannot prove it.
    dataset : str, optional
        Dataset path inside a satobs raster HDF5 file (required for that backend, ignored by rasterio).
    band : int
        1-based rasterio band (ignored by the HDF5 backend).
    units : str, optional
        Units recorded on the layer; never guessed. A different unit stated by the file raises ``SpecViolation``.

    Raises
    ------
    ProductError
        NetCDF input, missing dataset or attributes, rotated grid, undeclared non-finite values, bad band.
    RuntimeError
        If ``jax_enable_x64`` is off.
    """
    if not jax.config.read("jax_enable_x64"):
        raise RuntimeError("raster values are returned as float64: enable jax_enable_x64 before reading")
    src = local_path(path)
    with src.open("rb") as fh:
        head = fh.read(8)
    if head[:4] in _NETCDF3_MAGIC:
        raise ProductError("NetCDF files are not supported (no NetCDF backend)")
    if head == _HDF5_MAGIC:
        values, mask, grid, unit, marker = _hdf5_layer(src, dataset, units)
    else:
        values, mask, grid, unit, marker = _gdal_layer(src, band, units)
    prov = _prov.from_marker_or_measured(marker, product_name, product_version, (), [(src.name, file_sha256(src))])
    return RasterLayer(values=jnp.asarray(values), mask=jnp.asarray(mask), grid=grid, provenance=prov, units=unit)
