"""Hand-built SYNTHETIC raster fixtures: rasterio GeoTIFFs and satobs raster HDF5 files (design phase-02 2.8).

Discretization: none. AD modes: none (host-side I/O fixtures). Provenance: every file carries the marker
``generated:<config_hash>`` (GeoTIFF tag or HDF5 root attribute ``satobs_synthetic``) through
``satobs.io._prov.stamp_marker``; ``strip_marker_test_only=True`` writes a marker-free file whose reader output never
leaves a test. This module writes files only and never constructs ``Provenance``. Imports: ``satobs.io._prov``,
``h5py``, ``rasterio``, ``numpy``. Known limitations: north-up grids only; the netCDF fixtures are signatures only (the
reader rejects NetCDF).
"""
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false

import os
import pathlib
from collections.abc import Sequence

import h5py
import numpy as np
import rasterio
from rasterio.transform import Affine

from satobs.io import _prov

__all__ = ["write_geotiff", "write_h5_raster", "write_netcdf3_signature", "write_netcdf4_like"]


def write_geotiff(
    path: str | os.PathLike[str],
    values: np.ndarray,
    *,
    geotransform: Sequence[float],
    epsg: int = 32633,
    nodata: float | None = None,
    band_units: str | None = None,
    tag_units: str | None = None,
    marker: str | None = "generated:fixture",
    strip_marker_test_only: bool = False,
    n_bands: int = 1,
) -> pathlib.Path:
    """Write ``values`` (rows, cols) as a GeoTIFF; extra bands repeat ``values`` plus the band index."""
    out = pathlib.Path(path)
    ny, nx = values.shape
    with rasterio.open(
        out,
        "w",
        driver="GTiff",
        height=ny,
        width=nx,
        count=n_bands,
        dtype=values.dtype,
        crs=f"EPSG:{epsg}",
        transform=Affine.from_gdal(*geotransform),
        nodata=nodata,
    ) as dst:
        for b in range(n_bands):
            dst.write((values + b).astype(values.dtype), b + 1)
        tags: dict[str, str] = {}
        if marker is not None:
            _prov.stamp_marker(tags, marker, strip_marker_test_only=strip_marker_test_only)
        if tag_units is not None:
            tags["units"] = tag_units
        if tags:
            dst.update_tags(**tags)
        if band_units is not None:
            dst.units = (band_units,) * n_bands
    return out


def write_h5_raster(
    path: str | os.PathLike[str],
    values: np.ndarray,
    *,
    geotransform: Sequence[float] | None,
    crs: str | None = "EPSG:32633",
    dataset: str = "data",
    nodata: float | None = None,
    units: str | None = None,
    marker: str | None = "generated:fixture",
    strip_marker_test_only: bool = False,
) -> pathlib.Path:
    """Write the satobs raster HDF5 layout v1: a 2-D dataset with ``geotransform``, ``crs`` and optional attributes."""
    out = pathlib.Path(path)
    with h5py.File(out, "w") as f:
        ds = f.create_dataset(dataset, data=values)
        if geotransform is not None:
            ds.attrs["geotransform"] = np.asarray(geotransform, dtype=np.float64)
        if crs is not None:
            ds.attrs["crs"] = crs
        if nodata is not None:
            ds.attrs["nodata"] = np.float64(nodata)
        if units is not None:
            ds.attrs["units"] = units
        if marker is not None:
            attrs: dict[str, str] = {}
            _prov.stamp_marker(attrs, marker, strip_marker_test_only=strip_marker_test_only)
            for k, v in attrs.items():
                f.attrs[k] = v
    return out


def write_netcdf3_signature(path: str | os.PathLike[str]) -> pathlib.Path:
    """Write a file starting with the classic NetCDF magic bytes (a signature only, not a valid dataset)."""
    out = pathlib.Path(path)
    out.write_bytes(b"CDF\x01" + bytes(60))
    return out


def write_netcdf4_like(path: str | os.PathLike[str]) -> pathlib.Path:
    """Write an HDF5 file with the root attribute ``_NCProperties`` that netCDF4 files carry."""
    out = pathlib.Path(path)
    with h5py.File(out, "w") as f:
        f.attrs["_NCProperties"] = "version=2,netcdf=4.9.2,hdf5=1.14.0"
        f.create_dataset("data", data=np.zeros((2, 2)))
    return out
