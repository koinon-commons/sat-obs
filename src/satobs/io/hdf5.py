"""satobs HDF5 storage: lossless ``write_stack`` and ``read_stack`` of a ``DisplacementStack`` (design phase-02 2.10).

Discretization: none (storage only). AD modes: none (host-side I/O). Layout version ``LAYOUT_VERSION``: root
attributes ``satobs_layout``, ``satobs_kind``, ``has_coherence``, ``has_grid``; datasets ``/values``, ``/coherence``
(optional), ``/spec/{pixels,epochs,mask}``; groups ``/spec`` (attributes ``los_sign``, ``reference_pixel``,
``reference_epoch``), ``/provenance`` (attribute ``source``; variable-length string datasets ``tags``, ``products``,
``versions``, ``dates``), ``/conventions`` (nine string attributes), ``/grid`` (optional) and ``/info`` (free string
attributes). Dataset dtypes equal the in-memory dtypes (a float32 stack and a float32 ``epochs`` stay float32); NaN,
infinities, signed zeros and NaN payloads are stored as they are, so arrays round trip bitwise. Provenance: the tag is
never an argument. The reader restores stored provenance through ``_prov.restore`` exactly (no upgrade, no
relabelling); a pure SYNTHETIC stack also carries the root marker written by ``_prov.stamp_marker``, and a marker on a
file whose stored tags lack SYNTHETIC raises. ``write_*`` refuses a ``test-label:`` source (test-only labels never
reach an artifact). Readers open local paths or binary file objects only (``_lazy.local_path``). Imports: ``core``,
``geometry``, ``errors``, ``_lazy``, ``_prov``. Known limitations: strings with NUL characters or lone surrogates
raise ``ValueError`` at write; no filter or chunking.
"""

import io
import os
from collections.abc import Mapping, Sequence
from typing import Any

import equinox as eqx
import h5py
import jax.numpy as jnp
import numpy as np

from satobs.core.interfaces import DisplacementStack, GNSSSeries, Provenance, ProvenanceTag, StackSpec
from satobs.geometry import conventions as _conventions
from satobs.geometry.grid import RegularGrid
from satobs.io import _prov
from satobs.io._lazy import local_path
from satobs.io.errors import ProductError, SpecViolation, UnsupportedProductVersion

__all__ = ["LAYOUT_VERSION", "StoredStack", "read_gnss_hdf5", "read_stack", "write_gnss_hdf5", "write_stack"]

LAYOUT_VERSION: str = "1"
_KIND_STACK = "DisplacementStack"
_KIND_GNSS = "GNSSSeries"
_TEST_LABEL = "test-label:"
_PROV_FIELDS = ("tags", "products", "versions", "dates")

PathOrFile = str | os.PathLike[str] | io.IOBase


class StoredStack(eqx.Module):
    """A stack read from a satobs HDF5 file with its conventions, optional grid and free-form info."""

    stack: DisplacementStack
    conventions: dict[str, str] = eqx.field(static=True)
    grid: RegularGrid | None = eqx.field(static=True)
    info: dict[str, str] = eqx.field(static=True)


# --------------------------------------------------------------------------- writing


def _s(value: Any, what: str) -> str:
    """Return ``value`` if it is a string HDF5 variable-length strings round trip; else raise ``ValueError``."""
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a str, got {type(value).__name__}")
    if "\x00" in value:
        raise ValueError(f"{what} contains a NUL character, which HDF5 strings do not round trip")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as err:
        raise ValueError(f"{what} contains a lone surrogate, which HDF5 strings do not round trip") from err
    return value


def _str_dataset(group: h5py.Group, name: str, items: Sequence[str]) -> None:
    clean = [_s(x, f"provenance.{name}[{i}]") for i, x in enumerate(items)]
    dt = h5py.string_dtype()
    if clean:
        group.create_dataset(name, data=np.array(clean, dtype=object), dtype=dt)
    else:
        group.create_dataset(name, shape=(0,), dtype=dt)


def _write_provenance(h: h5py.File, prov: Provenance) -> None:
    source = _s(prov.source, "provenance.source")
    if _TEST_LABEL in source:
        raise ValueError(f"refusing to write a {_TEST_LABEL!r} provenance: test-only labels never reach an artifact")
    g = h.create_group("provenance")
    g.attrs["source"] = source
    for name, items in zip(
        _PROV_FIELDS, ([t.value for t in prov.tags], prov.products, prov.versions, prov.dates), strict=True
    ):
        _str_dataset(g, name, items)
    if prov.tags == (ProvenanceTag.SYNTHETIC,) and source.startswith(_prov.MARKER_PREFIX):
        stamp: dict[str, str] = {}
        _prov.stamp_marker(stamp, source)  # h5py attrs are not a runtime MutableMapping: stamp a dict, then copy
        for k, v in stamp.items():
            h.attrs[k] = v


def _write_strings(h: h5py.File, name: str, mapping: Mapping[str, str]) -> None:
    g = h.create_group(name)
    for k, v in mapping.items():
        g.attrs[_s(k, f"{name} key")] = _s(v, f"{name}[{k!r}]")


def _open_write(target: PathOrFile) -> h5py.File:
    if isinstance(target, str | os.PathLike):
        return h5py.File(os.fspath(target), "w")
    return h5py.File(target, "w")


def write_stack(
    path_or_file: PathOrFile,
    stack: DisplacementStack,
    *,
    conventions: dict[str, str],
    grid: RegularGrid | None = None,
    info: Mapping[str, str] | None = None,
) -> None:
    """Write ``stack`` losslessly to a satobs HDF5 file (path or binary file object).

    Raises
    ------
    ValueError
        A string holds a NUL character or lone surrogate, or the provenance source is a ``test-label:`` label.
    """
    with _open_write(path_or_file) as h:
        h.attrs["satobs_layout"] = LAYOUT_VERSION
        h.attrs["satobs_kind"] = _KIND_STACK
        h.attrs["has_coherence"] = np.bool_(stack.coherence is not None)
        h.attrs["has_grid"] = np.bool_(grid is not None)
        h.create_dataset("values", data=np.asarray(stack.values))
        if stack.coherence is not None:
            h.create_dataset("coherence", data=np.asarray(stack.coherence))
        spec = h.create_group("spec")
        spec.create_dataset("pixels", data=np.asarray(stack.spec.pixels))
        spec.create_dataset("epochs", data=np.asarray(stack.spec.epochs))
        spec.create_dataset("mask", data=np.asarray(stack.spec.mask, dtype=bool))
        spec.attrs["los_sign"] = _s(stack.spec.los_sign, "los_sign")
        spec.attrs["reference_pixel"] = np.int64(stack.spec.reference_pixel)
        spec.attrs["reference_epoch"] = np.int64(stack.spec.reference_epoch)
        _write_provenance(h, stack.provenance)
        _write_strings(h, "conventions", conventions)
        if grid is not None:
            g = h.create_group("grid")
            for k in ("x0", "y0", "dx", "dy"):
                g.attrs[k] = np.float64(getattr(grid, k))
            g.attrs["nx"] = np.int64(grid.nx)
            g.attrs["ny"] = np.int64(grid.ny)
            g.attrs["crs"] = _s(grid.crs, "grid.crs")
        _write_strings(h, "info", info or {})


def write_gnss_hdf5(path_or_file: PathOrFile, series: GNSSSeries) -> None:
    """Write a ``GNSSSeries`` (``/times``, ``/enu``, ``/cov`` and the same ``/provenance`` group) losslessly."""
    with _open_write(path_or_file) as h:
        h.attrs["satobs_layout"] = LAYOUT_VERSION
        h.attrs["satobs_kind"] = _KIND_GNSS
        h.create_dataset("times", data=np.asarray(series.times))
        h.create_dataset("enu", data=np.asarray(series.enu))
        h.create_dataset("cov", data=np.asarray(series.cov))
        _write_provenance(h, series.provenance)


# --------------------------------------------------------------------------- reading


def _open_read(source: Any) -> h5py.File:
    if isinstance(source, str | os.PathLike):
        path = local_path(source)
        if not h5py.is_hdf5(path):
            raise SpecViolation("not an HDF5 file (file signature check failed)")
        return h5py.File(path, "r")
    if hasattr(source, "read") and hasattr(source, "seek"):
        try:
            return h5py.File(source, "r")
        except OSError as err:
            raise SpecViolation("not an HDF5 file object") from err
    return h5py.File(local_path(source), "r")  # raises TypeError for anything else


def _check_header(h: h5py.File, kind: str) -> None:
    if "satobs_layout" not in h.attrs or "satobs_kind" not in h.attrs:
        raise SpecViolation("not a satobs HDF5 file: missing satobs_layout or satobs_kind")
    layout = str(h.attrs["satobs_layout"])
    if layout != LAYOUT_VERSION:
        raise UnsupportedProductVersion(f"satobs layout {layout!r} is not supported (supported: {LAYOUT_VERSION!r})")
    if str(h.attrs["satobs_kind"]) != kind:
        raise SpecViolation(f"file holds a {h.attrs['satobs_kind']!r}, expected {kind!r}")


def _node(h: Any, path: str) -> Any:
    """Return the HDF5 object at ``path`` (untyped: h5py's stubs make every lookup a union)."""
    return h[path]


def _strings(ds: Any) -> list[str]:
    return [str(x) for x in ds.asstr()[()]]


def _array(h: Any, path: str) -> Any:
    return jnp.asarray(_node(h, path)[()])


def _read_provenance(h: h5py.File) -> Provenance:
    g = _node(h, "provenance")
    prov = _prov.restore(
        _strings(g["tags"]),
        _strings(g["products"]),
        _strings(g["versions"]),
        _strings(g["dates"]),
        str(g.attrs["source"]),
    )
    if _prov.marker_from_attrs(h.attrs) is not None and ProvenanceTag.SYNTHETIC not in prov.tags:
        raise SpecViolation("file carries a synthetic marker but its stored provenance is not SYNTHETIC")
    return prov


def _attr_strings(group: Any) -> dict[str, str]:
    return {str(k): str(v) for k, v in group.attrs.items()}


def _read_stack(h: h5py.File, strict_conventions: bool) -> StoredStack:
    _check_header(h, _KIND_STACK)
    spec_g = _node(h, "spec")
    spec = StackSpec(
        pixels=_array(h, "spec/pixels"),
        epochs=_array(h, "spec/epochs"),
        mask=jnp.asarray(np.asarray(spec_g["mask"][()], dtype=bool)),
        los_sign=str(spec_g.attrs["los_sign"]),
        reference_pixel=int(spec_g.attrs["reference_pixel"]),
        reference_epoch=int(spec_g.attrs["reference_epoch"]),
    )
    coherence = _array(h, "coherence") if bool(h.attrs["has_coherence"]) else None
    stack = DisplacementStack(
        values=_array(h, "values"), spec=spec, provenance=_read_provenance(h), coherence=coherence
    )
    conv = _attr_strings(_node(h, "conventions")) if "conventions" in h else {}
    if strict_conventions:
        missing = sorted(set(_conventions.standard_conventions()) - set(conv))
        if missing:
            raise SpecViolation(f"stored conventions are missing keys {missing}")
    grid = None
    if bool(h.attrs["has_grid"]):
        a = _node(h, "grid").attrs
        grid = RegularGrid(
            x0=float(a["x0"]),
            y0=float(a["y0"]),
            dx=float(a["dx"]),
            dy=float(a["dy"]),
            nx=int(a["nx"]),
            ny=int(a["ny"]),
            crs=str(a["crs"]),
        )
    info = _attr_strings(_node(h, "info")) if "info" in h else {}
    return StoredStack(stack=stack, conventions=conv, grid=grid, info=info)


def read_stack(path_or_file: PathOrFile, *, strict_conventions: bool = True) -> StoredStack:
    """Read a satobs HDF5 stack; stored provenance is restored exactly (never upgraded or relabelled).

    Raises
    ------
    UnsupportedProductVersion
        Unknown layout version.
    SpecViolation
        Not an HDF5 or satobs file, wrong kind, missing dataset, inconsistent marker, or (strict) missing conventions.
    ProductError
        Unknown provenance tag in the file.
    """
    with _open_read(path_or_file) as h:
        try:
            return _read_stack(h, strict_conventions)
        except ProductError:
            raise
        except (KeyError, ValueError, TypeError) as err:
            raise SpecViolation(f"malformed satobs stack file: {err}") from err


def read_gnss_hdf5(path_or_file: PathOrFile) -> GNSSSeries:
    """Read a ``GNSSSeries`` written by ``write_gnss_hdf5``; stored provenance restored exactly."""
    with _open_read(path_or_file) as h:
        try:
            _check_header(h, _KIND_GNSS)
            return GNSSSeries(
                times=_array(h, "times"),
                enu=_array(h, "enu"),
                cov=_array(h, "cov"),
                provenance=_read_provenance(h),
            )
        except ProductError:
            raise
        except (KeyError, ValueError, TypeError) as err:
            raise SpecViolation(f"malformed satobs GNSS file: {err}") from err
