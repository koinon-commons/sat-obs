"""Reader and writer for the satobs GNSS text v1 layout (design phase-02 section 2.7; criterion P02-C03).

Discretization: none; parsing only. AD modes: none (host-side I/O, not differentiable and not traceable).
Layout (project-defined, not a published GNSS product; published formats are deferred to Phase 11): the line
``# satobs-gnss v1``; header lines ``# key: value`` for ``station``, ``frame``, ``units`` (must be ``metres``) and an
optional ``synthetic`` marker; the CSV header ``time_iso,east_m,north_m,up_m,sig_e_m,sig_n_m,sig_u_m`` optionally
followed by ``corr_en,corr_eu,corr_nu``; one row per epoch, strictly increasing in time. The covariance is
``D R D`` with ``D = diag(sigma)`` and ``R`` the correlation matrix. It is never silently diagonal: absent correlation
columns raise ``ProductError`` unless ``independent_components=True`` is passed by name.
Provenance: a ``# synthetic: generated:<hash>`` marker gives SYNTHETIC (marker wins). A file without a marker that the
caller identifies by ``product_name`` and ``product_version`` becomes MEASURED, because the reader cannot prove
authenticity; the tag is never an argument. The ``independent_components`` choice is recorded in the MEASURED source
(basename suffix ``#independent_components``). Epoch times are float64 days since the Unix epoch and need
``jax_enable_x64`` (otherwise ``RuntimeError``). Readers never open a network connection (URL paths are rejected).
Imports: ``core``, ``units``, ``errors``, ``_lazy``, ``_prov``. Known limitations: the writer quantises epochs to one
microsecond (the ISO text resolution) and derives correlations from the covariance, so the covariance round trip is
exact only to round-off.
"""

import math
import os
import pathlib
import re

import jax
import jax.numpy as jnp
import numpy as np

from satobs.core import units
from satobs.core.interfaces import GNSSSeries, ProvenanceTag
from satobs.io import _prov
from satobs.io._lazy import file_sha256, local_path
from satobs.io.errors import ProductError

__all__ = ["read_gnss_series", "write_gnss_series"]

_MAGIC = "# satobs-gnss v1"
_COLUMNS = ("time_iso", "east_m", "north_m", "up_m", "sig_e_m", "sig_n_m", "sig_u_m")
_CORR_COLUMNS = ("corr_en", "corr_eu", "corr_nu")
_REQUIRED_KEYS = ("station", "frame", "units")
_ALLOWED_KEYS = (*_REQUIRED_KEYS, _prov.GNSS_MARKER_KEY)
_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_DIAG_NOTE = "#independent_components"


def _need_x64() -> None:
    if not jax.config.read("jax_enable_x64"):
        raise RuntimeError("GNSS epoch days (about 2e4) need float64: enable jax_enable_x64 before reading")


def _num(token: str, what: str, line_no: int) -> float:
    if _NUMBER.fullmatch(token) is None:
        raise ProductError(f"line {line_no}: {what} {token!r} is not a plain decimal number")
    value = float(token)
    if not math.isfinite(value):
        raise ProductError(f"line {line_no}: {what} {token!r} is not finite")
    return value


def _parse_header(lines: list[str]) -> tuple[dict[str, str], int]:
    if not lines or lines[0].rstrip() != _MAGIC:
        raise ProductError(f"first line must be {_MAGIC!r}")
    header: dict[str, str] = {}
    i = 1
    while i < len(lines) and lines[i].startswith("#"):
        key, sep, value = lines[i][1:].partition(":")
        key, value = key.strip(), value.strip()
        if not sep or key not in _ALLOWED_KEYS:
            raise ProductError(f"line {i + 1}: unknown or malformed header line {lines[i]!r}")
        if key in header:
            raise ProductError(f"line {i + 1}: duplicate header key {key!r}")
        header[key] = value
        i += 1
    missing = [k for k in _REQUIRED_KEYS if k not in header]
    if missing:
        raise ProductError(f"missing header lines: {missing}")
    if header["units"] != "metres":
        raise ProductError(f"header units must be 'metres', got {header['units']!r}; nothing is converted")
    if not header["station"] or not header["frame"]:
        raise ProductError("header station and frame must be non-empty")
    return header, i


def _parse_columns(line: str, line_no: int) -> bool:
    cols = tuple(c.strip() for c in line.split(","))
    if cols[: len(_COLUMNS)] != _COLUMNS:
        raise ProductError(f"line {line_no}: CSV header must start with {','.join(_COLUMNS)}")
    extra = cols[len(_COLUMNS) :]
    if extra == ():
        return False
    if extra != _CORR_COLUMNS:
        raise ProductError(f"line {line_no}: correlation columns must be exactly {','.join(_CORR_COLUMNS)} or absent")
    return True


def read_gnss_series(
    path: str | os.PathLike[str],
    *,
    product_name: str,
    product_version: str,
    independent_components: bool = False,
) -> GNSSSeries:
    """Read a satobs GNSS text v1 file into a ``GNSSSeries`` (times in days, enu in metres, ``cov = D R D``).

    Parameters
    ----------
    path : str or os.PathLike
        Local file; URL schemes raise ``ValueError``.
    product_name, product_version : str
        Caller-supplied identity (required, no defaults). A file WITHOUT a synthetic marker becomes MEASURED with this
        identity: the caller states it is real data and the reader cannot prove it.
    independent_components : bool
        Explicit opt-in to a diagonal covariance when the file has no correlation columns. Passing True while the
        columns are present raises ``ProductError`` (information would be dropped).

    Raises
    ------
    ProductError
        Malformed layout, non-metre units, unsorted times, non-finite or non-decimal fields, invalid sigma or
        correlation, absent correlation columns without the opt-in.
    RuntimeError
        If ``jax_enable_x64`` is off.
    """
    _need_x64()
    src = local_path(path)
    try:
        text = src.read_text(encoding="utf-8")
    except UnicodeDecodeError as err:
        raise ProductError("GNSS text file is not valid UTF-8") from err
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    header, i = _parse_header(lines)
    if i >= len(lines):
        raise ProductError("missing CSV header line")
    has_corr = _parse_columns(lines[i], i + 1)
    if not has_corr and not independent_components:
        raise ProductError(
            "no correlation columns (corr_en,corr_eu,corr_nu): pass independent_components=True to accept a diagonal "
            "covariance explicitly"
        )
    if has_corr and independent_components:
        raise ProductError("independent_components=True conflicts with the correlation columns present in the file")
    n_cols = len(_COLUMNS) + (3 if has_corr else 0)
    rows = lines[i + 1 :]
    if not rows:
        raise ProductError("no data rows")
    times = np.empty(len(rows), dtype=np.float64)
    enu = np.empty((len(rows), 3), dtype=np.float64)
    sigma = np.empty((len(rows), 3), dtype=np.float64)
    corr = np.zeros((len(rows), 3, 3), dtype=np.float64)
    for k, row in enumerate(rows):
        line_no = i + 2 + k
        fields = [f.strip() for f in row.split(",")]
        if len(fields) != n_cols:
            raise ProductError(f"line {line_no}: expected {n_cols} fields, got {len(fields)}")
        try:
            times[k] = units.iso_to_days(fields[0])
        except ValueError as err:
            raise ProductError(f"line {line_no}: unparsable time {fields[0]!r}") from err
        enu[k] = [_num(f, "position", line_no) for f in fields[1:4]]
        sigma[k] = [_num(f, "sigma", line_no) for f in fields[4:7]]
        if not np.all(sigma[k] > 0):
            raise ProductError(f"line {line_no}: sigma must be positive")
        r = np.eye(3)
        if has_corr:
            en, eu, nu = (_num(f, "correlation", line_no) for f in fields[7:10])
            if max(abs(en), abs(eu), abs(nu)) >= 1:
                raise ProductError(f"line {line_no}: correlation magnitudes must be below 1")
            r = np.array([[1.0, en, eu], [en, 1.0, nu], [eu, nu, 1.0]])
            if np.linalg.eigvalsh(r).min() <= 0:
                raise ProductError(f"line {line_no}: correlation matrix is not positive definite")
        corr[k] = r
    if not np.all(np.diff(times) > 0):
        raise ProductError("epochs must be strictly increasing in time")
    cov = (sigma[:, :, None] * corr) * sigma[:, None, :]
    marker = header.get(_prov.GNSS_MARKER_KEY)
    name = src.name + (_DIAG_NOTE if independent_components else "")
    prov = _prov.from_marker_or_measured(
        marker,
        product_name,
        product_version,
        [units.days_to_iso(float(t)) for t in times],
        [(name, file_sha256(src))],
    )
    return GNSSSeries(times=jnp.asarray(times), enu=jnp.asarray(enu), cov=jnp.asarray(cov), provenance=prov)


def _fmt(x: float) -> str:
    return repr(float(x))


def write_gnss_series(path: str | os.PathLike[str], series: GNSSSeries, *, station: str, frame: str) -> None:
    """Write ``series`` in the satobs GNSS text v1 layout (``repr`` of float64; epochs to one microsecond).

    A SYNTHETIC series keeps its marker (its source must be ``generated:<hash>``); a MEASURED series is written
    marker-free (no tag is ever invented); a mixed or reprocessed series raises ``ProductError``.
    """
    _need_x64()
    for what, value in (("station", station), ("frame", frame)):
        if not value or "\n" in value or "\r" in value:
            raise ProductError(f"{what} must be a non-empty single line")
    tags = series.provenance.tags
    lines = [_MAGIC, f"# station: {station}", f"# frame: {frame}", "# units: metres"]
    if tags == (ProvenanceTag.SYNTHETIC,):
        try:
            marker_attrs: dict[str, str] = {}
            _prov.stamp_marker(marker_attrs, series.provenance.source)
        except ValueError as err:
            raise ProductError(str(err)) from err
        lines.append(f"# {_prov.GNSS_MARKER_KEY}: {marker_attrs[_prov.MARKER_NAME]}")
    elif tags != (ProvenanceTag.MEASURED,):
        raise ProductError(f"cannot write provenance tags {[t.value for t in tags]} to GNSS text")
    lines.append(",".join((*_COLUMNS, *_CORR_COLUMNS)))
    times = np.asarray(series.times, dtype=np.float64)
    enu = np.asarray(series.enu, dtype=np.float64)
    cov = np.asarray(series.cov, dtype=np.float64)
    for k in range(len(times)):
        sig = np.sqrt(np.diag(cov[k]))
        r = cov[k] / np.outer(sig, sig)
        fields = [units.days_to_iso(float(times[k])), *map(_fmt, enu[k]), *map(_fmt, sig)]
        fields += [_fmt(r[0, 1]), _fmt(r[0, 2]), _fmt(r[1, 2])]
        lines.append(",".join(fields))
    with pathlib.Path(path).open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
