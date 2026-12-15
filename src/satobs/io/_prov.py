"""The single site under ``satobs.io`` that constructs ``Provenance`` (design phase-02 sections 2.4 and 6).

Discretization: none. AD modes: none (host-side I/O). Provenance behaviour: the tag is NEVER an argument of a public
io function; readers derive MEASURED or SYNTHETIC from a file marker through ``from_marker_or_measured`` (marker wins).
A marker is the string ``generated:<config_hash>`` stored under ``MARKER_NAME`` (HDF5 root attribute, GeoTIFF tag) or
under ``GNSS_MARKER_KEY`` (GNSS header line ``# synthetic: ...``). No marker means MEASURED, which a reader grants only
after it has checked the product identity (the reader cannot prove authenticity; design section 12). ``restore``
rebuilds stored provenance field by field for ``read_stack`` (no upgrade, no relabelling). No reader produces
``MEASURED_REPROCESSED``. Imports: ``core``, ``units``, ``errors``. Known limitations: ``stamp_marker`` carries a
test-only option that fixture builders use to write a marker-free file; its output never leaves a test.
"""

import re
from collections.abc import Mapping, MutableMapping, Sequence
from typing import Any

from satobs.core import units
from satobs.core.interfaces import Provenance, ProvenanceTag
from satobs.io.errors import ProductError, SpecViolation

__all__ = [
    "GNSS_MARKER_KEY",
    "MARKER_NAME",
    "MARKER_PREFIX",
    "from_marker_or_measured",
    "marker_from_attrs",
    "measured",
    "restore",
    "stamp_marker",
    "synthetic",
]

MARKER_NAME = "satobs_synthetic"
GNSS_MARKER_KEY = "synthetic"
MARKER_PREFIX = "generated:"
_HEX64 = re.compile(r"[0-9a-f]{64}")
_SEPARATORS = ("/", chr(92), ",")  # forward slash, backslash, comma: a basename has none, the source is comma-joined


def _check_marker(marker: str) -> str:
    if not marker.startswith(MARKER_PREFIX) or len(marker) == len(MARKER_PREFIX):
        raise ValueError(f"synthetic marker must be '{MARKER_PREFIX}<config_hash>', got {marker!r}")
    return marker


def _check_file(name: str, digest: str) -> str:
    if not name or any(c in name for c in _SEPARATORS) or "://" in name:
        raise ValueError(f"source file name must be a plain basename, got {name!r}")
    if _HEX64.fullmatch(digest) is None:
        raise ValueError(f"sha256 for {name!r} must be 64 lowercase hex characters")
    return f"{name}@sha256:{digest}"


def measured(product: str, version: str, dates: Sequence[str], files: Sequence[tuple[str, str]]) -> Provenance:
    """MEASURED provenance of a product read from files.

    Parameters
    ----------
    product, version : str
        Non-empty product name and version, as read from the file or supplied by the caller.
    dates : sequence of str
        ISO-8601 UTC acquisition dates of every epoch (``units.days_to_iso``), kept in order.
    files : sequence of (basename, sha256 hex)
        At least one; the source is ``"<basename>@sha256:<hex>"`` comma-joined, never a path, URL or credential.
    """
    if not product or not version:
        raise ValueError("measured provenance needs a non-empty product name and version")
    if not files:
        raise ValueError("measured provenance needs at least one source file")
    for d in dates:
        units.iso_to_days(d)  # raises ValueError on an unparsable date
    source = ",".join(_check_file(n, h) for n, h in files)
    return Provenance(
        tags=(ProvenanceTag.MEASURED,),
        products=(product,),
        versions=(version,),
        dates=tuple(dates),
        source=source,
    )


def synthetic(marker: str) -> Provenance:
    """SYNTHETIC provenance for a file carrying ``marker`` (``generated:<config_hash>``); source is the marker."""
    return Provenance.synthetic(_check_marker(marker))


def from_marker_or_measured(
    marker: str | None,
    product: str,
    version: str,
    dates: Sequence[str],
    files: Sequence[tuple[str, str]],
) -> Provenance:
    """Marker present gives ``synthetic(marker)``, else ``measured(...)``: the only home of the marker-wins rule."""
    if marker is not None:
        return synthetic(marker)
    return measured(product, version, dates, files)


def marker_from_attrs(attrs: Mapping[str, Any]) -> str | None:
    """Read the synthetic marker from an attribute mapping (HDF5 attrs, GeoTIFF tags); ``None`` when absent.

    A present but malformed marker raises ``SpecViolation``: it must never silently become MEASURED.
    """
    if MARKER_NAME not in attrs:
        return None
    raw = attrs[MARKER_NAME]
    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        if not isinstance(text, str):
            raise TypeError(type(text).__name__)
        return _check_marker(text)
    except (TypeError, ValueError) as err:  # UnicodeDecodeError is a ValueError
        raise SpecViolation(f"malformed {MARKER_NAME} marker: {err}") from err


def stamp_marker(attrs: MutableMapping[str, str], marker: str, *, strip_marker_test_only: bool = False) -> None:
    """Write the marker into ``attrs`` (fixture builders). ``strip_marker_test_only=True`` writes nothing: TEST ONLY."""
    _check_marker(marker)
    if not strip_marker_test_only:
        attrs[MARKER_NAME] = marker


def restore(
    tag_names: Sequence[str],
    products: Sequence[str],
    versions: Sequence[str],
    dates: Sequence[str],
    source: str,
) -> Provenance:
    """Rebuild stored provenance exactly; tag strings map through ``ProvenanceTag`` (unknown: ProductError)."""
    try:
        tags = tuple(ProvenanceTag(t) for t in tag_names)
    except ValueError as err:
        raise ProductError(f"unknown provenance tag in stored data: {err}") from err
    return Provenance(tags=tags, products=tuple(products), versions=tuple(versions), dates=tuple(dates), source=source)
