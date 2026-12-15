"""Hand-written SYNTHETIC GNSS text fixtures in the satobs GNSS text v1 layout (design phase-02 sections 2.7 and 6).

Discretization: none. AD modes: none (host-side I/O fixtures). Provenance: every file carries the header line
``# synthetic: generated:<config_hash>`` through ``satobs.io._prov.stamp_marker``; ``strip_marker_test_only=True``
writes a marker-free file and its reader output never leaves a test. This module writes text only and never
constructs ``Provenance``. Imports: ``satobs.io._prov``. Known limitations: the layout is project-defined, not a
published GNSS product (published formats are deferred to Phase 11).
"""

import os
import pathlib
from collections.abc import Sequence

from satobs.io import _prov

__all__ = ["COLUMNS_CORR", "COLUMNS_SIGMA", "gnss_text", "write_gnss_text"]

COLUMNS_SIGMA = "time_iso,east_m,north_m,up_m,sig_e_m,sig_n_m,sig_u_m"
COLUMNS_CORR = COLUMNS_SIGMA + ",corr_en,corr_eu,corr_nu"


def gnss_text(
    rows: Sequence[Sequence[str]],
    *,
    station: str = "TEST",
    frame: str = "IGS20",
    units: str = "metres",
    marker: str | None = "generated:fixture",
    strip_marker_test_only: bool = False,
    columns: str = COLUMNS_CORR,
) -> str:
    """Assemble a GNSS text v1 file from already-formatted field strings (one sequence per epoch)."""
    attrs: dict[str, str] = {}
    if marker is not None:
        _prov.stamp_marker(attrs, marker, strip_marker_test_only=strip_marker_test_only)
    lines = ["# satobs-gnss v1", f"# station: {station}", f"# frame: {frame}", f"# units: {units}"]
    if attrs:
        lines.append(f"# {_prov.GNSS_MARKER_KEY}: {attrs[_prov.MARKER_NAME]}")
    lines.append(columns)
    lines.extend(",".join(r) for r in rows)
    return "\n".join(lines) + "\n"


def write_gnss_text(path: str | os.PathLike[str], text: str) -> pathlib.Path:
    """Write ``text`` as UTF-8 with Unix newlines and return the path."""
    out = pathlib.Path(path)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return out
