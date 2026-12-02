"""Unit conversions; the only place unit factors appear (design phase-01 section 2.1).

Displacement is metres, phase is radians, epochs are float days since 1970-01-01T00:00:00Z (UTC).
Phase to line of sight (D5): d = p lambda phi / (4 pi), with p from ``conventions.phase_sign``.
Array functions carry no provenance, reference point or date.
"""

import math
from datetime import UTC, datetime, timedelta

from jaxtyping import Array, Float

from satobs.geometry import conventions
from satobs.testing.provenance import reference

__all__ = [
    "days_to_iso",
    "deg_to_rad",
    "iso_to_days",
    "los_to_phase",
    "m_to_mm",
    "mm_to_m",
    "phase_to_los",
    "rad_to_deg",
    "wavelength_from_frequency",
]

_EPOCH = datetime.fromisoformat("1970-01-01T00:00:00+00:00")
_EPOCH_NEXT_DAY = datetime.fromisoformat("1970-01-02T00:00:00+00:00")


def deg_to_rad(x: Float[Array, "*b"]) -> Float[Array, "*b"]:
    """Degrees to radians."""
    return x * (math.pi / 180)


def rad_to_deg(x: Float[Array, "*b"]) -> Float[Array, "*b"]:
    """Radians to degrees."""
    return x * (180 / math.pi)


def mm_to_m(x: Float[Array, "*b"]) -> Float[Array, "*b"]:
    """Millimetres to metres."""
    return x / 1000


def m_to_mm(x: Float[Array, "*b"]) -> Float[Array, "*b"]:
    """Metres to millimetres."""
    return x * 1000


def wavelength_from_frequency(frequency_hz: float, speed_of_light: float | None = None) -> float:
    """Return c / f in metres; ``speed_of_light=None`` reads ``reference("speed_of_light")`` lazily."""
    c = reference("speed_of_light").value if speed_of_light is None else speed_of_light
    return float(c) / frequency_hz


def phase_to_los(
    phase: Float[Array, "*b"], wavelength: float, *, phase_convention: str, los_sign: str
) -> Float[Array, "*b"]:
    """Interferometric phase (rad) to LOS displacement (m), D5: d = p lambda phi / (4 pi)."""
    p = conventions.phase_sign(phase_convention, los_sign)
    return phase * (p * wavelength / (4 * math.pi))


def los_to_phase(
    d_los: Float[Array, "*b"], wavelength: float, *, phase_convention: str, los_sign: str
) -> Float[Array, "*b"]:
    """LOS displacement (m) to phase (rad), the inverse of ``phase_to_los`` (p = +-1 so 1/p = p)."""
    p = conventions.phase_sign(phase_convention, los_sign)
    return d_los * (p * 4 * math.pi / wavelength)


def iso_to_days(iso: str) -> float:
    """ISO-8601 time to float days since the Unix epoch; a naive time is taken as UTC, an offset is honoured."""
    dt = datetime.fromisoformat(iso)
    dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return (dt - _EPOCH) / (_EPOCH_NEXT_DAY - _EPOCH)


def days_to_iso(days: float) -> str:
    """Float days since the Unix epoch to an ISO-8601 UTC string with a trailing Z (microsecond resolution)."""
    return (_EPOCH + timedelta(days=days)).isoformat().replace("+00:00", "Z")
