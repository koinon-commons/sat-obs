"""Sign and convention mapping: the only module that maps a convention name or registry code to a sign.

Conventions (design phase-01 section 1): ENU frame, g is the ground-to-satellite unit vector, look side s = +1 for
"right" and -1 for "left", ``los_sign`` "toward_satellite" gives +g.u and "away_from_satellite" gives -g.u.
Pure functions; no provenance, no reference point or date (they act on arrays or names only).
"""

from jaxtyping import Array, Float

from satobs.core import interfaces

__all__ = [
    "ANGLE_UNITS",
    "FRAME",
    "HEADING",
    "INCIDENCE",
    "LOOK_SIDE",
    "LOOK_SIDES",
    "LOS_SIGN",
    "LOS_SIGNS",
    "LOS_VECTOR",
    "PHASE_CONVENTIONS",
    "REFERENCE_DATE",
    "REFERENCE_POINT",
    "REQUIRED_CONVENTION_KEYS",
    "convert_los_sign",
    "look_side_from_sign",
    "look_side_sign",
    "los_sign_factor",
    "phase_sign",
    "standard_conventions",
]

LOS_SIGNS: tuple[str, ...] = interfaces.LOS_SIGNS
LOOK_SIDES: tuple[str, ...] = ("right", "left")
PHASE_CONVENTIONS: tuple[str, ...] = ("phase_increases_with_range", "phase_decreases_with_range")
REQUIRED_CONVENTION_KEYS: tuple[str, ...] = (
    "frame",
    "los_vector",
    "los_sign",
    "look_side",
    "incidence",
    "heading",
    "angle_units",
    "reference_point",
    "reference_date",
)

FRAME = "east_north_up; components (e, n, u); metres"
LOS_VECTOR = "ground_to_satellite unit vector g = (-s sin(theta) cos(alpha), s sin(theta) sin(alpha), cos(theta))"
LOS_SIGN = "toward_satellite: d = +g.u; away_from_satellite: d = -g.u"
LOOK_SIDE = "right: s=+1, left: s=-1; registry look_side_sign 1.0=right, -1.0=left"
INCIDENCE = "from local vertical at target, [0, pi/2)"
HEADING = "ground-track azimuth of platform velocity, clockwise from north"
ANGLE_UNITS = "radians"
REFERENCE_POINT = "StackSpec.reference_pixel flat index into pixels; -1 = none"
REFERENCE_DATE = "epochs[StackSpec.reference_epoch], days since 1970-01-01T00:00:00Z; -1 = none"

_LOS_SIGN_FACTOR = {"toward_satellite": 1, "away_from_satellite": -1}
_LOOK_SIDE_SIGN = {"right": 1, "left": -1}
_RANGE_SIGN = {"phase_increases_with_range": 1, "phase_decreases_with_range": -1}


def standard_conventions(**overrides: str) -> dict[str, str]:
    """Build the nine-key conventions dict; only reference_point and reference_date may be overridden, as "n/a: ..."."""
    out = {
        "frame": FRAME,
        "los_vector": LOS_VECTOR,
        "los_sign": LOS_SIGN,
        "look_side": LOOK_SIDE,
        "incidence": INCIDENCE,
        "heading": HEADING,
        "angle_units": ANGLE_UNITS,
        "reference_point": REFERENCE_POINT,
        "reference_date": REFERENCE_DATE,
    }
    for key, value in overrides.items():
        if key not in ("reference_point", "reference_date"):
            raise ValueError(f"cannot override convention {key!r}; only reference_point and reference_date")
        if not value.startswith("n/a: "):
            raise ValueError(f"override for {key!r} must start with 'n/a: ', got {value!r}")
        out[key] = value
    return out


def los_sign_factor(los_sign: str) -> int:
    """Return sigma: +1 for "toward_satellite", -1 for "away_from_satellite"."""
    if los_sign not in _LOS_SIGN_FACTOR:
        raise ValueError(f"los_sign={los_sign!r}; expected one of {LOS_SIGNS}")
    return _LOS_SIGN_FACTOR[los_sign]


def look_side_sign(look_side: str) -> int:
    """Return s: +1 for "right", -1 for "left"."""
    if look_side not in _LOOK_SIDE_SIGN:
        raise ValueError(f"look_side={look_side!r}; expected one of {LOOK_SIDES}")
    return _LOOK_SIDE_SIGN[look_side]


def look_side_from_sign(code: float) -> str:
    """Map the registry ``look_side_sign`` code (1.0 or -1.0) to "right" or "left"; any other code raises."""
    for name, s in _LOOK_SIDE_SIGN.items():
        if code == s:
            return name
    raise ValueError(f"look_side_sign code {code!r}; expected 1.0 (right) or -1.0 (left)")


def phase_sign(phase_convention: str, los_sign: str) -> int:
    """Return p in d = p lambda phi / (4 pi) (D5): range-change sign of the convention times that of los_sign.

    Range increase is "away_from_satellite", so p = +1 for (increases, away) and (decreases, toward).
    """
    if phase_convention not in _RANGE_SIGN:
        raise ValueError(f"phase_convention={phase_convention!r}; expected one of {PHASE_CONVENTIONS}")
    return -_RANGE_SIGN[phase_convention] * los_sign_factor(los_sign)


def convert_los_sign(values: Float[Array, "*b"], from_sign: str, to_sign: str) -> Float[Array, "*b"]:
    """Convert LOS values between sign conventions (D4); negation is exact, so a double conversion is bit exact."""
    return values * (los_sign_factor(from_sign) * los_sign_factor(to_sign))
