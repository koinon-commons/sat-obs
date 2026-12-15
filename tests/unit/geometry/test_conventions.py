"""Unit tests for satobs.geometry.conventions (design 1, 2.2, D4, D5)."""

import jax.numpy as jnp
import pytest

from satobs.core import interfaces
from satobs.geometry import conventions as cv

pytestmark = pytest.mark.unit


def test_constants_and_reexport():
    """LOS_SIGNS is the core tuple object; tuples match the design."""
    assert cv.LOS_SIGNS is interfaces.LOS_SIGNS
    assert cv.LOOK_SIDES == ("right", "left")
    assert cv.PHASE_CONVENTIONS == ("phase_increases_with_range", "phase_decreases_with_range")
    assert len(cv.REQUIRED_CONVENTION_KEYS) == 9 and len(set(cv.REQUIRED_CONVENTION_KEYS)) == 9


def test_standard_conventions():
    """standard_conventions holds the nine keys with the constants; overrides only for reference keys as n/a."""
    d = cv.standard_conventions()
    assert tuple(d) == cv.REQUIRED_CONVENTION_KEYS
    assert d["frame"] == cv.FRAME and d["los_vector"] == cv.LOS_VECTOR and d["los_sign"] == cv.LOS_SIGN
    assert d["look_side"] == cv.LOOK_SIDE and d["incidence"] == cv.INCIDENCE and d["heading"] == cv.HEADING
    assert d["angle_units"] == cv.ANGLE_UNITS and d["reference_point"] == cv.REFERENCE_POINT
    assert d["reference_date"] == cv.REFERENCE_DATE
    o = cv.standard_conventions(reference_point="n/a: pure function")
    assert o["reference_point"] == "n/a: pure function" and o["reference_date"] == cv.REFERENCE_DATE
    with pytest.raises(ValueError, match=r"expected|cannot|must|Invalid"):
        cv.standard_conventions(frame="x")
    with pytest.raises(ValueError, match=r"expected|cannot|must|Invalid"):
        cv.standard_conventions(reference_point="not n/a")


def test_los_sign_factor():
    """toward_satellite is +1 and away_from_satellite is -1 (section 1); a bad name raises."""
    assert cv.los_sign_factor("toward_satellite") == 1 and cv.los_sign_factor("away_from_satellite") == -1
    with pytest.raises(ValueError, match=r"expected|cannot|must|Invalid"):
        cv.los_sign_factor("up")


def test_look_side():
    """Right is +1, left is -1; registry code mapping; other codes raise."""
    assert cv.look_side_sign("right") == 1 and cv.look_side_sign("left") == -1
    assert cv.look_side_from_sign(1.0) == "right" and cv.look_side_from_sign(-1.0) == "left"
    for bad in (0.0, 2.0, float("nan")):
        with pytest.raises(ValueError, match=r"expected|cannot|must|Invalid"):
            cv.look_side_from_sign(bad)
    with pytest.raises(ValueError, match=r"expected|cannot|must|Invalid"):
        cv.look_side_sign("middle")


def test_phase_sign_table():
    """D5 table: phase = +-4 pi/lambda times the range change; range increase is away_from_satellite."""
    table = {
        ("phase_increases_with_range", "away_from_satellite"): 1,
        ("phase_increases_with_range", "toward_satellite"): -1,
        ("phase_decreases_with_range", "away_from_satellite"): -1,
        ("phase_decreases_with_range", "toward_satellite"): 1,
    }
    for (pc, ls), p in table.items():
        assert cv.phase_sign(pc, ls) == p
    with pytest.raises(ValueError, match=r"expected|cannot|must|Invalid"):
        cv.phase_sign("bad", "toward_satellite")
    with pytest.raises(ValueError, match=r"expected|cannot|must|Invalid"):
        cv.phase_sign("phase_increases_with_range", "bad")


def test_convert_los_sign():
    """Conversion flips sign when conventions differ, is identity otherwise; double conversion is bit exact."""
    x = jnp.array([0.1, -2.3, 1e-300, 7.0])
    a, b = cv.LOS_SIGNS
    assert jnp.array_equal(cv.convert_los_sign(x, a, a), x)
    assert jnp.array_equal(cv.convert_los_sign(x, a, b), -x)
    assert jnp.array_equal(cv.convert_los_sign(cv.convert_los_sign(x, a, b), b, a), x)
    assert cv.convert_los_sign(x.astype(jnp.float32), a, b).dtype == jnp.float32
    with pytest.raises(ValueError, match=r"expected|cannot|must|Invalid"):
        cv.convert_los_sign(x, a, "bad")
