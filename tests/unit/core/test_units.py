"""Unit tests for satobs.core.units (design 2.1, D5). Registry key: speed_of_light only in the c test."""

import ast
import pathlib

import jax.numpy as jnp
import numpy as np
import pytest

from satobs.core import units
from satobs.testing.provenance import reference
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit
X = jnp.array([-3.5, 0.0, 1.25, 90.0, 180.0])


def test_angle_conversions():
    """deg->rad->deg round trip, and 180 deg equals pi (definition of the radian)."""
    assert_roundoff(
        float(units.deg_to_rad(jnp.array(180.0))) - np.pi, scale=np.pi, n_ops=2, dtype="float64", label="pi"
    )
    assert_array_roundoff(units.rad_to_deg(units.deg_to_rad(X)), X, n_ops=4, dtype="float64", label="deg_roundtrip")


def test_length_conversions():
    """mm->m divides by 1000; round trip to round-off."""
    assert_array_roundoff(units.mm_to_m(jnp.array([2500.0])), jnp.array([2.5]), n_ops=2, dtype="float64", label="mm")
    assert_array_roundoff(units.m_to_mm(units.mm_to_m(X)), X, n_ops=4, dtype="float64", label="mm_roundtrip")


def test_dtype_preserved():
    """float32 stays float32 and float64 stays float64."""
    for f in (units.deg_to_rad, units.rad_to_deg, units.mm_to_m, units.m_to_mm):
        assert f(jnp.ones(3, jnp.float32)).dtype == jnp.float32
        assert f(jnp.ones(3, jnp.float64)).dtype == jnp.float64


def test_wavelength_from_frequency_uses_registry():
    """Wavelength = c / f with c from reference('speed_of_light'); an explicit c overrides."""
    c = reference("speed_of_light").value
    f = 4.0e9
    assert_roundoff(units.wavelength_from_frequency(f) - c / f, scale=c / f, n_ops=2, dtype="float64", label="lam")
    assert units.wavelength_from_frequency(f, 2.0 * f) == 2.0


@pytest.mark.parametrize(
    ("conv", "ls", "p"),
    [
        ("phase_increases_with_range", "away_from_satellite", 1),
        ("phase_increases_with_range", "toward_satellite", -1),
        ("phase_decreases_with_range", "away_from_satellite", -1),
        ("phase_decreases_with_range", "toward_satellite", 1),
    ],
)
def test_phase_to_los_values_and_roundtrip(conv, ls, p):
    """Phase 2 pi gives p lambda / 2 (D5); los_to_phase inverts phase_to_los."""
    lam = 0.05
    d = units.phase_to_los(jnp.array([2 * np.pi]), lam, phase_convention=conv, los_sign=ls)
    assert_array_roundoff(d, jnp.array([p * lam / 2]), n_ops=4, dtype="float64", label="phase_2pi")
    ph = jnp.linspace(-7.0, 7.0, 9)
    d_all = units.phase_to_los(ph, lam, phase_convention=conv, los_sign=ls)
    back = units.los_to_phase(d_all, lam, phase_convention=conv, los_sign=ls)
    assert_array_roundoff(back, ph, n_ops=6, dtype="float64", label="phase_roundtrip")


def test_phase_invalid_convention_raises():
    """Unknown convention names raise ValueError."""
    with pytest.raises(ValueError, match=r"expected|cannot|must|Invalid"):
        units.phase_to_los(jnp.ones(2), 0.05, phase_convention="bad", los_sign="toward_satellite")
    with pytest.raises(ValueError, match=r"expected|cannot|must|Invalid"):
        units.los_to_phase(jnp.ones(2), 0.05, phase_convention="phase_increases_with_range", los_sign="bad")


def test_iso_days_roundtrip():
    """Epoch zero, known dates, round trip, and Z/offset/naive parsing."""
    assert units.iso_to_days("1970-01-01T00:00:00Z") == 0.0
    assert units.iso_to_days("1970-01-02T00:00:00Z") == 1.0
    assert units.iso_to_days("1970-01-02T01:00:00+01:00") == 1.0
    assert units.iso_to_days("1970-01-02T00:00:00") == 1.0
    for s in ("2024-02-29T12:34:56Z", "1999-12-31T23:59:59Z", "2020-01-01T00:00:00Z"):
        assert units.days_to_iso(units.iso_to_days(s)) == s
    assert units.days_to_iso(0.5) == "1970-01-01T12:00:00Z"


def test_iso_invalid_raises():
    """Garbage ISO strings raise ValueError."""
    with pytest.raises(ValueError, match=r"expected|cannot|must|Invalid"):
        units.iso_to_days("not a date")


def test_unit_literals_only_definitional():
    """units.py contains only the numeric literals 2, 4, 180, 1000 (design 2.1)."""
    tree = ast.parse(pathlib.Path(units.__file__).read_text(encoding="utf-8"))
    nums = {
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool)
    }
    assert nums <= {2, 4, 180, 1000}, nums
