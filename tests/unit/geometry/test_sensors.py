"""Unit tests for satobs.geometry.sensors (design 2.7); expected values come from reference()."""

import math

import jax.numpy as jnp
import pytest

from satobs.geometry.sensors import SensorSpec
from satobs.testing.provenance import UnverifiedReference, reference
from satobs.testing.tolerances import assert_roundoff

F64 = "float64"


@pytest.mark.unit
def test_from_reference_sentinel1_fields():
    """S1 spec: frequency and incidence range from the registry (deg to rad)."""
    spec = SensorSpec.from_reference("sentinel1_cband")
    assert spec.name == "sentinel1_cband"
    assert spec.frequency_hz == reference("sentinel1_cband.frequency_hz").value
    lo = float(reference("sentinel1_cband.incidence_min_deg").value)
    assert spec.incidence_range is not None
    assert_roundoff(spec.incidence_range[0] - math.radians(lo), scale=1.0, n_ops=4, dtype=F64, label="s1 lo")


@pytest.mark.unit
def test_from_reference_nisar_no_incidence_range():
    """NISAR has no incidence keys in the registry: incidence_range is None and any incidence is accepted."""
    spec = SensorSpec.from_reference("nisar_lband")
    assert spec.incidence_range is None
    assert float(spec.geometry(jnp.asarray(0.3), jnp.asarray(0.0)).incidence) == 0.3


@pytest.mark.unit
def test_from_reference_unknown_raises():
    """A sensor key absent from the registry propagates UnverifiedReference."""
    with pytest.raises(UnverifiedReference):
        SensorSpec.from_reference("no_such_sensor")


@pytest.mark.unit
def test_wavelength_explicit_and_default():
    """wavelength(c) = c / f for an explicit c, and the default reads speed_of_light."""
    spec = SensorSpec.from_reference("nisar_lband")
    c = float(reference("speed_of_light").value)
    assert_roundoff(spec.wavelength(c) - c / spec.frequency_hz, scale=1.0, n_ops=2, dtype=F64, label="wl explicit")
    assert spec.wavelength() == spec.wavelength(c)


@pytest.mark.unit
def test_geometry_validates_incidence_and_returns_constant():
    """geometry() returns a ConstantGeometry with the spec's look side and raises outside the range."""
    spec = SensorSpec.from_reference("sentinel1_cband")
    assert spec.incidence_range is not None
    mid = sum(spec.incidence_range) / 2
    geo = spec.geometry(jnp.asarray(mid), jnp.asarray(0.5))
    assert geo.look_side == spec.look_side
    with pytest.raises(ValueError, match="incidence"):
        spec.geometry(jnp.asarray(spec.incidence_range[1] + 0.05), jnp.asarray(0.0))
    with pytest.raises(ValueError, match="incidence"):
        spec.geometry(jnp.asarray(spec.incidence_range[0] - 0.05), jnp.asarray(0.0))
