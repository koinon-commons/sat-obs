"""units.seconds_to_days: NumPy float64 seconds to float days (epoch days need x64, about 2e4 days)."""

import datetime as dt

import numpy as np
import pytest

from satobs.core import units
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff


def test_known_values_exact():
    """86400 s is one day, 43200 s half a day, 0 is 0 (all exactly representable)."""
    out = units.seconds_to_days(np.array([0.0, 43200.0, 86400.0, 172800.0]))
    assert out.dtype == np.float64
    assert out.tolist() == [0.0, 0.5, 1.0, 2.0]


def test_scalar_inputs():
    """Python float and np.float64 scalars are accepted and give floats."""
    assert units.seconds_to_days(86400.0) == 1.0
    assert units.seconds_to_days(np.float64(129600.0)) == 1.5


def test_matches_iso_epoch_days():
    """Seconds since the Unix epoch agree with iso_to_days at a 2020 date."""
    iso = "2020-06-15T12:34:56+00:00"
    secs = dt.datetime.fromisoformat(iso).timestamp()
    assert units.seconds_to_days(np.float64(secs)) == pytest.approx(units.iso_to_days(iso), abs=1e-9)


def test_float64_precision_at_epoch_scale():
    """At about 2e4 days one second is 1.157e-5 d; float64 resolves it (float32 cannot), no days_to_seconds exists."""
    base = 2.0e4 * 86400.0
    secs = base + np.arange(5, dtype=np.float64)
    days = units.seconds_to_days(secs)
    assert days.dtype == np.float64
    step = np.diff(days)
    assert_roundoff(
        float(np.max(np.abs(step - 1.0 / 86400.0))), scale=2.0e4, n_ops=3, dtype="float64", label="epoch_step"
    )
    back = days * 86400.0
    assert_array_roundoff(back, secs, n_ops=4, dtype="float64", label="epoch_roundtrip")


def test_nan_inf_propagate():
    """NaN and +-inf propagate unchanged in kind, no exception."""
    out = units.seconds_to_days(np.array([np.nan, np.inf, -np.inf]))
    assert np.isnan(out[0]) and out[1] == np.inf and out[2] == -np.inf


def test_shape_preserved():
    """Leading batch dimensions are preserved."""
    x = np.zeros((2, 3, 4))
    assert units.seconds_to_days(x).shape == (2, 3, 4)
