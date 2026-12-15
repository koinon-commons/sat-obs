"""Unit tests for tests/perf/_meter.py, the fresh-subprocess memory meter (design phase-04 C08; no reference key).

Synthetic allocations only. The controls here are the two directions of the meter's validity: a known 200 MB array must
be caught, a dense n by n materialisation must exceed the ceiling fraction of its own footprint, and a matrix-free
application of the same kernel must stay below it. Increments are integers of bytes; every comparison is a sign
condition on a margin logged through ``assert_positive``.
"""

import sys

import pytest
from sibling import load_sibling

from satobs.testing.tolerances import assert_positive, assert_roundoff

pytestmark = pytest.mark.unit

meter = load_sibling("tests/perf/_meter.py")

MIB = 2**20
SELF_TEST_BYTES = 200 * MIB
HOLD_CAUGHT_S = 0.1  # at least 50 ms (design)
HOLD_SHORT_S = 0.005  # the 5 ms resolution probe (design); its outcome is logged, not asserted
DENSE_N = 4096  # 134 MB float64, the C08 control size
MATRIX_FREE_N = 16384  # ceiling 10 percent of 2.1 GB; compile memory (about 10 MB) is a small part of it


def test_statm_and_maxrss_parsers():
    """The Linux readers parse resident pages of statm and maxrss kilobytes (Linux) or bytes (macOS)."""
    assert meter.statm_resident_bytes("100 25 3 0 0 0 0", 4096) == 25 * 4096
    assert meter.maxrss_bytes(2048, "linux") == 2048 * 1024
    assert meter.maxrss_bytes(2048, "darwin") == 2048


def test_reader_for_macos_raises_not_implemented_naming_limitation():
    """Unsupported platforms (macOS) raise NotImplementedError naming the limitation; there is no skip path."""
    with pytest.raises(NotImplementedError, match="darwin"):
        meter.reader_for("darwin")


def test_reader_reads_this_process():
    """On the supported platforms the reader returns a positive current set and a peak at least the current set."""
    r = meter.reader_for(sys.platform)
    cur, peak = r.current(), r.peak()
    assert_positive([cur, peak - cur + 1], scale=float(cur), label="reader current and peak margin")


@pytest.mark.parametrize(
    ("kw", "increment", "bound_only", "missed"),
    [
        # new lifetime peak: exact; the sampler (80) is within 5 percent of the peak increment (100)? no: missed
        (
            {"baseline": 100, "peak_before": 150, "peak_after": 200, "window_max": 180, "n_samples": 50},
            100,
            False,
            True,
        ),
        # new peak and the sampler agrees: exact, no missed spike
        (
            {"baseline": 100, "peak_before": 150, "peak_after": 200, "window_max": 199, "n_samples": 50},
            100,
            False,
            False,
        ),
        # peak did not move, enough samples: the window value is the increment, exact
        (
            {"baseline": 100, "peak_before": 300, "peak_after": 300, "window_max": 160, "n_samples": 50},
            60,
            False,
            False,
        ),
        # peak did not move and too few samples: only the upper bound peak_before - baseline
        ({"baseline": 100, "peak_before": 300, "peak_after": 300, "window_max": 110, "n_samples": 1}, 200, True, False),
    ],
)
def test_classify_regimes(kw, increment, bound_only, missed):
    """The classifier follows the design: window value, lifetime-peak cross-check, bound_only only without evidence."""
    got = meter.classify(**kw)
    assert (got.increment, got.bound_only, got.missed_spike) == (increment, bound_only, missed)


def test_ceiling_and_slope_helpers():
    """Ceiling is 10 percent of 8 n^2 (80 MB at n = 1e4); log-log slope of a quadratic is 2, of a line 1."""
    assert_roundoff(meter.ceiling_bytes(10_000) - 80e6, scale=80e6, n_ops=4, dtype="float64", label="ceiling at 1e4")
    ns = [2500, 5000, 10000]
    assert_roundoff(
        meter.loglog_slope(ns, [n * n for n in ns]) - 2.0, scale=2.0, n_ops=64, dtype="float64", label="slope 2"
    )
    assert_roundoff(
        meter.loglog_slope(ns, [3.0 * n for n in ns]) - 1.0, scale=1.0, n_ops=64, dtype="float64", label="slope 1"
    )


def _rec(n_bytes, bound_only):
    return meter.MeterRecord("x", "run", 0, 0, 0, 0, n_bytes, bound_only, False, False, 10, 0.1, None)


def test_slope_from_points_uses_exact_sizes_and_fails_when_inconclusive():
    """With fewer than two exact sizes the slope test FAILS with 'meter inconclusive' (no skip, ceiling untouched)."""
    ok = {n: [_rec(n * n, False)] * 3 for n in (2500, 5000, 10000)}
    assert_roundoff(meter.slope_from_points(ok) - 2.0, scale=2.0, n_ops=64, dtype="float64", label="exact slope")
    one = {2500: [_rec(10, True)] * 3, 5000: [_rec(10, True)] * 3, 10000: [_rec(10, False)] * 3}
    with pytest.raises(meter.MeterInconclusive, match="meter inconclusive"):
        meter.slope_from_points(one)
    assert issubclass(meter.MeterInconclusive, AssertionError)


def test_measure_requires_three_fresh_children():
    """Fewer than the design minimum of three repeats raises ValueError before any child starts."""
    with pytest.raises(ValueError, match="at least 3"):
        meter.measure("builtin:alloc_hold", {"nbytes": 1, "hold_s": 0.0}, label="x", repeats=2)


def test_memory_meter_self_test():
    """A fresh child allocates and touches a known 200 MB array for 100 ms; the increment must be at least that size."""
    rec = meter.run_child(
        "builtin:alloc_hold",
        {"nbytes": SELF_TEST_BYTES, "hold_s": HOLD_CAUGHT_S},
        label="self-test 200 MiB held 100 ms",
    )
    assert not rec.bound_only
    assert_positive(
        [rec.increment - SELF_TEST_BYTES + 1], scale=float(SELF_TEST_BYTES), label="self-test increment margin"
    )
    assert rec.second_increment is not None


def test_memory_meter_resolution_short_hold_is_logged():
    """The same allocation held 5 ms: catch or miss is logged as the meter's resolution (observed, not asserted)."""
    rec = meter.run_child(
        "builtin:alloc_hold", {"nbytes": SELF_TEST_BYTES, "hold_s": HOLD_SHORT_S}, label="resolution 200 MiB held 5 ms"
    )
    caught = rec.increment >= SELF_TEST_BYTES
    print(f"meter resolution: 5 ms hold caught={caught}, increment={rec.increment}, samples={rec.n_samples}")
    assert rec.increment >= 0
    assert rec.n_samples >= 1


def test_memory_meter_detects_dense_control():
    """Control: a dense n = 4096 kernel (134 MB) in a fresh child exceeds 10 percent of 8 n^2 (13.4 MB)."""
    rec = meter.run_child("builtin:dense_control", {"n": DENSE_N}, label="dense control n=4096")
    ceiling = meter.ceiling_bytes(DENSE_N)
    assert_positive([rec.increment - ceiling], scale=ceiling, label="dense control margin over ceiling")
    assert_positive(
        [rec.increment - meter.BYTES_PER_FLOAT64 * DENSE_N * DENSE_N + 1],
        scale=float(meter.BYTES_PER_FLOAT64 * DENSE_N * DENSE_N),
        label="dense control holds at least the dense footprint",
    )


def test_memory_meter_matrix_free_control_stays_below_ceiling():
    """Control: the same kernel applied block-wise (never the n by n matrix) stays under the ceiling at n = 16384."""
    rec = meter.run_child("builtin:matrix_free_control", {"n": MATRIX_FREE_N}, label="matrix-free control n=16384")
    ceiling = meter.ceiling_bytes(MATRIX_FREE_N)
    assert_positive([ceiling - rec.increment], scale=ceiling, label="matrix-free control margin under ceiling")


def test_memory_meter_compile_mode_is_reported_separately():
    """mode='compile' measures lower-and-compile alone, with no second run."""
    rec = meter.run_child("builtin:matrix_free_control", {"n": MATRIX_FREE_N}, label="compile only", mode="compile")
    assert rec.mode == "compile" and rec.second_increment is None
    assert rec.increment >= 0
