"""Fresh-subprocess memory meter (design phase-04 section 7, C08, "Memory meter (normative)"). Stdlib only.

One FRESH CHILD PROCESS per measured run, so the lifetime high-water mark of an earlier operation cannot mask or inflate
another. This file is both the library (imported by tests through ``tests/harness/sibling.load_sibling``) and the child
program (``python _meter.py <spec-json>``). It defines no fixtures and no ``pytestmark``.

Child protocol: (1) import, call the factory ``path:function`` or ``builtin:name`` with ``params``, which returns
``(operation, args)``; force the args with ``block_until_ready`` and read every buffer; (2) ``gc.collect()``, read
BASELINE_CURRENT (current working set) and PEAK_BEFORE (lifetime high-water mark), on Linux reset the peak counter by
writing ``5`` to ``/proc/self/clear_refs``; (3) call the operation once, cold (compile counted), ``block_until_ready``,
while a sampler thread polls the current working set every ``SAMPLE_INTERVAL_S``; (4) read PEAK_AFTER; (5) report. The
primary increment is the WINDOW maximum of the sampler minus BASELINE_CURRENT (exact). The lifetime peak is the
cross-check: if PEAK_AFTER > PEAK_BEFORE it is exact too and a sampler value more than ``MISSED_SPIKE_FRACTION``
below it is flagged ``missed_spike``. With too few samples and no new peak the increment is only the upper bound
PEAK_BEFORE - BASELINE and ``bound_only`` is True. The child runs the operation a second time and reports that
increment (pool retention diagnostic). ``mode="compile"`` measures ``jax.jit(f).lower(*args).compile()`` alone.

Platforms: Windows ``GetProcessMemoryInfo`` through ``ctypes`` (WorkingSetSize, PeakWorkingSetSize); Linux current RSS
from ``/proc/self/statm`` and ``resource.getrusage`` maxrss; macOS raises ``NotImplementedError``.
``tracemalloc`` is not used (XLA allocations are invisible to it).
"""

from __future__ import annotations

import dataclasses
import gc
import importlib.util
import json
import math
import os
import pathlib
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

SAMPLE_INTERVAL_S = 0.002
"""Sampler period (design: every 2 ms)."""

MISSED_SPIKE_FRACTION = 0.05
"""A sampler increment more than this fraction below an exact lifetime-peak increment is logged as a missed spike."""

MIN_WINDOW_SAMPLES = 3
"""Fewer in-window samples than this and without a new lifetime peak the increment is only an upper bound."""

MIN_REPEATS = 3
"""Fresh children per (operator, operation, n) point (at least 3; median for the slope, maximum for the ceiling)."""

CEILING_FRACTION = 0.10
"""Cold increment ceiling as a fraction of the dense footprint 8 n^2 bytes (stated before measuring; never raised)."""

SLOPE_LIMIT = 1.5
"""Log-log slope limit of the median increment against n (dense is 2)."""

BYTES_PER_FLOAT64 = 8
PAGE_BYTES_FALLBACK = 4096
CONTROL_RANGE_SPACINGS = 2.5
"""Range of the exponential kernel of the built-in controls, in lattice spacings (the C08 SLQ setup)."""
CONTROL_BLOCK_ROWS = 16
"""Row block of the matrix-free control (16 n 8 bytes = 2 MB per temporary at n = 16384)."""

METER_INCONCLUSIVE = "meter inconclusive"
"""Message of ``MeterInconclusive``: the slope test FAILS with it (never skipped; the ceiling is not raised)."""

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


class MeterInconclusive(AssertionError):
    """Fewer than two exact increments at the large sizes: the slope cannot be judged (reported as a finding)."""


# ------------------------------------------------------------------------------------------------ readers


def statm_resident_bytes(text: str, page_size: int) -> int:
    """Return the resident set (second field of ``/proc/self/statm``, in pages) in bytes."""
    return int(text.split()[1]) * page_size


def maxrss_bytes(ru_maxrss: int, platform: str) -> int:
    """Return ``resource.getrusage`` maxrss in bytes (Linux reports kilobytes, macOS bytes)."""
    return int(ru_maxrss) * (1 if platform == "darwin" else 1024)


class _Reader:
    """Current and peak working set of this process in bytes."""

    def current(self) -> int:
        raise NotImplementedError

    def peak(self) -> int:
        raise NotImplementedError

    def reset_peak(self) -> bool:
        return False


class _WindowsReader(_Reader):
    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = (
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            )

        self._counters = Counters
        self._ctypes = ctypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._get_info = kernel32.K32GetProcessMemoryInfo
        self._get_info.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        self._get_info.restype = wintypes.BOOL
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        self._handle = kernel32.GetCurrentProcess()

    def _read(self) -> Any:
        c = self._counters()
        c.cb = self._ctypes.sizeof(c)
        if not self._get_info(self._handle, self._ctypes.byref(c), c.cb):
            raise OSError(self._ctypes.get_last_error(), "GetProcessMemoryInfo failed")
        return c

    def current(self) -> int:
        return int(self._read().WorkingSetSize)

    def peak(self) -> int:
        return int(self._read().PeakWorkingSetSize)


class _LinuxReader(_Reader):
    def __init__(self) -> None:
        import resource

        self._resource = resource
        self._page = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else PAGE_BYTES_FALLBACK

    def current(self) -> int:
        with open("/proc/self/statm") as fh:
            return statm_resident_bytes(fh.read(), self._page)

    def peak(self) -> int:
        return maxrss_bytes(self._resource.getrusage(self._resource.RUSAGE_SELF).ru_maxrss, "linux")

    def reset_peak(self) -> bool:
        try:
            with open("/proc/self/clear_refs", "w") as fh:
                fh.write("5")
        except OSError:
            return False
        return True


def reader_for(platform: str) -> _Reader:
    """Return the reader of ``platform`` (``sys.platform``); macOS raises ``NotImplementedError`` (no skip)."""
    if platform.startswith("win"):
        return _WindowsReader()
    if platform.startswith("linux"):
        return _LinuxReader()
    raise NotImplementedError(
        f"memory meter has no reader for platform {platform!r}: only Windows (GetProcessMemoryInfo) and Linux "
        "(/proc/self/statm, getrusage) are supported; macOS has no peak reset and no cheap current-RSS read"
    )


# ------------------------------------------------------------------------------------------------ classification


@dataclasses.dataclass(frozen=True)
class Increment:
    """Outcome of one measured window (bytes)."""

    increment: int
    bound_only: bool
    missed_spike: bool
    window_increment: int
    peak_increment: int | None


def classify(*, baseline: int, peak_before: int, peak_after: int, window_max: int, n_samples: int) -> Increment:
    """Interpret one window (design 7, C08).

    Primary value: ``window_max - baseline`` (exact). If ``peak_after > peak_before`` the lifetime peak is exact too and
    the larger of the two is reported, a sampler value more than ``MISSED_SPIKE_FRACTION`` below it flagging
    ``missed_spike``. If the peak did not move and the sampler saw fewer than ``MIN_WINDOW_SAMPLES`` points, the value
    is the upper bound ``peak_before - baseline`` and ``bound_only`` is True.
    """
    window = max(window_max - baseline, 0)
    if peak_after > peak_before:
        peak_inc = peak_after - baseline
        missed = window < (1.0 - MISSED_SPIKE_FRACTION) * peak_inc
        return Increment(max(window, peak_inc), False, missed, window, peak_inc)
    if n_samples < MIN_WINDOW_SAMPLES:
        return Increment(max(window, peak_before - baseline, 0), True, False, window, None)
    return Increment(window, False, False, window, None)


# ------------------------------------------------------------------------------------------------ child


def _block(obj: Any) -> None:
    jax = sys.modules.get("jax")
    if jax is not None:
        jax.block_until_ready(obj)


def _touch(obj: Any) -> None:
    """Read every buffer of the args so lazily mapped pages are resident (counted in the baseline)."""
    np = sys.modules.get("numpy")
    jax = sys.modules.get("jax")
    if np is None or jax is None:
        return
    for leaf in jax.tree_util.tree_leaves(obj):
        arr = np.asarray(leaf)
        if arr.size:
            arr.sum()


class _Sampler(threading.Thread):
    def __init__(self, reader: _Reader) -> None:
        super().__init__(daemon=True)
        self._reader = reader
        self._stop_event = threading.Event()
        self.maximum = 0
        self.count = 0

    def _sample(self) -> None:
        self.maximum = max(self.maximum, self._reader.current())
        self.count += 1

    def run(self) -> None:
        while not self._stop_event.is_set():
            self._sample()
            time.sleep(SAMPLE_INTERVAL_S)

    def finish(self) -> None:
        self._stop_event.set()
        self.join()
        self._sample()


def _window(reader: _Reader, call: Callable[[], Any]) -> dict[str, Any]:
    gc.collect()
    baseline, peak_before = reader.current(), reader.peak()
    reset = reader.reset_peak()
    sampler = _Sampler(reader)
    sampler.start()
    t0 = time.perf_counter()
    result = call()
    _block(result)
    seconds = time.perf_counter() - t0
    sampler.finish()
    peak_after = reader.peak()
    if reset:  # after a reset the counter restarts at the current set, so the lifetime comparison is "since reset"
        peak_before = baseline
    inc = classify(
        baseline=baseline,
        peak_before=peak_before,
        peak_after=peak_after,
        window_max=sampler.maximum,
        n_samples=sampler.count,
    )
    del result
    return {
        "baseline": baseline,
        "peak_before": peak_before,
        "peak_after": peak_after,
        "window_max": sampler.maximum,
        "n_samples": sampler.count,
        "seconds": seconds,
        "peak_reset": reset,
        **dataclasses.asdict(inc),
    }


def _load_factory(ref: str) -> Callable[..., Any]:
    where, _, name = ref.rpartition(":")
    if where == "builtin":
        return BUILTIN_FACTORIES[name]
    path = pathlib.Path(where)
    path = path if path.is_absolute() else REPO_ROOT / path
    mod_spec = importlib.util.spec_from_file_location(f"_meter_factory_{path.stem}", path)
    if mod_spec is None or mod_spec.loader is None:
        raise ImportError(f"cannot load factory module {path}")
    module = importlib.util.module_from_spec(mod_spec)
    sys.modules[mod_spec.name] = module
    mod_spec.loader.exec_module(module)
    return getattr(module, name)


def _child(spec: Mapping[str, Any]) -> dict[str, Any]:
    reader = reader_for(sys.platform)
    factory = _load_factory(spec["factory"])
    operation, args = factory(**spec.get("params", {}))
    _block(args)
    _touch(args)
    if spec.get("mode", "run") == "compile":
        jax = sys.modules["jax"]
        first = _window(reader, lambda: jax.jit(operation).lower(*args).compile())
        return {"mode": "compile", "first": first, "second": None}
    first = _window(reader, lambda: operation(*args))
    second = _window(reader, lambda: operation(*args))
    return {"mode": "run", "first": first, "second": second}


# ------------------------------------------------------------------------------------------------ built-in factories


def _factory_alloc_hold(nbytes: int, hold_s: float) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    """Operation that allocates and touches ``nbytes`` (memset), holds it for ``hold_s`` seconds, then frees it."""

    def op() -> int:
        block = bytearray(b"\x01") * nbytes
        time.sleep(hold_s)
        return len(block)

    return op, ()


def _lattice(n: int) -> Any:
    import jax.numpy as jnp

    side = math.isqrt(n)
    if side * side != n:
        raise ValueError(f"n={n} is not a perfect square")
    iy, ix = jnp.divmod(jnp.arange(n), side)
    return jnp.stack([ix, iy], axis=1).astype(float)


def _factory_dense_control(n: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    """Dense materialisation control: the n by n exponential kernel on a lattice (8 n^2 bytes)."""
    import jax.numpy as jnp

    def dense(p: Any) -> Any:
        h = jnp.sqrt(jnp.sum((p[:, None, :] - p[None, :, :]) ** 2, axis=-1))
        return jnp.exp(-h / CONTROL_RANGE_SPACINGS)

    return dense, (_lattice(n),)


def _factory_matrix_free_control(n: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    """Matrix-free control: the same kernel applied to a vector in row blocks (never forms the n by n matrix)."""
    import jax
    import jax.numpy as jnp

    if n % CONTROL_BLOCK_ROWS:
        raise ValueError(f"n={n} is not a multiple of CONTROL_BLOCK_ROWS={CONTROL_BLOCK_ROWS}")
    pts = _lattice(n)

    def matvec(p: Any, x: Any) -> Any:
        def block(rows: Any) -> Any:
            h = jnp.sqrt(jnp.sum((rows[:, None, :] - p[None, :, :]) ** 2, axis=-1))
            return jnp.exp(-h / CONTROL_RANGE_SPACINGS) @ x

        return jax.lax.map(block, p.reshape(-1, CONTROL_BLOCK_ROWS, 2)).reshape(-1)

    return matvec, (pts, jnp.ones(n))


BUILTIN_FACTORIES: dict[str, Callable[..., tuple[Callable[..., Any], tuple[Any, ...]]]] = {
    "alloc_hold": _factory_alloc_hold,
    "dense_control": _factory_dense_control,
    "matrix_free_control": _factory_matrix_free_control,
}


# ------------------------------------------------------------------------------------------------ parent


@dataclasses.dataclass(frozen=True)
class MeterRecord:
    """One child's measurement (bytes): cold ``increment`` (compile counted) and the ``second_increment`` diagnostic."""

    label: str
    mode: str
    baseline: int
    peak_before: int
    peak_after: int
    window_max: int
    increment: int
    bound_only: bool
    missed_spike: bool
    peak_reset: bool
    n_samples: int
    seconds: float
    second_increment: int | None


def run_child(
    factory: str,
    params: Mapping[str, Any],
    *,
    label: str,
    mode: str = "run",
    timeout: float = 420.0,
    env: Mapping[str, str] | None = None,
) -> MeterRecord:
    """Run ONE fresh child process and return its record (logged to the metrics file).

    ``factory`` is ``"builtin:<name>"`` or ``"<path-to-file>:<function>"``; the function takes ``params`` as keyword
    arguments and returns ``(operation, args)``. ``mode="compile"`` measures lower-and-compile only.
    """
    spec = json.dumps({"factory": factory, "params": dict(params), "mode": mode})
    child_env = {**os.environ, "JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", **(env or {})}
    done = subprocess.run(
        [sys.executable, str(pathlib.Path(__file__).resolve()), spec],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=REPO_ROOT,
        env=child_env,
        check=False,
    )
    if done.returncode != 0:
        raise RuntimeError(f"meter child failed ({done.returncode}) for {label}:\n{done.stderr[-2000:]}")
    out = json.loads(done.stdout.strip().splitlines()[-1])
    first, second = out["first"], out["second"]
    record = MeterRecord(
        label=label,
        mode=mode,
        baseline=first["baseline"],
        peak_before=first["peak_before"],
        peak_after=first["peak_after"],
        window_max=first["window_max"],
        increment=first["increment"],
        bound_only=first["bound_only"],
        missed_spike=first["missed_spike"],
        peak_reset=first["peak_reset"],
        n_samples=first["n_samples"],
        seconds=first["seconds"],
        second_increment=None if second is None else second["increment"],
    )
    log_record(record)
    return record


def measure(
    factory: str, params: Mapping[str, Any], *, label: str, repeats: int = MIN_REPEATS, mode: str = "run"
) -> list[MeterRecord]:
    """Run ``repeats`` (at least ``MIN_REPEATS``) fresh children for one (operator, operation, n) point."""
    if repeats < MIN_REPEATS:
        raise ValueError(f"repeats={repeats}; the design requires at least {MIN_REPEATS} fresh children per point")
    return [run_child(factory, params, label=f"{label} run {i}", mode=mode) for i in range(repeats)]


def median_increment(records: Sequence[MeterRecord]) -> float:
    """Median increment over children (enters the slope)."""
    return float(statistics.median(r.increment for r in records))


def max_increment(records: Sequence[MeterRecord]) -> int:
    """Maximum increment over children (the ceiling check, conservative)."""
    return max(r.increment for r in records)


def ceiling_bytes(n: int, fraction: float = CEILING_FRACTION) -> float:
    """Return ``fraction`` of the dense footprint ``8 n^2`` bytes."""
    return fraction * BYTES_PER_FLOAT64 * n * n


def loglog_slope(ns: Sequence[int], increments: Sequence[float]) -> float:
    """Least-squares slope of log(increment) against log(n); needs at least two points with positive increments."""
    pts = [(math.log(n), math.log(v)) for n, v in zip(ns, increments, strict=True) if v > 0]
    if len(pts) < 2:
        raise ValueError("loglog_slope needs at least two positive increments")
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    return sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)


def slope_from_points(points: Mapping[int, Sequence[MeterRecord]], *, min_exact: int = 2) -> float:
    """Slope of the median increment over the sizes whose children are ALL exact (not ``bound_only``).

    Raises
    ------
    MeterInconclusive
        With message ``"meter inconclusive"`` when fewer than ``min_exact`` sizes have exact increments. The caller
        must let this fail the test (no skip, no raised ceiling) and report it as a finding.
    """
    exact = {n: recs for n, recs in points.items() if recs and not any(r.bound_only for r in recs)}
    if len(exact) < min_exact:
        raise MeterInconclusive(
            f"{METER_INCONCLUSIVE}: {len(exact)} exact size(s) of {sorted(points)}; need {min_exact}"
        )
    ns = sorted(exact)
    return loglog_slope(ns, [median_increment(exact[n]) for n in ns])


def log_record(record: MeterRecord) -> None:
    """Append ``record`` to the metrics JSONL (same file and shape conventions as ``satobs.testing.tolerances``)."""
    path = pathlib.Path(os.environ.get("SATOBS_METRICS", "artifacts/test_metrics.jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "test": os.environ.get("PYTEST_CURRENT_TEST", "").split(" ")[0],
        "time": time.time(),
        "kind": "meter",
        **dataclasses.asdict(record),
    }
    with path.open("a") as fh:
        fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    print(json.dumps(_child(json.loads(sys.argv[1]))))
