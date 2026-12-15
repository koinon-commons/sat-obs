"""Hypothesis strategies for satobs GNSS text fixtures (design phase-02 section 7). Draw shapes are fixed lists.

Discretization: none. AD modes: none. Provenance: cases are written through ``io_fixtures_gnss`` (SYNTHETIC marker).
Imports: ``hypothesis``, ``numpy``. Known limitations: epochs are whole multiples of a quarter day so times are exact
float64 days and the ISO text is exact; sigmas and correlations are decimal strings parsed exactly by the reader.
"""

import dataclasses
import random
from collections.abc import Callable
from typing import Any

import numpy as np
from hypothesis import strategies as st

__all__ = ["GnssCase", "gnss_cases"]

_DAY0 = 18262  # 2020-01-01 as days since the Unix epoch; an integer, hand-checked in the unit test
_N_EPOCHS = (2, 3, 5)
_CORR = ("-0.5", "-0.25", "0", "0.125", "0.5")  # every 3x3 combination below is positive definite (see _corr_ok)


@dataclasses.dataclass(frozen=True)
class GnssCase:
    """One drawn GNSS file: field strings per row and the exact expected float64 arrays."""

    rows: tuple[tuple[str, ...], ...]
    times: np.ndarray
    enu: np.ndarray
    sigma: np.ndarray
    corr: np.ndarray  # (n, 3, 3) correlation matrices


def _iso(quarter_days: int) -> str:
    day, rem = divmod(quarter_days, 4)
    return f"2020-01-{1 + day:02d}T{6 * rem:02d}:00:00Z"


def _corr_matrix(en: float, eu: float, nu: float) -> np.ndarray:
    return np.array([[1.0, en, eu], [en, 1.0, nu], [eu, nu, 1.0]])


def _corr_ok(en: float, eu: float, nu: float) -> bool:
    return bool(np.linalg.eigvalsh(_corr_matrix(en, eu, nu)).min() > 0.1)


_CORR_TRIPLES = tuple((a, b, c) for a in _CORR for b in _CORR for c in _CORR if _corr_ok(float(a), float(b), float(c)))
_SIG = st.integers(1, 9).map(lambda k: f"{k * 0.001:.3f}")
_POS = st.integers(-90, 90).map(lambda k: f"{k * 0.001:.3f}")


def _keep_random(f: Callable[..., Any]) -> Callable[..., Any]:
    """Restore the global ``random`` state after a draw (beartype consumes it under the jaxtyping import hook)."""

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        state = random.getstate()
        try:
            return f(*args, **kwargs)
        finally:
            random.setstate(state)

    wrapper.__name__ = f.__name__
    wrapper.__doc__ = f.__doc__
    return wrapper


@st.composite
@_keep_random
def gnss_cases(draw: Any) -> GnssCase:
    """Draw a strictly increasing epoch sequence with enu, sigma and a positive-definite correlation per epoch."""
    n = draw(st.sampled_from(_N_EPOCHS))
    steps = draw(st.lists(st.integers(1, 3), min_size=n, max_size=n))
    qd = np.cumsum(steps).tolist()
    rows: list[tuple[str, ...]] = []
    enu: list[list[float]] = []
    sig: list[list[float]] = []
    cor: list[np.ndarray] = []
    for q in qd:
        pos = [draw(_POS) for _ in range(3)]
        sg = [draw(_SIG) for _ in range(3)]
        triple = draw(st.sampled_from(_CORR_TRIPLES))
        rows.append((_iso(q), *pos, *sg, *triple))
        enu.append([float(p) for p in pos])
        sig.append([float(s) for s in sg])
        cor.append(_corr_matrix(*(float(t) for t in triple)))
    times = np.array([_DAY0 + q / 4 for q in qd], dtype=np.float64)
    return GnssCase(rows=tuple(rows), times=times, enu=np.array(enu), sigma=np.array(sig), corr=np.array(cor))
