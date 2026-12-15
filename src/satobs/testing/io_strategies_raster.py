"""Hypothesis strategies for raster fixtures (design phase-02 section 7). Draw shapes come from ``st.sampled_from``.

Discretization: none. AD modes: none. Provenance: cases are written through ``io_fixtures_raster`` (SYNTHETIC marker).
Imports: ``hypothesis``, ``numpy``. Known limitations: values are multiples of 1/8 (exact in float32 and float64);
the nodata value is a fixed sentinel that never occurs among valid values.
"""

import dataclasses
import random
from collections.abc import Callable
from typing import Any

import numpy as np
from hypothesis import strategies as st

__all__ = ["NODATA", "RasterCase", "raster_cases"]

NODATA = -9999.0
_SHAPES = ((1, 1), (2, 3), (4, 2), (3, 5))
_ORIGINS = (50.0, 100.0, -250.5)  # never 0: GDAL treats an identity-like transform as not georeferenced
_SPACINGS = (0.5, 1.0, 30.0)


@dataclasses.dataclass(frozen=True)
class RasterCase:
    """One drawn raster: file array (with nodata cells), geotransform and the expected exact outputs."""

    file_values: np.ndarray
    geotransform: tuple[float, float, float, float, float, float]
    expected_values: np.ndarray  # nodata cells hold exactly 0
    expected_mask: np.ndarray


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
def raster_cases(draw: Any) -> RasterCase:
    """Draw a small raster with random nodata cells and a north-up geotransform."""
    ny, nx = draw(st.sampled_from(_SHAPES))
    n = ny * nx
    raw = draw(st.lists(st.integers(-800, 800), min_size=n, max_size=n))
    bad = draw(st.lists(st.booleans(), min_size=n, max_size=n))
    vals = (np.array(raw, dtype=np.float64) / 8.0).reshape(ny, nx)
    nod = np.array(bad).reshape(ny, nx)
    file_values = np.where(nod, NODATA, vals)
    x0, y0 = draw(st.sampled_from(_ORIGINS)), draw(st.sampled_from(_ORIGINS))
    dx = draw(st.sampled_from(_SPACINGS))
    gt = (x0, dx, 0.0, y0, 0.0, -dx)
    return RasterCase(file_values, gt, np.where(nod, 0.0, vals), ~nod)
