"""Subject strategies and AD table of ``satobs.noise.grouping`` (design phase-04 sections 5.1 and 7, C05).

Discretization: none. The partitions drawn here are generic: group labels are cut from the ranks of a FIXED analytic
model field evaluated at the pixel coordinates (``model_field``) by a test-local splitter, never from data carrying the
noise and not by the Lohman and Simons 2005 rule (``quadtree_groups`` is deferred until the auditor confirms that rule).
So the precondition of the covariance pushforward holds by construction: the groups are independent of every noise draw.
Imports are limited to the module under test and ``testing.noise_scenes`` (design section 10).

Exports ``SUBJECTS`` (entry key to builder, ``builder(ad) -> SearchStrategy[(instance, inputs, ad)]`` as in Phase 01
``testing.strategies``), ``SUBJECTS_AD`` (entry key to ``{function: modes}``; the differentiated function of a stack
transform is ``matvec``, values -> M values for the fixed mask) and ``NON_SMOOTH`` (empty: no non-smooth point).
"""

# pyright: reportUnknownMemberType=false
# why: partially Unknown jax.numpy and equinox signatures (docs/decisions/tooling.md)
from __future__ import annotations

import functools
import math
import random
from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np
from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from satobs.core.interfaces import DisplacementStack
from satobs.noise.grouping import GroupMean
from satobs.obs.stack import make_stack_spec
from satobs.testing import noise_scenes as ns

__all__ = [
    "MODEL_WAVENUMBERS",
    "NON_SMOOTH",
    "SUBJECTS",
    "SUBJECTS_AD",
    "build_subject",
    "group_mean_transforms",
    "model_field",
    "partition_by_model_field",
]

MODEL_WAVENUMBERS: tuple[float, float] = (0.7, 1.3)
"""Wavenumbers (1 / length) of the fixed analytic model field; any incommensurate pair gives distinct ranks."""

MAX_SIDE = 4
"""Largest lattice side of a drawn stack (pixel count at most ``MAX_SIDE ** 2``)."""

MAX_EPOCHS = 3
SPACING_EXPONENTS: tuple[int, int] = (-3, 3)
"""Dyadic lattice spacings ``2 ** e`` (coordinates exactly representable), the domain of ``noise_scenes``."""
VALUE_RANGE = 10.0
"""Half-width of the drawn data values (units of the data; a numerical domain, not a physical constant)."""

SUBJECTS_AD: dict[str, dict[str, tuple[str, ...]]] = {"obs.group_mean": {"matvec": ("jvp", "vjp", "hvp")}}
NON_SMOOTH: dict[str, Callable[..., bool]] = {}


def _keep_random(f: Callable[..., Any]) -> Callable[..., Any]:
    """Restore the global ``random`` state after a draw (beartype consumes it under the jaxtyping import hook)."""

    @functools.wraps(f)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        state = random.getstate()
        try:
            return f(*args, **kwargs)
        finally:
            random.setstate(state)

    return wrapper


def model_field(pixels: Any) -> Any:
    """Return the fixed analytic model field ``sin(k1 x) + cos(k2 y)`` at (pixel, 2) coordinates."""
    p = np.asarray(pixels, dtype=float)
    k1, k2 = MODEL_WAVENUMBERS
    return np.sin(k1 * p[:, 0]) + np.cos(k2 * p[:, 1])


def partition_by_model_field(pixels: Any, n_groups: int) -> tuple[int, ...]:
    """Labels 0..n_groups-1 from the ranks of ``model_field`` (rank r gets label ``r n_groups // n``); deterministic.

    Raises
    ------
    ValueError
        If ``n_groups`` is not in ``[1, n_pixels]``.
    """
    f = model_field(pixels)
    n = int(f.shape[0])
    if not 1 <= n_groups <= n:
        raise ValueError(f"n_groups={n_groups} outside [1, {n}]")
    rank = np.empty(n, dtype=int)
    rank[np.argsort(f, kind="stable")] = np.arange(n)
    return tuple(int(r * n_groups // n) for r in rank)


@st.composite
@_keep_random
def group_mean_transforms(draw: Any, pixels: Any) -> GroupMean:
    """Draw a ``GroupMean`` over the given (pixel, 2) coordinates from the model-field partition."""
    n = int(jnp.shape(pixels)[0])
    return GroupMean(groups=partition_by_model_field(pixels, draw(st.integers(1, n))))


def _floats(lo: float, hi: float) -> SearchStrategy[float]:
    return st.floats(lo, hi, allow_nan=False, allow_infinity=False)


def build_subject(
    *, ny: int, nx: int, spacing: float, mask: Any, values: Any, reference_pixel: int, n_groups: int
) -> tuple[GroupMean, dict[str, Any], tuple[Callable[..., Any], tuple[Any, ...]]]:
    """Return ``(instance, inputs, (f, (values,)))`` for explicit data; the strategy below draws these arguments.

    ``f`` maps the values array to the group means for the fixed mask and partition (the differentiated ``matvec``).
    """
    mask_a, vals = np.asarray(mask, dtype=bool), np.asarray(values, dtype=float)
    ne, n = mask_a.shape
    pixels = ns.lattice_pixels(ny, nx, spacing)
    base = ns.zero_stack(pixels, jnp.arange(ne, dtype=float), mask=mask_a, config=f"group_mean:{ny}x{nx}x{ne}")
    spec = make_stack_spec(
        pixels, base.spec.epochs, jnp.asarray(mask_a), los_sign="toward_satellite", reference_pixel=reference_pixel
    )
    stack = DisplacementStack(values=jnp.asarray(vals), spec=spec, provenance=base.provenance)
    inst = GroupMean(groups=partition_by_model_field(pixels, n_groups))

    def f(v: Any) -> Any:
        return inst(DisplacementStack(values=v, spec=spec, provenance=base.provenance)).values

    return inst, {"operands": (stack,), "n_pixels": n, "labels": inst.groups}, (f, (stack.values,))


@st.composite
@_keep_random
def _drawn_subject(draw: Any) -> Any:
    ny = draw(st.integers(1, MAX_SIDE))
    nx = draw(st.integers(1 if ny > 1 else 2, MAX_SIDE))
    ne = draw(st.integers(1, MAX_EPOCHS))
    n = ny * nx
    return build_subject(
        ny=ny,
        nx=nx,
        spacing=math.ldexp(1.0, draw(st.integers(*SPACING_EXPONENTS))),
        mask=np.asarray(draw(st.lists(st.booleans(), min_size=ne * n, max_size=ne * n))).reshape(ne, n),
        values=np.asarray(draw(st.lists(_floats(-VALUE_RANGE, VALUE_RANGE), min_size=ne * n, max_size=ne * n))).reshape(
            ne, n
        ),
        reference_pixel=draw(st.integers(-1, n - 1)),
        n_groups=draw(st.integers(1, n)),
    )


def _b_group_mean(ad: bool) -> SearchStrategy[Any]:
    return _drawn_subject()


SUBJECTS: dict[str, Callable[[bool], SearchStrategy[Any]]] = {"obs.group_mean": _b_group_mean}
