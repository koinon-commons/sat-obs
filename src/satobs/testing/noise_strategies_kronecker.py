"""Strategies fragment of ``satobs.noise.kronecker`` (phase-04 section 10): SUBJECTS, SUBJECTS_AD, NON_SMOOTH.

Also exports AD_FUNCTIONS.

``SUBJECTS[key](ad=False)`` returns a Hypothesis strategy of ``NoiseSubject`` (operator, inputs, target condition
number). A subject is ``A (x) B`` with ``A`` a temporal factor (``n_epoch`` at most ``EPOCH_MAX``) and ``B`` a spatial
factor (``n_pixel`` at most ``PIXEL_MAX``), both dense operands, so ``n = n_epoch n_pixel <= SUBJECT_MAX_N`` keeps the
sample-covariance check of design 5.3 affordable. The condition number of a Kronecker product is the product of the
factors' (eigenvalues multiply), so each factor is drawn with cond at most ``FACTOR_COND_MAX = sqrt(COND_MAX)`` divided
by a stated headroom and the product stays at most ``COND_MAX`` by construction. AD draws bound the product by
``1 / (2 AD_MARGIN)``, which keeps the smallest eigenvalue of ``C`` at least ``AD_MARGIN`` times the largest (the
order-2 margin of ``NON_SMOOTH_MARGIN``). ``AD_FUNCTIONS[key](inputs, function)`` returns ``(f, theta)`` with
``theta`` the pair of factor matrices (symmetrized inside ``f``); fixed data (x, b, key) are closed over.
Synthetic data only.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownLambdaType=false
# why: partially Unknown jax.numpy and hypothesis signatures (docs/decisions/tooling.md)
from __future__ import annotations

import functools
import math
import random
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from satobs.noise.dense import SINGULAR, DenseCovariance
from satobs.noise.kronecker import KroneckerCovariance
from satobs.noise.operator import AbstractNoiseOperator
from satobs.testing.noise_scenes import COND_MAX
from satobs.testing.strategies import NON_SMOOTH_MARGIN, ORDERS
from satobs.testing.tolerances import unit_roundoff

__all__ = [
    "AD_FUNCTIONS",
    "AD_MARGIN",
    "AD_SHAPES",
    "EPOCH_MAX",
    "FACTOR_COND_MAX",
    "KEY",
    "NON_SMOOTH",
    "NON_SMOOTH_AT_MARGIN",
    "NON_SMOOTH_ON_SET",
    "PIXEL_MAX",
    "SUBJECTS",
    "SUBJECTS_AD",
    "SUBJECT_MAX_N",
    "NoiseSubject",
]

KEY = "noise.kronecker"
SUBJECT_MAX_N = 12
"""Largest operator size per Hypothesis example (design 5.3: n <= 12 for the sample-covariance check)."""
EPOCH_MAX = 3
PIXEL_MAX = 4
AD_SHAPES: tuple[tuple[int, int], ...] = ((2, 3), (3, 2))
"""(n_epoch, n_pixel) of AD draws: two fixed shapes, because every distinct shape recompiles the derivative checks."""

AD_MARGIN = NON_SMOOTH_MARGIN[max(ORDERS)]
"""Relative distance from the singular set kept by AD draws (the order-2 margin, which dominates order 1)."""
_COND_HEADROOM = 10.0
FACTOR_COND_MAX = math.sqrt(COND_MAX) / _COND_HEADROOM
"""Largest factor cond of a non-AD draw: the product is at most ``COND_MAX / _COND_HEADROOM**2`` by construction."""

_FUNCTIONS = ("matvec", "solve", "logdet", "sample", "dense")
_MODES = ("jvp", "vjp", "hvp")
SUBJECTS_AD: dict[str, dict[str, tuple[str, ...]]] = {KEY: dict.fromkeys(_FUNCTIONS, _MODES)}
"""Function table of design 5.1: Kronecker over dense factors is an exact path, so all three modes are declared."""

_TEMPORAL_TERMS = ("temporal_correlation",)
_SPATIAL_TERMS = ("turbulent_atmosphere",)
_ORTHO_ENTRY = 8  # integer entries of the matrix whose QR factor gives the random orthogonal basis (as noise_scenes)
_SEED_MAX = int(np.iinfo(np.int32).max)


class NoiseSubject(NamedTuple):
    """A drawn operator, the arrays it was built from (``inputs``) and the target condition number of its matrix."""

    operator: AbstractNoiseOperator
    inputs: dict[str, Any]
    cond: float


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


def _vectors(seed: int, n: int) -> dict[str, Any]:
    key = jax.random.key(seed)
    return {f"vec_{name}": jax.random.normal(jax.random.fold_in(key, i), (n,)) for i, name in enumerate("xb")} | {
        "key": jax.random.fold_in(key, 2)
    }


def _factor(draw: Any, n: int, cond_max: float) -> tuple[Any, float]:
    """Draw an SPD (n, n) factor ``Q diag(w) Q^T`` with extreme eigenvalues 1 and a drawn cond at most ``cond_max``."""
    decades = draw(st.floats(0.0, math.log10(cond_max), allow_nan=False))
    fracs = np.asarray(draw(st.lists(st.floats(0.0, 1.0, allow_nan=False), min_size=n, max_size=n)))
    fracs[0], fracs[1] = 0.0, 1.0
    entries = draw(st.lists(st.integers(-_ORTHO_ENTRY, _ORTHO_ENTRY), min_size=n * n, max_size=n * n))
    q, _ = np.linalg.qr(np.asarray(entries, dtype=float).reshape(n, n))
    a = (q * 10.0 ** (decades * fracs)) @ q.T
    return 0.5 * (a + a.T), 10.0**decades


@st.composite
@_keep_random
def _kronecker_subject(draw: Any, ad: bool = False) -> NoiseSubject:
    if ad:
        n_epoch, n_pixel = draw(st.sampled_from(AD_SHAPES))
        cond_max = math.sqrt(1.0 / (2.0 * AD_MARGIN))
    else:
        n_epoch = draw(st.integers(2, EPOCH_MAX))
        n_pixel = draw(st.integers(2, min(PIXEL_MAX, SUBJECT_MAX_N // n_epoch)))
        cond_max = FACTOR_COND_MAX
    seed = draw(st.integers(0, _SEED_MAX))
    a, cond_a = _factor(draw, n_epoch, cond_max)
    b, cond_b = _factor(draw, n_pixel, cond_max)
    op = KroneckerCovariance(
        temporal=DenseCovariance.from_matrix(jnp.asarray(a), terms=_TEMPORAL_TERMS),
        spatial=DenseCovariance.from_matrix(jnp.asarray(b), terms=_SPATIAL_TERMS),
    )
    inputs = {"temporal": jnp.asarray(a), "spatial": jnp.asarray(b), **_vectors(seed, n_epoch * n_pixel)}
    return NoiseSubject(op, inputs, cond_a * cond_b)


SUBJECTS: dict[str, Callable[..., SearchStrategy[NoiseSubject]]] = {KEY: _kronecker_subject}
"""Entry key to builder; ``builder(ad=True)`` draws away from the declared non-smooth set."""


def _call(op: AbstractNoiseOperator, function: str, inputs: dict[str, Any]) -> Any:
    if function == "matvec":
        return op.matvec(inputs["vec_x"])
    if function == "solve":
        return op.solve(inputs["vec_b"])
    if function == "logdet":
        return op.logdet()
    if function == "sample":
        return op.sample(inputs["key"])
    if function == "dense":
        return op.dense()
    raise ValueError(f"undeclared function {function!r}; declared: {_FUNCTIONS}")


def _build(a: Any, b: Any) -> KroneckerCovariance:
    return KroneckerCovariance(
        temporal=DenseCovariance.from_matrix(0.5 * (a + a.T), terms=_TEMPORAL_TERMS),
        spatial=DenseCovariance.from_matrix(0.5 * (b + b.T), terms=_SPATIAL_TERMS),
    )


@functools.partial(jax.jit, static_argnames="function")
def _core(a: Any, b: Any, x: Any, rhs: Any, key: Any, function: str) -> Any:
    """Jitted evaluation shared by every draw of one shape, so derivative checks compile once per (function, shape)."""
    return _call(_build(a, b), function, {"vec_x": x, "vec_b": rhs, "key": key})


def _kronecker_function(inputs: dict[str, Any], function: str) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    if function not in _FUNCTIONS:
        raise ValueError(f"undeclared function {function!r}; declared: {_FUNCTIONS}")
    x, rhs, key = inputs["vec_x"], inputs["vec_b"], inputs["key"]

    def f(a: Any, b: Any) -> Any:
        return _core(a, b, x, rhs, key, function=function)

    return f, (inputs["temporal"], inputs["spatial"])


AD_FUNCTIONS: dict[str, Callable[[dict[str, Any], str], tuple[Callable[..., Any], tuple[Any, ...]]]] = {
    KEY: _kronecker_function
}
"""Entry key to ``(inputs, function) -> (f, theta)``; an undeclared function name raises ``ValueError``."""


def _extremes(m: Any) -> tuple[float, float]:
    e = np.linalg.eigvalsh(0.5 * (np.asarray(m, dtype=float) + np.asarray(m, dtype=float).T))
    return float(np.min(e)), float(np.max(np.abs(e)))


def _near_singular(inputs: dict[str, Any], d: float) -> bool:
    """Return True when the smallest eigenvalue of ``A (x) B`` is below ``d`` times the largest."""
    (lo_a, hi_a), (lo_b, hi_b) = _extremes(inputs["temporal"]), _extremes(inputs["spatial"])
    return bool(lo_a * lo_b < d * hi_a * hi_b)


NON_SMOOTH: dict[str, Callable[[dict[str, Any], float], bool]] = {SINGULAR: _near_singular}
"""True strictly inside relative distance ``d`` of a singular factor (the product is singular iff a factor is)."""

NON_SMOOTH_ON_SET: dict[str, Callable[[], dict[str, Any]]] = {
    KEY: lambda: {"temporal": jnp.diag(jnp.asarray([0.0, 1.0, 2.0])), "spatial": jnp.eye(2)}
}
"""Hand-placed inputs exactly on the singular set (predicate True for any positive distance)."""


def _out(d: float) -> float:
    return d + 100 * unit_roundoff("float64")


NON_SMOOTH_AT_MARGIN: dict[str, Callable[[float], dict[str, Any]]] = {
    KEY: lambda d: {"temporal": jnp.diag(jnp.asarray([_out(d), 1.0, 1.0])), "spatial": jnp.eye(2)}
}
"""Closest admissible inputs at relative distance ``d`` from the singular set (predicate False)."""
