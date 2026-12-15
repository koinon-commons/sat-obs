"""Strategies fragment of ``satobs.noise.dense`` (phase-04 section 10): SUBJECTS, SUBJECTS_AD, NON_SMOOTH, AD_FUNCTIONS.

``SUBJECTS[key](ad=False)`` returns a Hypothesis strategy of ``NoiseSubject`` (operator, inputs, target condition
number). Non-AD draws use ``noise_scenes.conditioned_spd`` (cond at most ``COND_MAX`` by construction, n at most
``SUBJECT_MAX_N`` so the sample-covariance check of design 5.3 stays affordable). AD draws keep the smallest
eigenvalue (smallest variance) at least ``AD_MARGIN`` times the largest, the distance from the declared singular set at
derivative order 2 (``NON_SMOOTH_MARGIN``), so ``cond <= 1 / (2 AD_MARGIN)`` there. ``AD_FUNCTIONS[key](inputs,
function)`` returns ``(f, theta)`` with ``f`` a pure vector-valued function of the float leaves ``theta``; fixed data
(x, b, key) are closed over. Synthetic data only.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownLambdaType=false
# why: partially Unknown jax.numpy and hypothesis signatures (docs/decisions/tooling.md)
from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from satobs.noise.dense import SINGULAR, DenseCovariance, IndependentPixelNoise
from satobs.noise.operator import ERROR_TERMS, AbstractNoiseOperator
from satobs.testing.noise_scenes import conditioned_spd
from satobs.testing.strategies import NON_SMOOTH_MARGIN, ORDERS
from satobs.testing.tolerances import unit_roundoff

__all__ = [
    "AD_FUNCTIONS",
    "AD_MARGIN",
    "NON_SMOOTH",
    "NON_SMOOTH_AT_MARGIN",
    "NON_SMOOTH_ON_SET",
    "SUBJECTS",
    "SUBJECTS_AD",
    "SUBJECT_MAX_N",
    "SUBJECT_SIZES",
    "NoiseSubject",
]

SUBJECT_SIZES = (2, 4, 8, 12)
"""Fixed operator sizes of the draws (design 5.3: n <= 12); few shapes so compiled code is reused across examples."""

SUBJECT_MAX_N = max(SUBJECT_SIZES)
"""Largest operator size per Hypothesis example."""

AD_MARGIN = NON_SMOOTH_MARGIN[max(ORDERS)]
"""Relative distance from the singular set kept by AD draws (the order-2 margin, which dominates order 1)."""

_JUSTIFICATION = "generated test subject"
_FUNCTIONS = ("matvec", "solve", "logdet", "sample", "dense")
_MODES = ("jvp", "vjp", "hvp")
SUBJECTS_AD: dict[str, dict[str, tuple[str, ...]]] = {
    "noise.dense": dict.fromkeys(_FUNCTIONS, _MODES),
    "noise.independent_pixels": dict.fromkeys(_FUNCTIONS, _MODES),
}
"""Function table of design 5.1: every function is on an exact path, so all three modes are declared."""

_TERMS = tuple(t for t in ERROR_TERMS if t != "pairwise_decorrelation")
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


@st.composite
@_keep_random
def _dense_subject(draw: Any, ad: bool = False) -> NoiseSubject:
    n = draw(st.sampled_from(SUBJECT_SIZES))
    seed = draw(st.integers(0, _SEED_MAX))
    terms = tuple(draw(st.lists(st.sampled_from(_TERMS), min_size=1, max_size=2, unique=True)))
    if ad:
        top = 1.0 / (2.0 * AD_MARGIN)
        eig = np.asarray(draw(st.lists(st.floats(1.0, top, allow_nan=False), min_size=n, max_size=n)))
        eig[0] = 1.0
        entries = draw(st.lists(st.integers(-_ORTHO_ENTRY, _ORTHO_ENTRY), min_size=n * n, max_size=n * n))
        q, _ = np.linalg.qr(np.asarray(entries, dtype=float).reshape(n, n))
        c = (q * eig) @ q.T
        c, target = 0.5 * (c + c.T), float(np.max(eig) / np.min(eig))
    else:
        c, target = draw(conditioned_spd(n))
    op = DenseCovariance.from_matrix(jnp.asarray(c), terms=terms)
    return NoiseSubject(op, {"matrix": jnp.asarray(c), "terms": terms, **_vectors(seed, n)}, target)


@st.composite
@_keep_random
def _independent_subject(draw: Any, ad: bool = False) -> NoiseSubject:
    n = draw(st.sampled_from(SUBJECT_SIZES))
    seed = draw(st.integers(0, _SEED_MAX))
    top = 1.0 / (2.0 * AD_MARGIN) if ad else 10.0 ** draw(st.floats(0.0, 6.0))
    var = np.asarray(draw(st.lists(st.floats(1.0, top, allow_nan=False), min_size=n, max_size=n)))
    var[0] = 1.0
    op = IndependentPixelNoise(variance=jnp.asarray(var), justification=_JUSTIFICATION)
    return NoiseSubject(op, {"variance": jnp.asarray(var), **_vectors(seed, n)}, float(np.max(var) / np.min(var)))


SUBJECTS: dict[str, Callable[..., SearchStrategy[NoiseSubject]]] = {
    "noise.dense": _dense_subject,
    "noise.independent_pixels": _independent_subject,
}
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


@eqx.filter_jit
def _eval_dense(a: Any, x: Any, b: Any, key: Any, function: str, terms: tuple[str, ...]) -> Any:
    """Compiled per (shape, function, terms); the data x, b, key are arguments, so draws do not recompile."""
    op = DenseCovariance.from_matrix(0.5 * (a + a.T), terms=terms)
    return _call(op, function, {"vec_x": x, "vec_b": b, "key": key})


@eqx.filter_jit
def _eval_independent(v: Any, x: Any, b: Any, key: Any, function: str) -> Any:
    op = IndependentPixelNoise(variance=v, justification=_JUSTIFICATION)
    return _call(op, function, {"vec_x": x, "vec_b": b, "key": key})


def _dense_function(inputs: dict[str, Any], function: str) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    if function not in _FUNCTIONS:
        raise ValueError(f"undeclared function {function!r}; declared: {_FUNCTIONS}")
    x, b, key, terms = inputs["vec_x"], inputs["vec_b"], inputs["key"], inputs["terms"]
    return lambda a: _eval_dense(a, x, b, key, function, terms), (inputs["matrix"],)


def _independent_function(inputs: dict[str, Any], function: str) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    if function not in _FUNCTIONS:
        raise ValueError(f"undeclared function {function!r}; declared: {_FUNCTIONS}")
    x, b, key = inputs["vec_x"], inputs["vec_b"], inputs["key"]
    return lambda v: _eval_independent(v, x, b, key, function), (inputs["variance"],)


AD_FUNCTIONS: dict[str, Callable[[dict[str, Any], str], tuple[Callable[..., Any], tuple[Any, ...]]]] = {
    "noise.dense": _dense_function,
    "noise.independent_pixels": _independent_function,
}
"""Entry key to ``(inputs, function) -> (f, theta)``; an undeclared function name raises ``ValueError``."""


def _ratio_below(values: Any, d: float) -> bool:
    v = np.asarray(values, dtype=float)
    return bool(np.min(v) < d * np.max(np.abs(v)))


def _near_singular(inputs: dict[str, Any], d: float) -> bool:
    if "matrix" in inputs:
        m = np.asarray(inputs["matrix"], dtype=float)
        return _ratio_below(np.linalg.eigvalsh(0.5 * (m + m.T)), d)
    return _ratio_below(inputs["variance"], d)


NON_SMOOTH: dict[str, Callable[[dict[str, Any], float], bool]] = {SINGULAR: _near_singular}
"""True strictly inside relative distance ``d`` of a singular matrix (min eigenvalue below ``d`` times the max)."""

NON_SMOOTH_ON_SET: dict[str, Callable[[], dict[str, Any]]] = {
    "noise.dense": lambda: {"matrix": jnp.diag(jnp.asarray([0.0, 1.0, 2.0]))},
    "noise.independent_pixels": lambda: {"variance": jnp.asarray([0.0, 1.0, 2.0])},
}
"""Hand-placed inputs exactly on the singular set (predicate True for any positive distance)."""


def _out(d: float) -> float:
    return d + 100 * unit_roundoff("float64")


NON_SMOOTH_AT_MARGIN: dict[str, Callable[[float], dict[str, Any]]] = {
    "noise.dense": lambda d: {"matrix": jnp.diag(jnp.asarray([_out(d), 1.0, 1.0]))},
    "noise.independent_pixels": lambda d: {"variance": jnp.asarray([_out(d), 1.0, 1.0])},
}
"""Closest admissible inputs at relative distance ``d`` from the singular set (predicate False)."""
