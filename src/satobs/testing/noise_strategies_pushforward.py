"""Strategies fragment of ``satobs.noise.pushforward`` (phase-04 section 10): SUBJECTS, SUBJECTS_AD, NON_SMOOTH.

Also exports AD_FUNCTIONS, NON_SMOOTH_ON_SET, NON_SMOOTH_AT_MARGIN and ``build_subject``.

``SUBJECTS["noise.pushforward"](ad=False)`` returns a Hypothesis strategy of ``NoiseSubject`` (operator, inputs,
cond). A subject is a ``DenseCovariance`` drawn by the dense fragment (n in ``SHAPES``) pushed forward through a fixed
dense map of m = n / 2 rows: the first m rows of a random orthogonal matrix scaled by 0.5 to 2, so ``cond(M M^T) <=
16`` and the condition number of the support block is at most ``16 cond(C)`` (``COND_BOUND`` with the dense fragment's
bound; measured in the unit tests); one row is zero in some draws (a masked or reference row, so the support is
exercised). The map is data and is not differentiated: ``AD_FUNCTIONS[key](inputs, function)`` returns ``(f, theta)``
with ``theta = (matrix,)`` the base matrix and ``f`` a pure function; fixed data (map, x, b, key) are closed over.
Synthetic data only.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy, hypothesis and equinox signatures (docs/decisions/tooling.md)
from __future__ import annotations

import functools
import random
from collections.abc import Callable
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from satobs.noise.dense import DenseCovariance
from satobs.noise.operator import AbstractNoiseOperator
from satobs.noise.pushforward import SINGULAR, PushforwardCovariance, dense_array_pushforward
from satobs.testing import noise_strategies_dense as dense_frag
from satobs.testing.noise_scenes import COND_MAX
from satobs.testing.tolerances import unit_roundoff

__all__ = [
    "AD_FUNCTIONS",
    "AD_MARGIN",
    "COND_BOUND",
    "KEY",
    "NON_SMOOTH",
    "NON_SMOOTH_AT_MARGIN",
    "NON_SMOOTH_ON_SET",
    "SHAPES",
    "SUBJECTS",
    "SUBJECTS_AD",
    "NoiseSubject",
    "build_subject",
]

KEY = "noise.pushforward"
SHAPES: tuple[tuple[int, int], ...] = tuple((n, max(1, n // 2)) for n in dense_frag.SUBJECT_SIZES)
"""``(n, m)`` of the draws: few fixed shapes so jitted evaluators compile once per shape."""
AD_MARGIN = dense_frag.AD_MARGIN
"""Relative distance from the singular set kept by AD draws (that of the dense base)."""
COND_BOUND = 16.0 * COND_MAX
"""Bound on the condition number of the support block: ``cond(M M^T) <= 16`` times ``cond(C) <= COND_MAX``."""
_FUNCTIONS = ("matvec", "solve", "logdet", "sample", "dense")
_MODES = ("jvp", "vjp", "hvp")
SUBJECTS_AD: dict[str, dict[str, tuple[str, ...]]] = {KEY: dict.fromkeys(_FUNCTIONS, _MODES)}
"""Design 5.1: the base is dense (exact path), so every function carries all three modes through the fixed map."""
_SEED_MAX = int(np.iinfo(np.int32).max)


class NoiseSubject(NamedTuple):
    """A drawn pushforward, the arrays it was built from (``inputs``) and the condition number of its support block."""

    operator: AbstractNoiseOperator
    inputs: dict[str, Any]
    cond: float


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


def build_subject(inputs: dict[str, Any]) -> PushforwardCovariance:
    """Return the pushforward of the dense base ``inputs["matrix"]`` through ``inputs["map"]``."""
    base = DenseCovariance.from_matrix(jnp.asarray(inputs["matrix"]), terms=inputs["terms"])
    return dense_array_pushforward(base, jnp.asarray(inputs["map"]))


def _orthogonal_rows(n: int, m: int, seed: int, zero_row: int | None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    out = rng.uniform(0.5, 2.0, size=(m, 1)) * q[:m]
    if zero_row is not None:
        out[zero_row] = 0.0
    return out


@st.composite
@_keep_random
def _subject(draw: Any, ad: bool = False) -> NoiseSubject:
    base = draw(dense_frag.SUBJECTS["noise.dense"](ad))
    n = base.operator.size
    m = max(1, n // 2)
    seed = draw(st.integers(0, _SEED_MAX))
    zero_row = draw(st.sampled_from((None, 0, m - 1))) if m > 1 else None
    key = jax.random.key(seed)
    inputs: dict[str, Any] = {
        "matrix": base.inputs["matrix"],
        "terms": base.inputs["terms"],
        "map": jnp.asarray(_orthogonal_rows(n, m, seed, zero_row)),
        "vec_x": jax.random.normal(jax.random.fold_in(key, 0), (m,)),
        "vec_b": jax.random.normal(jax.random.fold_in(key, 1), (m,)),
        "key": jax.random.fold_in(key, 2),
    }
    op = build_subject(inputs)
    d, sup = np.asarray(op.dense()), np.asarray(op.support)
    return NoiseSubject(op, inputs, float(np.linalg.cond(d[np.ix_(sup, sup)])))


SUBJECTS: dict[str, Callable[..., SearchStrategy[NoiseSubject]]] = {KEY: _subject}
"""Registry key to a builder ``ad -> strategy of NoiseSubject``."""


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
def _evaluate(a: Any, mat: Any, x: Any, b: Any, key: Any, function: str, terms: tuple[str, ...]) -> Any:
    """Compiled per (shape, function, terms); matrices and data are arguments, so draws do not recompile."""
    base = DenseCovariance.from_matrix(0.5 * (a + a.T), terms=terms)
    return _call(dense_array_pushforward(base, mat), function, {"vec_x": x, "vec_b": b, "key": key})


def _ad_function(inputs: dict[str, Any], function: str) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    """Return ``(f, theta)`` with ``f(matrix)`` the declared function of the pushforward through the fixed map."""
    if function not in _FUNCTIONS:
        raise ValueError(f"undeclared function {function!r}; declared: {_FUNCTIONS}")
    mat, x, b, key, terms = inputs["map"], inputs["vec_x"], inputs["vec_b"], inputs["key"], inputs["terms"]

    def f(a: Any) -> Any:
        return _evaluate(a, mat, x, b, key, function, terms)

    return f, (inputs["matrix"],)


AD_FUNCTIONS: dict[str, Callable[[dict[str, Any], str], tuple[Callable[..., Any], tuple[Any, ...]]]] = {
    KEY: _ad_function
}
"""Entry key to ``(inputs, function) -> (f, theta)``; an undeclared function name raises ``ValueError``."""


def _near_singular(inputs: dict[str, Any], d: float) -> bool:
    """Return True strictly inside relative distance ``d`` of a singular base matrix."""
    m = np.asarray(inputs["matrix"], dtype=float)
    w = np.linalg.eigvalsh(0.5 * (m + m.T))
    return bool(np.min(w) < d * np.max(np.abs(w)))


NON_SMOOTH: dict[str, Callable[[dict[str, Any], float], bool]] = {SINGULAR: _near_singular}
"""True strictly inside relative distance ``d`` of a singular base matrix (dense inputs only)."""

NON_SMOOTH_ON_SET: dict[str, Callable[[], dict[str, Any]]] = {
    KEY: lambda: {"matrix": jnp.diag(jnp.asarray([0.0, 1.0, 2.0]))}
}
"""Hand-placed inputs exactly on the singular set."""


def _out(d: float) -> float:
    return d + 100 * unit_roundoff("float64")


NON_SMOOTH_AT_MARGIN: dict[str, Callable[[float], dict[str, Any]]] = {
    KEY: lambda d: {"matrix": jnp.diag(jnp.asarray([_out(d), 1.0, 1.0]))}
}
"""Closest admissible inputs at relative distance ``d`` from the singular set (predicate False)."""
