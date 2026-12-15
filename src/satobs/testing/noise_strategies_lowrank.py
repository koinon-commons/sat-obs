"""Strategies fragment of ``satobs.noise.lowrank`` (phase-04 section 10): SUBJECTS, SUBJECTS_AD, NON_SMOOTH.

Also exports AD_FUNCTIONS.

``SUBJECTS[key](ad=False)`` returns a Hypothesis strategy of ``NoiseSubject`` (operator, inputs, target condition
number). A subject is ``B + U diag(s) U^T`` with ``B`` a dense SPD base (``noise_scenes.conditioned_spd``, extreme
eigenvalues 1 and ``cond_b``), ``U`` an ``n`` by ``q`` design with entries ``k / 8`` for integers ``|k| <= 8`` (so
every entry is at most 1 in magnitude) and ``0 < s <= 1``. Since ``U diag(s) U^T`` is positive semidefinite with
spectral norm at most ``n q``, ``cond(C) <= cond_b + n q``; the reported ``cond`` is the measured condition number of
the dense matrix. The design is a plain array or a ``LinearMap`` (drawn), the base is a ``DenseCovariance`` (a
Kronecker base is exercised by the unit tests, because the import table lets this fragment import only its own module
and ``noise_scenes``). AD draws use two fixed shapes ``(n, q)`` and keep the smallest eigenvalue of the base at least
``AD_MARGIN`` times its largest (the order-2 margin of ``NON_SMOOTH_MARGIN``). ``AD_FUNCTIONS[key](inputs, function)``
returns ``(f, theta)`` with ``theta = (base matrix, prior_variance)``; the design and the fixed data (x, b, key) are
closed over. Synthetic data only.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownLambdaType=false
# why: partially Unknown jax.numpy and hypothesis signatures (docs/decisions/tooling.md)
from __future__ import annotations

import functools
import random
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from satobs.noise.dense import DenseCovariance
from satobs.noise.linear_map import LinearMap
from satobs.noise.lowrank import SINGULAR, LowRankPlusBase
from satobs.noise.operator import AbstractNoiseOperator
from satobs.testing.noise_scenes import conditioned_spd
from satobs.testing.strategies import NON_SMOOTH_MARGIN, ORDERS
from satobs.testing.tolerances import unit_roundoff

__all__ = [
    "AD_FUNCTIONS",
    "AD_MARGIN",
    "AD_SHAPES",
    "BASE_TERMS",
    "KEY",
    "NON_SMOOTH",
    "NON_SMOOTH_AT_MARGIN",
    "NON_SMOOTH_ON_SET",
    "NUISANCE_TERMS",
    "SUBJECTS",
    "SUBJECTS_AD",
    "SUBJECT_MAX_N",
    "SUBJECT_SHAPES",
    "NoiseSubject",
]

KEY = "noise.low_rank_plus_base"
SUBJECT_SHAPES: tuple[tuple[int, int], ...] = ((4, 1), (6, 2), (8, 3), (12, 2))
"""Fixed ``(n, q)`` of non-AD draws (few shapes so compiled code is reused; ``n`` at most 12 per design 5.3)."""
SUBJECT_MAX_N = max(n for n, _ in SUBJECT_SHAPES)
AD_SHAPES: tuple[tuple[int, int], ...] = ((4, 2), (8, 2))
"""``(n, q)`` of AD draws: two fixed shapes, because every distinct shape recompiles the derivative checks."""
AD_MARGIN = NON_SMOOTH_MARGIN[max(ORDERS)]
"""Relative distance from the singular set kept by AD draws (the order-2 margin, which dominates order 1)."""
BASE_TERMS = ("turbulent_atmosphere",)
NUISANCE_TERMS = ("orbital_ramp",)

_FUNCTIONS = ("solve", "logdet", "dense")
_MODES = ("jvp", "vjp", "hvp")
SUBJECTS_AD: dict[str, dict[str, tuple[str, ...]]] = {KEY: dict.fromkeys(_FUNCTIONS, _MODES)}
"""Function table of design 5.1: Woodbury over an exact base is an exact path, so all three modes are declared."""

_PRIOR_RANGE = (0.01, 1.0)
_DESIGN_DENOM = 8  # design entries k / 8 with integer |k| <= 8
_ORTHO_ENTRY = 8  # integer entries of the matrix whose QR factor gives the random orthogonal basis (as noise_scenes)
_SEED_MAX = int(np.iinfo(np.int32).max)


class NoiseSubject(NamedTuple):
    """A drawn operator, the arrays it was built from (``inputs``) and the measured condition number of its matrix."""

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


def _design(draw: Any, n: int, q: int) -> Any:
    entries = draw(st.lists(st.integers(-_DESIGN_DENOM, _DESIGN_DENOM), min_size=n * q, max_size=n * q))
    return np.asarray(entries, dtype=float).reshape(n, q) / _DESIGN_DENOM


def _prior(draw: Any, q: int) -> Any:
    return np.asarray(draw(st.lists(st.floats(*_PRIOR_RANGE, allow_nan=False), min_size=q, max_size=q)))


@st.composite
@_keep_random
def _lowrank_subject(draw: Any, ad: bool = False) -> NoiseSubject:
    n, q = draw(st.sampled_from(AD_SHAPES if ad else SUBJECT_SHAPES))
    seed = draw(st.integers(0, _SEED_MAX))
    if ad:
        top = 1.0 / (2.0 * AD_MARGIN)
        eig = np.asarray(draw(st.lists(st.floats(1.0, top, allow_nan=False), min_size=n, max_size=n)))
        eig[0] = 1.0
        entries = draw(st.lists(st.integers(-_ORTHO_ENTRY, _ORTHO_ENTRY), min_size=n * n, max_size=n * n))
        qm, _ = np.linalg.qr(np.asarray(entries, dtype=float).reshape(n, n))
        base = (qm * eig) @ qm.T
        base = 0.5 * (base + base.T)
        as_map = False
    else:
        base, _ = draw(conditioned_spd(n))
        as_map = draw(st.booleans())
    u = _design(draw, n, q)
    s = _prior(draw, q)
    design: Any = LinearMap.from_dense(jnp.asarray(u)) if as_map else jnp.asarray(u)
    op = LowRankPlusBase(
        base=DenseCovariance.from_matrix(jnp.asarray(base), terms=BASE_TERMS),
        design=design,
        prior_variance=jnp.asarray(s),
        terms=NUISANCE_TERMS,
    )
    cond = float(np.linalg.cond(np.asarray(base) + (u * s) @ u.T))
    inputs = {
        "base": jnp.asarray(base),
        "design": jnp.asarray(u),
        "prior_variance": jnp.asarray(s),
        "as_map": as_map,
        **_vectors(seed, n),
    }
    return NoiseSubject(op, inputs, cond)


SUBJECTS: dict[str, Callable[..., SearchStrategy[NoiseSubject]]] = {KEY: _lowrank_subject}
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


@functools.partial(jax.jit, static_argnames="function")
def _core(a: Any, s: Any, u: Any, x: Any, rhs: Any, key: Any, function: str) -> Any:
    """Jitted evaluation shared by every draw of one shape, so derivative checks compile once per (function, shape)."""
    op = LowRankPlusBase(
        base=DenseCovariance.from_matrix(0.5 * (a + a.T), terms=BASE_TERMS),
        design=u,
        prior_variance=s,
        terms=NUISANCE_TERMS,
    )
    return _call(op, function, {"vec_x": x, "vec_b": rhs, "key": key})


def _lowrank_function(inputs: dict[str, Any], function: str) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    if function not in _FUNCTIONS:
        raise ValueError(f"undeclared function {function!r}; declared: {_FUNCTIONS}")
    u, x, rhs, key = inputs["design"], inputs["vec_x"], inputs["vec_b"], inputs["key"]

    def f(a: Any, s: Any) -> Any:
        return _core(a, s, u, x, rhs, key, function=function)

    return f, (inputs["base"], inputs["prior_variance"])


AD_FUNCTIONS: dict[str, Callable[[dict[str, Any], str], tuple[Callable[..., Any], tuple[Any, ...]]]] = {
    KEY: _lowrank_function
}
"""Entry key to ``(inputs, function) -> (f, theta)``; an undeclared function name raises ``ValueError``."""


def _near_singular(inputs: dict[str, Any], d: float) -> bool:
    """Return True when the base's smallest eigenvalue is below ``d`` times its largest (the sum is then near it)."""
    m = np.asarray(inputs["base"], dtype=float)
    e = np.linalg.eigvalsh(0.5 * (m + m.T))
    return bool(np.min(e) < d * np.max(np.abs(e)))


NON_SMOOTH: dict[str, Callable[[dict[str, Any], float], bool]] = {SINGULAR: _near_singular}
"""True strictly inside relative distance ``d`` of a singular base (the Woodbury sum is singular iff the base is)."""

NON_SMOOTH_ON_SET: dict[str, Callable[[], dict[str, Any]]] = {
    KEY: lambda: {"base": jnp.diag(jnp.asarray([0.0, 1.0, 2.0]))}
}
"""Hand-placed inputs exactly on the singular set (predicate True for any positive distance)."""


def _out(d: float) -> float:
    return d + 100 * unit_roundoff("float64")


NON_SMOOTH_AT_MARGIN: dict[str, Callable[[float], dict[str, Any]]] = {
    KEY: lambda d: {"base": jnp.diag(jnp.asarray([_out(d), 1.0, 1.0]))}
}
"""Closest admissible inputs at relative distance ``d`` from the singular set (predicate False)."""
