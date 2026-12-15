"""Strategies fragment of ``satobs.noise.temporal`` (phase-04 section 10): SUBJECTS, SUBJECTS_AD, NON_SMOOTH.

Also exports AD_FUNCTIONS.

``SUBJECTS[key](ad=False)`` returns a Hypothesis strategy of ``NoiseSubject`` (operator, inputs, cond). A
``noise.temporal`` subject has ``n_epoch`` from ``SUBJECT_SIZES`` (at most ``SUBJECT_MAX_N``, so the sample-covariance
check of design 5.3 is affordable), epochs on a strictly increasing day axis (drawn gaps), a drawn sill and a drawn
``tau`` expressed as a multiple ``tau / min_gap`` of the smallest epoch gap. The exponential kernel on a line has a
Markov (tridiagonal) inverse, so its condition number stays moderate for ``tau / min_gap`` up to ``TAU_RATIO_MAX``;
the tests measure it. AD draws keep ``tau / min_gap >= AD_RATIO_MIN``, far above the order-2 margin
``AD_MARGIN`` of the declared set ``tau = 0``, and use few fixed sizes (``AD_SIZES``) so derivative checks compile once
per shape. ``noise.independent_epochs`` subjects are variances with smallest entry at least ``AD_MARGIN`` times the
largest. ``AD_FUNCTIONS[key](inputs, function)`` returns ``(f, theta)``: ``theta = (sill, tau)`` for the temporal
model and ``(variance,)`` for the diagonal; fixed data (epochs, x, b, key) are closed over and epochs are coordinates
(never differentiated). Synthetic data only.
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

from satobs.noise.operator import AbstractNoiseOperator
from satobs.noise.temporal import SINGULAR, TAU_ZERO, IndependentEpochs, TemporalCovariance
from satobs.testing.strategies import NON_SMOOTH_MARGIN, ORDERS
from satobs.testing.tolerances import unit_roundoff

__all__ = [
    "AD_FUNCTIONS",
    "AD_MARGIN",
    "AD_RATIO_MIN",
    "AD_SIZES",
    "KEY_EPOCHS",
    "KEY_TEMPORAL",
    "NON_SMOOTH",
    "NON_SMOOTH_AT_MARGIN",
    "NON_SMOOTH_ON_SET",
    "SUBJECTS",
    "SUBJECTS_AD",
    "SUBJECT_MAX_N",
    "SUBJECT_SIZES",
    "TAU_RATIO_MAX",
    "NoiseSubject",
]

KEY_TEMPORAL = "noise.temporal"
KEY_EPOCHS = "noise.independent_epochs"
SUBJECT_SIZES = (2, 4, 8, 12)
"""Fixed operator sizes of the draws (design 5.3: n <= 12); few shapes so compiled code is reused across examples."""
SUBJECT_MAX_N = max(SUBJECT_SIZES)
AD_SIZES = (3, 5)
"""Epoch counts of AD draws: two fixed shapes, because every distinct shape recompiles the derivative checks."""

AD_MARGIN = NON_SMOOTH_MARGIN[max(ORDERS)]
"""Relative distance from the declared sets kept by AD draws (the order-2 margin, which dominates order 1)."""
AD_RATIO_MIN = 0.25
"""Smallest ``tau / min_gap`` of an AD draw (an off-diagonal at least ``exp(-4)``, far outside the margin)."""
TAU_RATIO_MAX = 50.0
"""Largest ``tau / min_gap`` of any draw (bounds the correlation of neighbours below 1 and so the condition number)."""
_RATIO_MIN = 0.1
_GAP_MIN, _GAP_MAX = 1.0, 40.0  # days between consecutive epochs (test data, not a physical constant)
_START_MIN, _START_MAX = 1.0e4, 3.0e4  # days since the Unix epoch of the first epoch (test data)
_SILL_MIN, _SILL_MAX = 0.25, 4.0
_JUSTIFICATION = "generated test subject"
_FUNCTIONS = ("matvec", "solve", "logdet", "sample", "dense")
_MODES = ("jvp", "vjp", "hvp")
SUBJECTS_AD: dict[str, dict[str, tuple[str, ...]]] = {
    KEY_TEMPORAL: dict.fromkeys(_FUNCTIONS, _MODES),
    KEY_EPOCHS: dict.fromkeys(_FUNCTIONS, _MODES),
}
"""Function table of design 5.1: Cholesky and diagonal paths are exact, so all three modes in (sill, tau), variance."""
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


def _kernel_cond(epochs: Any, sill: float, tau: float) -> float:
    e = np.asarray(epochs, dtype=float)
    k = sill * np.exp(-np.abs(e[:, None] - e[None, :]) / tau)
    w = np.linalg.eigvalsh(k)
    return float(w[-1] / w[0])


@st.composite
@_keep_random
def _temporal_subject(draw: Any, ad: bool = False) -> NoiseSubject:
    n = draw(st.sampled_from(AD_SIZES if ad else SUBJECT_SIZES))
    seed = draw(st.integers(0, _SEED_MAX))
    start = draw(st.floats(_START_MIN, _START_MAX, allow_nan=False))
    gaps = np.asarray(draw(st.lists(st.floats(_GAP_MIN, _GAP_MAX, allow_nan=False), min_size=n - 1, max_size=n - 1)))
    epochs = start + np.concatenate([[0.0], np.cumsum(gaps)])
    ratio = draw(st.floats(AD_RATIO_MIN if ad else _RATIO_MIN, TAU_RATIO_MAX, allow_nan=False))
    sill = draw(st.floats(_SILL_MIN, _SILL_MAX, allow_nan=False))
    tau = ratio * float(np.min(np.diff(epochs)))
    op = TemporalCovariance(epochs=jnp.asarray(epochs), sill=jnp.asarray(sill), tau=jnp.asarray(tau))
    inputs = {"epochs": jnp.asarray(epochs), "sill": jnp.asarray(sill), "tau": jnp.asarray(tau), **_vectors(seed, n)}
    return NoiseSubject(op, inputs, _kernel_cond(epochs, sill, tau))


@st.composite
@_keep_random
def _epochs_subject(draw: Any, ad: bool = False) -> NoiseSubject:
    n = draw(st.sampled_from(AD_SIZES if ad else SUBJECT_SIZES))
    seed = draw(st.integers(0, _SEED_MAX))
    top = 1.0 / (2.0 * AD_MARGIN) if ad else 10.0 ** draw(st.floats(0.0, 6.0))
    var = np.asarray(draw(st.lists(st.floats(1.0, top, allow_nan=False), min_size=n, max_size=n)))
    var[0] = 1.0
    op = IndependentEpochs(variance=jnp.asarray(var), justification=_JUSTIFICATION)
    return NoiseSubject(op, {"variance": jnp.asarray(var), **_vectors(seed, n)}, float(np.max(var) / np.min(var)))


SUBJECTS: dict[str, Callable[..., SearchStrategy[NoiseSubject]]] = {
    KEY_TEMPORAL: _temporal_subject,
    KEY_EPOCHS: _epochs_subject,
}
"""Entry key to builder; ``builder(ad=True)`` draws away from the declared non-smooth sets."""


def _call(op: AbstractNoiseOperator, function: str, x: Any, b: Any, key: Any) -> Any:
    if function == "matvec":
        return op.matvec(x)
    if function == "solve":
        return op.solve(b)
    if function == "logdet":
        return op.logdet()
    if function == "sample":
        return op.sample(key)
    if function == "dense":
        return op.dense()
    raise ValueError(f"undeclared function {function!r}; declared: {_FUNCTIONS}")


@eqx.filter_jit
def _eval_temporal(sill: Any, tau: Any, epochs: Any, x: Any, b: Any, key: Any, function: str) -> Any:
    """Compiled per (shape, function); the data are arguments, so draws of one shape do not recompile."""
    return _call(TemporalCovariance(epochs=epochs, sill=sill, tau=tau), function, x, b, key)


@eqx.filter_jit
def _eval_epochs(variance: Any, x: Any, b: Any, key: Any, function: str) -> Any:
    return _call(IndependentEpochs(variance=variance, justification=_JUSTIFICATION), function, x, b, key)


def _temporal_function(inputs: dict[str, Any], function: str) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    if function not in _FUNCTIONS:
        raise ValueError(f"undeclared function {function!r}; declared: {_FUNCTIONS}")
    e, x, b, key = inputs["epochs"], inputs["vec_x"], inputs["vec_b"], inputs["key"]
    return (lambda s, t: _eval_temporal(s, t, e, x, b, key, function)), (inputs["sill"], inputs["tau"])


def _epochs_function(inputs: dict[str, Any], function: str) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    if function not in _FUNCTIONS:
        raise ValueError(f"undeclared function {function!r}; declared: {_FUNCTIONS}")
    x, b, key = inputs["vec_x"], inputs["vec_b"], inputs["key"]
    return (lambda v: _eval_epochs(v, x, b, key, function)), (inputs["variance"],)


AD_FUNCTIONS: dict[str, Callable[[dict[str, Any], str], tuple[Callable[..., Any], tuple[Any, ...]]]] = {
    KEY_TEMPORAL: _temporal_function,
    KEY_EPOCHS: _epochs_function,
}
"""Entry key to ``(inputs, function) -> (f, theta)``; an undeclared function name raises ``ValueError``."""


def _tau_near_zero(inputs: dict[str, Any], d: float) -> bool:
    """Return True strictly inside ``tau < d * min_gap``: the epochs decouple on the scale of the closest pair."""
    gap = float(np.min(np.diff(np.sort(np.asarray(inputs["epochs"], dtype=float)))))
    return bool(float(inputs["tau"]) < d * gap)


def _variance_near_zero(inputs: dict[str, Any], d: float) -> bool:
    v = np.asarray(inputs["variance"], dtype=float)
    return bool(np.min(v) < d * np.max(np.abs(v)))


NON_SMOOTH: dict[str, Callable[[dict[str, Any], float], bool]] = {
    TAU_ZERO: _tau_near_zero,
    SINGULAR: _variance_near_zero,
}
"""True strictly inside relative distance ``d`` of the set (tau to the smallest gap; variance to the largest)."""

NON_SMOOTH_ON_SET: dict[str, Callable[[], dict[str, Any]]] = {
    KEY_TEMPORAL: lambda: {"epochs": jnp.asarray([0.0, 1.0, 2.0]), "sill": jnp.asarray(1.0), "tau": jnp.asarray(0.0)},
    KEY_EPOCHS: lambda: {"variance": jnp.asarray([0.0, 1.0, 2.0])},
}
"""Hand-placed inputs exactly on the declared set (predicate True for any positive distance)."""


def _out(d: float) -> float:
    return d + 100 * unit_roundoff("float64")


NON_SMOOTH_AT_MARGIN: dict[str, Callable[[float], dict[str, Any]]] = {
    KEY_TEMPORAL: lambda d: {
        "epochs": jnp.asarray([0.0, 1.0, 2.0]),
        "sill": jnp.asarray(1.0),
        "tau": jnp.asarray(_out(d)),
    },
    KEY_EPOCHS: lambda d: {"variance": jnp.asarray([_out(d), 1.0, 1.0])},
}
"""Closest admissible inputs at relative distance ``d`` from the declared set (predicate False)."""
