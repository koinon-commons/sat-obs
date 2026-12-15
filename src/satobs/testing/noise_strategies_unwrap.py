"""Strategies fragment of ``satobs.noise.unwrap`` (phase-04 section 10): SUBJECTS, SUBJECTS_AD, NON_SMOOTH.

Also exports AD_FUNCTIONS and ``build_subject``.

``SUBJECTS[key](ad=False)`` returns a Hypothesis strategy of ``NoiseSubject`` (the mixture, its inputs, the target
condition number of the base). The base is ``sill * R`` with ``R`` a fixed SPD matrix of cond at most ``R_COND_MAX``
and ``sill`` of the order of the squared fraction of a cycle (``SILL_SCALE``), so the cycles are resolvable. The region
layout is one of ``REGIONS`` (fixed shapes through ``st.sampled_from``; each distinct shape recompiles the derivative
checks) with ``K = 1``. ``AD_FUNCTIONS[key](inputs, function)`` returns ``(f, theta)`` for ``log_prob`` with
``theta = (sill / SILL_SCALE, logits)``
(a dimensionless sill, so unit tangents are well scaled); the log prior is ``log_softmax(logits)``, so it stays
normalized under perturbation. Fixed data (the residual, ``R``, the region) are closed over; the region is static.
Synthetic data only; ``WAVELENGTH`` is read from ``reference('sentinel1_cband.wavelength_m')``.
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

from satobs.core import units
from satobs.noise.dense import DenseCovariance
from satobs.noise.unwrap import UnwrapErrorMixture
from satobs.testing.provenance import reference

__all__ = [
    "AD_FUNCTIONS",
    "KEY",
    "NON_SMOOTH",
    "NON_SMOOTH_AT_MARGIN",
    "NON_SMOOTH_ON_SET",
    "REGIONS",
    "SUBJECTS",
    "SUBJECTS_AD",
    "NoiseSubject",
    "build_subject",
]

KEY = "noise.unwrap_mixture"
SINGULAR = "base sill=0: component densities degenerate"
WAVELENGTH = float(reference("sentinel1_cband.wavelength_m").value)  # VERIFIED registry leaf (m)
PHASE_CONVENTION = "phase_increases_with_range"
LOS_SIGN = "away_from_satellite"
MAX_CYCLES = 1
R_COND_MAX = 10.0
REGIONS: tuple[tuple[tuple[int, ...], ...], ...] = (((0, 0, 1, -1),), ((0, 1), (1, 0)))
"""Region layouts (n = 4 each): one interferogram with two slots, and two interferograms with four slots."""
_SEED_MAX = int(np.iinfo(np.int32).max)
_SILL_FRACTION = 0.3  # sd of the base as a fraction of one cycle

_FUNCTIONS = ("log_prob",)
SUBJECTS_AD: dict[str, dict[str, tuple[str, ...]]] = {KEY: dict.fromkeys(_FUNCTIONS, ("jvp", "vjp", "hvp"))}
"""Function table of design 5.1: log_prob in base sill and log prior, all three modes (exact path)."""


def _cycle() -> float:
    return abs(
        float(
            units.phase_to_los(
                jnp.asarray(2.0 * np.pi), WAVELENGTH, phase_convention=PHASE_CONVENTION, los_sign=LOS_SIGN
            )
        )
    )


SILL_SCALE = (_SILL_FRACTION * _cycle()) ** 2
"""Reference scale of the base sill (squared 0.3 cycle in m^2); the degenerate set is sill below ``d SILL_SCALE``."""


class NoiseSubject(NamedTuple):
    """A drawn mixture, the arrays it was built from (``inputs``) and the condition number of the base matrix."""

    operator: UnwrapErrorMixture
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


def _spd(seed: int, n: int) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    w = np.linspace(1.0, R_COND_MAX, n)
    return (q * w) @ q.T, R_COND_MAX


def _mixture(sill: Any, logits: Any, r: Any, region: tuple[tuple[int, ...], ...]) -> UnwrapErrorMixture:
    with jax.ensure_compile_time_eval():  # concrete labels even inside jit (slots are enumerated at construction)
        labels = jnp.asarray(region)
    base = DenseCovariance.from_matrix(0.5 * sill * (r + r.T), terms=("independent_pixel_noise",))
    return UnwrapErrorMixture(
        base=base,
        region=labels,
        max_cycles=MAX_CYCLES,
        cycle_log_prior=jax.nn.log_softmax(logits),
        wavelength=WAVELENGTH,
        phase_convention=PHASE_CONVENTION,
        los_sign=LOS_SIGN,
    )


def build_subject(inputs: dict[str, Any]) -> UnwrapErrorMixture:
    """Build the mixture of a drawn ``inputs`` dict."""
    return _mixture(inputs["sill"], inputs["logits"], inputs["r"], inputs["region"])


@st.composite
@_keep_random
def _unwrap_subject(draw: Any, ad: bool = False) -> NoiseSubject:
    region = draw(st.sampled_from(REGIONS))
    n = len(region) * len(region[0])
    seed = draw(st.integers(0, _SEED_MAX))
    sill_mult = draw(st.floats(4.0, 16.0, allow_nan=False))
    logits = np.log(
        np.asarray(
            draw(
                st.lists(st.floats(0.1, 1.0, allow_nan=False), min_size=2 * MAX_CYCLES + 1, max_size=2 * MAX_CYCLES + 1)
            )
        )
    )
    r, cond = _spd(seed, n)
    rng = np.random.default_rng(seed + 1)
    y = _cycle() * (rng.normal(size=n) * 0.2 + rng.integers(-1, 2, size=n))
    inputs = {
        "sill": jnp.asarray(sill_mult * SILL_SCALE),
        "logits": jnp.asarray(logits),
        "r": jnp.asarray(r),
        "y": jnp.asarray(y),
        "region": region,
        "sill_scale": SILL_SCALE,
    }
    del ad  # the draw range already sits far from the degenerate set (sill at least SILL_SCALE)
    return NoiseSubject(build_subject(inputs), inputs, cond)


SUBJECTS: dict[str, Callable[..., SearchStrategy[NoiseSubject]]] = {KEY: _unwrap_subject}
"""Entry key to builder; ``builder(ad=True)`` draws away from the declared non-smooth set."""


@functools.partial(jax.jit, static_argnames=("region",))
def _core(sill: Any, logits: Any, r: Any, y: Any, region: tuple[tuple[int, ...], ...]) -> Any:
    """Jitted log_prob shared by every draw of one region layout (data as arguments)."""
    return _mixture(sill, logits, r, region).log_prob(y)


def _log_prob_function(inputs: dict[str, Any], function: str) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    if function not in _FUNCTIONS:
        raise ValueError(f"undeclared function {function!r}; declared: {_FUNCTIONS}")
    r, y, region = inputs["r"], inputs["y"], inputs["region"]

    def f(s: Any, logits: Any) -> Any:
        return _core(s * SILL_SCALE, logits, r, y, region=region)

    return f, (inputs["sill"] / SILL_SCALE, inputs["logits"])


AD_FUNCTIONS: dict[str, Callable[[dict[str, Any], str], tuple[Callable[..., Any], tuple[Any, ...]]]] = {
    KEY: _log_prob_function
}
"""Entry key to ``(inputs, function) -> (f, theta)``; an undeclared function name raises ``ValueError``."""


def _degenerate(inputs: dict[str, Any], d: float) -> bool:
    """Return True when the base sill is below ``d`` times its reference scale (strictly inside distance ``d``)."""
    return bool(float(inputs["sill"]) < d * inputs["sill_scale"])


NON_SMOOTH: dict[str, Callable[[dict[str, Any], float], bool]] = {SINGULAR: _degenerate}
"""True strictly inside relative distance ``d`` of sill = 0."""


def _at(sill: float) -> dict[str, Any]:
    r, _ = _spd(0, 4)
    return {
        "sill": jnp.asarray(sill),
        "logits": jnp.zeros(2 * MAX_CYCLES + 1),
        "r": jnp.asarray(r),
        "y": jnp.zeros(4),
        "region": REGIONS[0],
        "sill_scale": SILL_SCALE,
    }


NON_SMOOTH_ON_SET: dict[str, Callable[[], dict[str, Any]]] = {KEY: lambda: _at(0.0)}
"""Hand-placed inputs exactly on the degenerate set."""

NON_SMOOTH_AT_MARGIN: dict[str, Callable[[float], dict[str, Any]]] = {KEY: lambda d: _at(2.0 * d * SILL_SCALE)}
"""Closest admissible inputs at relative distance ``d`` (twice the margin, so the predicate is False)."""
