"""Strategies fragment of ``satobs.noise.compose`` (phase-04 section 10): SUBJECTS, SUBJECTS_AD, NON_SMOOTH.

Also exports AD_FUNCTIONS, NON_SMOOTH_ON_SET, NON_SMOOTH_AT_MARGIN, ``hand_inputs`` and ``solve_rtol``.

``SUBJECTS["noise.composed"](ad=False)`` returns a Hypothesis strategy of ``NoiseSubject`` whose ``operator`` is the
composed ``covariance`` (an ``AbstractNoiseOperator``), ``inputs`` the arrays and choices it was built from (with the
``ComposedNoise`` under ``"composed"``) and ``cond`` the measured condition number. A subject is a spatial and a
temporal ``DenseCovariance`` (random SPD, eigenvalues of each at least its scale) on one of ``SHAPES`` (``n_epoch`` by
four pixels at the corners of a rectangle), optionally a ``DecorrelationNoise`` (``decor``) and optionally the planar
``OrbitalRamp`` and the linear ``StratifiedDelay`` with a common coupling (``nuis``). AD draws use two configurations:
``decor`` without nuisances (the sum, CG solve, first order) and nuisances without ``decor`` (Kronecker plus Woodbury,
exact paths). ``AD_FUNCTIONS[key](inputs, function)`` returns ``(f, theta)`` with ``theta`` the relative factors of the
spatial scale, the temporal scale and the coherence (``decor``) or the nuisance prior variance (``nuis``); fixed data
and the static choices are closed over. Synthetic data only.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax, hypothesis and equinox signatures (docs/decisions/tooling.md)
from __future__ import annotations

import functools
import random
from collections.abc import Callable
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hypothesis import assume
from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from satobs.core.interfaces import StackSpec
from satobs.noise.compose import SINGULAR, ComposedNoise, compose_noise
from satobs.noise.decorrelation import DecorrelationNoise
from satobs.noise.dense import DenseCovariance
from satobs.noise.lowrank import AbstractNuisanceBasis
from satobs.noise.operator import AbstractNoiseOperator, SolveConfig
from satobs.noise.ramp import OrbitalRamp
from satobs.noise.solvers import LogdetProbes
from satobs.noise.stratified import StratifiedDelay
from satobs.testing.strategies import NON_SMOOTH_MARGIN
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
    "hand_inputs",
    "solve_rtol",
]

KEY = "noise.composed"
SHAPES: tuple[tuple[int, int], ...] = ((3, 4), (2, 4))
"""``(n_epoch, n_pixel)`` of the draws: few fixed shapes so jitted evaluators compile once per shape."""
N_PIXEL = 4
AD_MARGIN = NON_SMOOTH_MARGIN[2]
"""Order-2 distance from the declared set kept by AD draws (the dominant margin)."""
COND_BOUND = 1e3
"""Bound on ``cond`` of every subject, sets the CG ``rtol`` of the sum (measured: far below it)."""
_MAX_STEPS = 500
_LAM = 0.056  # synthetic wavelength in metres (any positive number; no physical claim)
_LOOKS = 4
_SCALE = (0.5, 2.0)
_COH = (0.3, 0.8)
_SEED_MAX = int(np.iinfo(np.int32).max)
_RAMP_PRIOR = (0.5, 0.2, 0.3)
_STRAT_PRIOR = (0.4,)
_HEIGHT = (0.0, 1.0, 2.0, 3.0)
_FUNCTIONS = ("dense", "solve", "logdet")
_ALL = ("jvp", "vjp", "hvp")
SUBJECTS_AD: dict[str, dict[str, tuple[str, ...]]] = {KEY: {"dense": _ALL, "logdet": _ALL, "solve": ("jvp", "vjp")}}
"""Design 5.1: dense and the dense-path logdet carry all modes in both AD configurations; solve is CG when a
decorrelation sum is present (first order, hvp undeclared and asserted to raise)."""
_NUISANCE_SETS: tuple[tuple[str, ...], ...] = ((), ("ramp",), ("strat",), ("ramp", "strat"))


class NoiseSubject(NamedTuple):
    """A drawn operator, the arrays and choices it was built from (``inputs``) and its measured condition number."""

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


def solve_rtol() -> float:
    """CG ``rtol`` of every composed subject (``SolveConfig.for_dtype`` at ``COND_BOUND``)."""
    return _config().rtol


def _config() -> SolveConfig:
    return SolveConfig.for_dtype(np.float64, max_steps=_MAX_STEPS, cond_bound=COND_BOUND)


def _spec(n_epoch: int) -> StackSpec:
    pixels = jnp.asarray([[0.0, 0.0], [3.0, 0.0], [0.0, 2.0], [3.0, 2.0]])
    return StackSpec(
        pixels=pixels,
        epochs=jnp.arange(float(n_epoch)),
        mask=jnp.ones((n_epoch, N_PIXEL), dtype=bool),
        los_sign="toward_satellite",
        reference_pixel=-1,
        reference_epoch=-1,
    )


def _spd(seed: int, n: int) -> np.ndarray:
    """Symmetric positive definite matrix with eigenvalues of at least one (Gram matrix over n plus identity)."""
    a = np.random.default_rng(seed).normal(size=(n, n))
    return a @ a.T / n + np.eye(n)


def _nuisances(spec: StackSpec, names: tuple[str, ...], scale: Any) -> tuple[AbstractNuisanceBasis, ...]:
    out: list[AbstractNuisanceBasis] = []
    n_epoch = spec.epochs.shape[0]
    for name in names:
        if name == "ramp":
            prior = scale * jnp.asarray(_RAMP_PRIOR)
            out.append(OrbitalRamp(spec.pixels, order=1, n_epoch=n_epoch, coupling="common", prior_variance=prior))
        else:
            prior = scale * jnp.asarray(_STRAT_PRIOR)
            out.append(
                StratifiedDelay(jnp.asarray(_HEIGHT), order=1, n_epoch=n_epoch, coupling="common", prior_variance=prior)
            )
    return tuple(out)


def _decorrelation(coherence: Any) -> DecorrelationNoise:
    return DecorrelationNoise(
        coherence=coherence,
        looks=_LOOKS,
        wavelength=_LAM,
        model="crb",
        phase_convention="phase_increases_with_range",
        los_sign="toward_satellite",
    )


def _make(inputs: dict[str, Any], a: Any, b: Any, c: Any, d: Any) -> ComposedNoise:
    """Build the composition with relative factors ``a``, ``b`` (scales), ``c`` (coherence), ``d`` (nuisance prior)."""
    n_epoch, n_pixel = inputs["shape"]
    spec = _spec(n_epoch)
    n = n_epoch * n_pixel
    spatial = DenseCovariance.from_matrix(a * jnp.asarray(inputs["S0"]), terms=("turbulent_atmosphere",))
    temporal = DenseCovariance.from_matrix(b * jnp.asarray(inputs["T0"]), terms=("temporal_correlation",))
    decor = _decorrelation(c * jnp.asarray(inputs["coherence"])) if inputs["decor"] else None
    return compose_noise(
        spec,
        spatial=spatial,
        temporal=temporal,
        decorrelation=decor,
        nuisances=_nuisances(spec, inputs["nuis"], d),
        solve_config=_config(),
        probes=LogdetProbes(key=jax.random.key(0), n_probe=4, lanczos_steps=min(n, 8)),
    )


def _call(c: ComposedNoise, function: str, arrays: dict[str, Any]) -> Any:
    if function == "dense":
        return c.covariance.dense()
    if function == "solve":
        return c.covariance.solve(arrays["vec_b"])
    if function == "logdet":
        return c.covariance.logdet()
    raise ValueError(f"undeclared function {function!r}; declared: {_FUNCTIONS}")


@eqx.filter_jit
def _evaluate(spec: tuple[Any, ...], params: tuple[Any, ...], data: dict[str, Any], function: str) -> Any:
    """Compiled per (spec, function); parameters and data are arguments, so draws of one spec do not recompile."""
    shape, decor, nuis = spec
    inputs = {"shape": shape, "decor": decor, "nuis": nuis, **data}
    return _call(_make(inputs, *params), function, data)


def _ad_function(inputs: dict[str, Any], function: str) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    """Return ``(f, theta)`` with ``f`` the declared function of the relative factors, ``theta = (1, ..., 1)``.

    The parameters are the spatial scale, the temporal scale and, with a decorrelation term, the coherence factor, and
    with nuisances, the prior-variance factor (relative factors keep every finite-difference step proportional).
    """
    if function not in _FUNCTIONS:
        raise ValueError(f"undeclared function {function!r}; declared: {_FUNCTIONS}")
    spec = (inputs["shape"], inputs["decor"], inputs["nuis"])
    data = {k: inputs[k] for k in ("S0", "T0", "coherence", "vec_b")}
    free = ("c",) * bool(inputs["decor"]) + ("d",) * bool(inputs["nuis"])

    def f(*theta: Any) -> Any:
        one = jnp.ones(())
        vals = {"a": theta[0], "b": theta[1], "c": one, "d": one} | dict(zip(free, theta[2:], strict=True))
        return _evaluate(spec, (vals["a"], vals["b"], vals["c"], vals["d"]), data, function)

    return f, tuple(jnp.ones(()) for _ in range(2 + len(free)))


AD_FUNCTIONS: dict[str, Callable[[dict[str, Any], str], tuple[Callable[..., Any], tuple[Any, ...]]]] = {
    KEY: _ad_function
}
"""Entry key to ``(inputs, function) -> (f, theta)``; an undeclared function name raises ``ValueError``."""


def _dense_numpy(inputs: dict[str, Any]) -> np.ndarray:
    """Return the dense total covariance of ``inputs`` in numpy (no operator is built, so singular points are fine)."""
    n_epoch, _ = inputs["shape"]
    spec = _spec(n_epoch)
    total = np.kron(np.asarray(inputs["T0"]), np.asarray(inputs["S0"]))
    if inputs["decor"]:
        total = total + np.asarray(_decorrelation(jnp.asarray(inputs["coherence"])).dense())
    for nu in _nuisances(spec, inputs["nuis"], 1.0):
        u = np.asarray(nu.design())
        total = total + (u * np.asarray(nu.column_prior_variance())) @ u.T
    return total


def _near_singular(inputs: dict[str, Any], d: float) -> bool:
    """Return True when the smallest over the largest eigenvalue of the total is below ``d`` (strictly inside)."""
    eig = np.linalg.eigvalsh(_dense_numpy(inputs))
    return bool(eig[0] < d * eig[-1])


NON_SMOOTH: dict[str, Callable[[dict[str, Any], float], bool]] = {SINGULAR: _near_singular}
"""True strictly inside relative distance ``d`` of a singular total covariance (smallest over largest eigenvalue)."""


def hand_inputs(
    *, decor: bool, nuis: tuple[str, ...], shape: tuple[int, int] = SHAPES[1], **over: Any
) -> dict[str, Any]:
    """Deterministic inputs of the given configuration (unit scales, random SPD factors from fixed seeds)."""
    n_epoch, n_pixel = shape
    inputs: dict[str, Any] = {
        "shape": shape,
        "S0": jnp.asarray(_spd(1, n_pixel)),
        "T0": jnp.asarray(_spd(2, n_epoch)),
        "coherence": jnp.asarray(0.3 + 0.5 * np.random.default_rng(3).uniform(size=(n_epoch, n_pixel))),
        "decor": decor,
        "nuis": nuis,
        "vec_b": jax.random.normal(jax.random.key(4), (n_epoch * n_pixel,)),
    }
    return inputs | over


def _on_set(r: float) -> dict[str, Any]:
    """Spatial factor ``diag(1, r, r, r)`` with an identity temporal factor, no decorrelation, no nuisance."""
    n_epoch, n_pixel = SHAPES[1]
    s0 = jnp.diag(jnp.asarray([1.0] + [r] * (n_pixel - 1)))
    return hand_inputs(decor=False, nuis=(), S0=s0, T0=jnp.eye(n_epoch))


NON_SMOOTH_ON_SET: dict[str, Callable[[], dict[str, Any]]] = {KEY: lambda: _on_set(0.0)}
"""Hand-placed inputs exactly on the set (a zero eigenvalue of the spatial factor)."""
NON_SMOOTH_AT_MARGIN: dict[str, Callable[[float], dict[str, Any]]] = {
    KEY: lambda d: _on_set(d + 100 * unit_roundoff("float64"))
}
"""Closest admissible inputs at relative distance ``d`` from the set (predicate False)."""


@st.composite
@_keep_random
def _subject(draw: Any, ad: bool = False) -> NoiseSubject:
    shape = draw(st.sampled_from(SHAPES))
    n_epoch, n_pixel = shape
    if ad:
        decor, nuis = draw(st.sampled_from(((True, ()), (False, ("ramp", "strat")))))
    else:
        decor, nuis = draw(st.booleans()), draw(st.sampled_from(_NUISANCE_SETS))
    seed = draw(st.integers(0, _SEED_MAX))
    rng = np.random.default_rng(seed)
    s0 = draw(st.floats(*_SCALE, allow_nan=False, allow_infinity=False)) * _spd(seed, n_pixel)
    t0 = draw(st.floats(*_SCALE, allow_nan=False, allow_infinity=False)) * _spd(seed + 1, n_epoch)
    coherence = rng.uniform(*_COH, size=(n_epoch, n_pixel))
    inputs: dict[str, Any] = {
        "shape": shape,
        "S0": jnp.asarray(s0),
        "T0": jnp.asarray(t0),
        "coherence": jnp.asarray(coherence),
        "decor": decor,
        "nuis": nuis,
        "vec_b": jax.random.normal(jax.random.key(seed), (n_epoch * n_pixel,)),
    }
    dense = _dense_numpy(inputs)
    cond = float(np.linalg.cond(dense))
    assume(not _near_singular(inputs, 4.0 * AD_MARGIN) and cond <= COND_BOUND)
    composed = _make(inputs, *(jnp.ones(()) for _ in range(4)))
    inputs["composed"] = composed
    return NoiseSubject(composed.covariance, inputs, cond)


SUBJECTS: dict[str, Callable[..., SearchStrategy[NoiseSubject]]] = {KEY: _subject}
"""Registry key to a builder ``ad -> strategy of NoiseSubject`` (n = 12 or 8, shapes in ``SHAPES``)."""
