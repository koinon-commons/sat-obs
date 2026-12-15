"""Hypothesis subjects, AD function table and non-smooth predicates of the turbulence entries (phase-04 design 5, 10).

Fragment of the conductor-assembled ``satobs.testing.noise_strategies``. Exports ``SUBJECTS`` (registry key to a builder
``ad -> SearchStrategy[(instance, inputs, ad_pair)]``, the shape of ``satobs.testing.strategies``), ``SUBJECTS_AD``
(``{entry_key: {function: modes}}``, design 5.1), ``NON_SMOOTH`` (exact ``non_smooth`` string to
``predicate(inputs, d)``, True strictly inside distance ``d`` of the set) and ``NON_SMOOTH_ON_SET`` (hand-placed
inputs on each set).

Drawn configurations come from ``satobs.testing.noise_scenes`` (n at most ``MAX_N``, ranges 0.25 to 4 pixel spacings),
so cond(C) stays far below ``COND_MAX`` by construction (measured in the unit tests). Inputs dict keys: ``sill``,
``range_``, ``spacing``, ``family``, ``nu``, ``n_epoch``, ``grid`` (None for points), ``x``, ``b``, ``w`` (drawn
vectors) and ``key``. With ``ad=True`` inputs stay at least ``NON_SMOOTH_MARGIN[2]`` from every declared set, the
grid draws also keep the circulant embedding nonnegative definite so that ``sample`` is differentiable.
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

from satobs.geometry.grid import RegularGrid
from satobs.noise.operator import AbstractNoiseOperator, SolveConfig
from satobs.noise.solvers import LogdetProbes
from satobs.noise.turbulence import (
    TURBULENCE_NON_SMOOTH,
    TurbulenceOnGrid,
    TurbulenceOnPoints,
    embedding_eigenvalues,
)
from satobs.testing.noise_scenes import DrawSpec
from satobs.testing.strategies import NON_SMOOTH_MARGIN
from satobs.testing.tolerances import unit_roundoff

__all__ = [
    "AD_FUNCTIONS",
    "NON_SMOOTH",
    "NON_SMOOTH_AT_MARGIN",
    "NON_SMOOTH_ON_SET",
    "SUBJECTS",
    "SUBJECTS_AD",
    "NoiseSubject",
]

_S_SILL, _S_RANGE, _S_EMBED = TURBULENCE_NON_SMOOTH
_KEYS = ("noise.turbulence_grid", "noise.turbulence_points")
_FIRST_AND_REVERSE = ("jvp", "vjp")
_ALL = ("jvp", "vjp", "hvp")
SUBJECTS_AD: dict[str, dict[str, tuple[str, ...]]] = {
    key: {"matvec": _ALL, "solve": _FIRST_AND_REVERSE, "logdet": _FIRST_AND_REVERSE, "sample": _ALL} for key in _KEYS
}
"""Differentiated functions per entry and their declared modes (design 5.1: CG solve and SLQ logdet are first order)."""

_MAX_STEPS = 500  # algorithmic cap of every iterative grid operator (design 3.2a)
_COND_BOUND = 1e3  # a bound on cond(C) of every drawn subject (draws above it are rejected), so rtol is 1.1e-10
_N_PROBE = 16
# Matern nu = 1/2 is the exponential kernel (tested bit for bit in the unit tests), so it is not a separate subject
_KERNELS: tuple[tuple[str, float], ...] = (("exponential", 0.5), ("matern", 1.5), ("matern", 2.5))
_AD_MARGIN = NON_SMOOTH_MARGIN[2]
_SHRINK = 0.75  # factor applied to range_ until the embedding is nonnegative definite (deterministic, no rejection)
_MAX_SHRINK = 6
_SPEC = DrawSpec(max_n=36, max_epochs=2, range_spacings=(0.25, 4.0), sill=(0.25, 4.0), nugget_ratio_max=0.0)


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


# --------------------------------------------------------------------------- non-smooth predicates


def _embedding_gap(inputs: dict[str, Any]) -> float:
    """Smallest embedding eigenvalue divided by the sill (negative when not nonnegative definite); +inf for points."""
    grid = inputs.get("grid")
    if grid is None:
        return float("inf")
    lam = embedding_eigenvalues(
        grid, jnp.asarray(inputs["sill"]), jnp.asarray(inputs["range_"]), family=inputs["family"], nu=inputs["nu"]
    )
    return float(jnp.min(lam)) / float(inputs["sill"])


NON_SMOOTH: dict[str, Callable[[dict[str, Any], float], bool]] = {
    _S_SILL: lambda i, d: abs(float(i["sill"])) < d,
    _S_RANGE: lambda i, d: abs(float(i["range_"])) / float(i["spacing"]) < d,
    _S_EMBED: lambda i, d: _embedding_gap(i) < d,
}
"""Exclusion predicates keyed by the exact ``non_smooth`` strings (sill in its own unit, range in pixel spacings)."""


def _on_set(**over: Any) -> dict[str, Any]:
    grid = RegularGrid(x0=0.0, y0=0.0, dx=1.0, dy=-1.0, nx=6, ny=6, crs="EPSG:32631")
    base = {"sill": 1.0, "range_": 1.0, "spacing": 1.0, "family": "exponential", "nu": 0.5, "n_epoch": 1, "grid": grid}
    return {**base, **over}


NON_SMOOTH_ON_SET: dict[str, Callable[[], dict[str, Any]]] = {
    _S_SILL: lambda: _on_set(sill=0.0),
    _S_RANGE: lambda: _on_set(range_=0.0),
    _S_EMBED: lambda: _on_set(
        family="matern", nu=2.5, range_=20.0
    ),  # embedding eigenvalues of a smooth long-range kernel
}
"""Hand-placed inputs on each declared set (the long-range Matern 5/2 embedding is indefinite, gap below 0)."""


# --------------------------------------------------------------------------- subjects

GRID_SHAPE = (3, 4)  # fixed shapes keep the jitted evaluators at one compilation per kernel and function
POINTS_COUNT = 12
_FUNCTIONS = ("matvec", "solve", "logdet", "sample")
_SEED_MAX = int(np.iinfo(np.int32).max)
_JITTER = 0.3  # points sit within this fraction of a unit lattice spacing of their lattice site (min separation 0.4)


class NoiseSubject(NamedTuple):
    """A drawn operator, the arrays and parameters it was built from (``inputs``) and its measured condition number."""

    operator: AbstractNoiseOperator
    inputs: dict[str, Any]
    cond: float


def _grid_of(shape: tuple[int, int], spacing: float) -> RegularGrid:
    return RegularGrid(x0=0.0, y0=0.0, dx=spacing, dy=-spacing, nx=shape[1], ny=shape[0], crs="EPSG:32631")


def _make(inputs: dict[str, Any], sill: Any, range_: Any) -> AbstractNoiseOperator:
    """Build the operator of ``inputs`` with the given (possibly traced) ``sill`` and ``range_``."""
    grid = inputs["grid"]
    n = inputs["n_epoch"] * (grid.ny * grid.nx if grid is not None else len(inputs["points"]))
    common: dict[str, Any] = {
        "sill": sill,
        "range_": range_,
        "family": inputs["family"],
        "nu": inputs["nu"],
        "n_epoch": inputs["n_epoch"],
        "solve_config": SolveConfig.for_dtype(np.float64, max_steps=_MAX_STEPS, cond_bound=_COND_BOUND),
        "probes": LogdetProbes(key=jax.random.key(0), n_probe=_N_PROBE, lanczos_steps=n),
    }
    if inputs["grid"] is not None:
        return TurbulenceOnGrid(grid=inputs["grid"], **common)
    return TurbulenceOnPoints(points=inputs["points"], block_rows=inputs["block_rows"], **common)


def _call(op: AbstractNoiseOperator, function: str, inputs: dict[str, Any]) -> Any:
    if function == "matvec":
        return op.matvec(inputs["vec_x"])
    if function == "solve":
        return op.solve(inputs["vec_b"])
    if function == "logdet":
        return op.logdet()
    if function == "sample":
        return op.sample(inputs["key"])
    raise ValueError(f"undeclared function {function!r}; declared: {_FUNCTIONS}")


@eqx.filter_jit
def _evaluate(spec: tuple[Any, ...], sill: Any, range_: Any, arrays: dict[str, Any], function: str) -> Any:
    """Compiled per (spec, function); parameters and data are arguments, so draws do not recompile."""
    grid, family, nu, n_epoch, block_rows = spec
    inputs = {"grid": grid, "family": family, "nu": nu, "n_epoch": n_epoch, "block_rows": block_rows, **arrays}
    return _call(_make(inputs, sill, range_), function, arrays)


def _spec(inputs: dict[str, Any]) -> tuple[Any, ...]:
    return (inputs["grid"], inputs["family"], inputs["nu"], inputs["n_epoch"], inputs.get("block_rows"))


def _arrays(inputs: dict[str, Any]) -> dict[str, Any]:
    out = {k: inputs[k] for k in ("vec_x", "vec_b", "key")}
    if inputs["grid"] is None:
        out["points"] = inputs["points"]
    return out


def _ad_function(inputs: dict[str, Any], function: str) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    """Return ``(f, theta)`` with ``f(sill, range_)`` the declared function and ``theta`` the drawn parameters."""
    if function not in _FUNCTIONS:
        raise ValueError(f"undeclared function {function!r}; declared: {_FUNCTIONS}")
    spec, arrays = _spec(inputs), _arrays(inputs)

    def f(sill: Any, range_: Any) -> Any:
        return _evaluate(spec, sill, range_, arrays, function)

    return f, (jnp.asarray(inputs["sill"]), jnp.asarray(inputs["range_"]))


_AdFunction = Callable[[dict[str, Any], str], tuple[Callable[..., Any], tuple[Any, ...]]]
AD_FUNCTIONS: dict[str, _AdFunction] = dict.fromkeys(_KEYS, _ad_function)
"""Entry key to ``(inputs, function) -> (f, theta)``; an undeclared function name raises ``ValueError``."""


def _vectors(seed: int, n: int) -> dict[str, Any]:
    key = jax.random.key(seed)
    return {f"vec_{name}": jax.random.normal(jax.random.fold_in(key, i), (n,)) for i, name in enumerate("xb")} | {
        "key": jax.random.fold_in(key, 2)
    }


def _inputs(draw: Any, grid: RegularGrid | None, points: Any, n: int, ad: bool) -> dict[str, Any]:
    family, nu = draw(st.sampled_from(_KERNELS))
    lo, hi = _SPEC.range_spacings
    sill = draw(st.floats(*_SPEC.sill, allow_nan=False, allow_infinity=False))
    range_ = draw(st.floats(lo, hi, allow_nan=False, allow_infinity=False))
    inputs: dict[str, Any] = {
        "sill": sill,
        "range_": range_,
        "spacing": 1.0,
        "family": family,
        "nu": nu,
        "n_epoch": 1,
        "grid": grid,
        "points": points,
        "block_rows": 5,
        **_vectors(draw(st.integers(0, _SEED_MAX)), n),
    }
    for _ in range(_MAX_SHRINK):  # keep the minimal embedding nonnegative definite so that sample is defined
        if _embedding_gap(inputs) > _AD_MARGIN:
            break
        inputs["range_"] *= _SHRINK
    assume(_embedding_gap(inputs) > _AD_MARGIN)
    if ad:
        for name in (_S_SILL, _S_RANGE):
            assume(not NON_SMOOTH[name](inputs, _AD_MARGIN))
    return inputs


def _subject(inputs: dict[str, Any]) -> NoiseSubject:
    op = _make(inputs, jnp.asarray(inputs["sill"]), jnp.asarray(inputs["range_"]))
    cond = float(np.linalg.cond(np.asarray(op.dense())))
    assume(cond <= _COND_BOUND)
    return NoiseSubject(op, inputs, cond)


@st.composite
@_keep_random
def _b_grid(draw: Any, ad: bool = False) -> NoiseSubject:
    grid = _grid_of(GRID_SHAPE, 1.0)
    return _subject(_inputs(draw, grid, None, GRID_SHAPE[0] * GRID_SHAPE[1], ad))


@st.composite
@_keep_random
def _b_points(draw: Any, ad: bool = False) -> NoiseSubject:
    side = 4
    jit = np.asarray(draw(st.lists(st.floats(-_JITTER, _JITTER), min_size=2 * POINTS_COUNT, max_size=2 * POINTS_COUNT)))
    lattice = np.array([(i % side, i // side) for i in range(POINTS_COUNT)], dtype=float)
    pts = jnp.asarray(lattice + jit.reshape(POINTS_COUNT, 2))
    return _subject(_inputs(draw, None, pts, POINTS_COUNT, ad))


SUBJECTS: dict[str, Callable[..., SearchStrategy[NoiseSubject]]] = {
    "noise.turbulence_grid": _b_grid,
    "noise.turbulence_points": _b_points,
}
"""Registry key to a builder ``ad -> strategy of NoiseSubject`` (fixed shapes: 3 by 4 grid, 12 points, one epoch)."""


def _out(d: float) -> float:
    return d + 100 * unit_roundoff("float64")


def _at_margin(**over: Any) -> dict[str, Any]:
    return _on_set(**{"sill": 1.0, "range_": 1.0, **over})


NON_SMOOTH_AT_MARGIN: dict[str, Callable[[float], dict[str, Any]]] = {
    _S_SILL: lambda d: _at_margin(sill=_out(d)),
    _S_RANGE: lambda d: _at_margin(range_=_out(d)),
    _S_EMBED: lambda d: _at_margin(),  # exponential at range 1: smallest embedding eigenvalue far above any margin
}
"""Closest admissible inputs at distance ``d`` from each declared set, keyed by the ``non_smooth`` string."""
