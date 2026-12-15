"""Strategies fragment of ``satobs.noise.sumcov`` (phase-04 section 10): SUBJECTS, SUBJECTS_AD, NON_SMOOTH.

Also exports AD_FUNCTIONS, NON_SMOOTH_ON_SET and NON_SMOOTH_AT_MARGIN.

``SUBJECTS["noise.sum"](ad=False)`` returns a Hypothesis strategy of ``NoiseSubject`` (operator, inputs, cond).
A subject is the regime-(i) sum of design 3.2a: a ``TurbulenceOnGrid`` (exponential, Matern 3/2 or 5/2, range 0.25
to 4 spacings, sill ``_SILL``) plus a named ``IndependentPixelNoise`` with a layout (a nugget of ``nugget / sill``
between ``RATIO_MIN`` and 1, so the spectrum is bounded below), on one of ``SHAPES`` (all of size ``SUBJECT_SIZE``: a
3 by 4 grid with one epoch, a 3 by 2 grid with two epochs). The preconditioner is ``circulant_sum`` or ``none``
(drawn). The condition number is bounded by construction: ``lambda_max(C_turbulence) <= n sill`` so
``cond <= 1 + n / RATIO_MIN``; measured in the unit tests. AD draws use the first shape only, ``circulant_sum`` only
and ``nugget / sill >= AD_RATIO_MIN`` (far above the order-2 margin), and keep the circulant embedding of the
turbulence term nonnegative definite so that ``sample`` is differentiable.
``AD_FUNCTIONS[key](inputs, function)`` returns ``(f, theta)`` with ``theta = (1, 1, 1)``, the relative factors of the
drawn ``(sill, range_, nugget)``; fixed data (x, b, key) and the static configuration are closed over.
Synthetic data only.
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
from satobs.noise.dense import IndependentPixelNoise
from satobs.noise.operator import AbstractNoiseOperator, SolveConfig
from satobs.noise.solvers import LogdetProbes
from satobs.noise.sumcov import SINGULAR, SumCovariance
from satobs.noise.turbulence import TurbulenceOnGrid, embedding_eigenvalues
from satobs.testing.strategies import NON_SMOOTH_MARGIN
from satobs.testing.tolerances import unit_roundoff

__all__ = [
    "AD_FUNCTIONS",
    "AD_MARGIN",
    "AD_RATIO_MIN",
    "COND_BOUND",
    "KEY",
    "NON_SMOOTH",
    "NON_SMOOTH_AT_MARGIN",
    "NON_SMOOTH_ON_SET",
    "RATIO_MIN",
    "SHAPES",
    "SUBJECTS",
    "SUBJECTS_AD",
    "SUBJECT_SIZE",
    "NoiseSubject",
]

KEY = "noise.sum"
SHAPES: tuple[tuple[int, int, int], ...] = ((1, 3, 4), (2, 3, 2))
"""``(n_epoch, ny, nx)`` of the draws: few fixed shapes so jitted evaluators compile once per shape."""
SUBJECT_SIZE = 12
"""Operator size of every shape (design 5.3: n <= 12 for the sample-covariance check)."""
RATIO_MIN = 1e-2
"""Smallest ``nugget / sill`` of a draw (design 3.2a regime (i): variance at least 1e-2 of the turbulence sill)."""
AD_MARGIN = NON_SMOOTH_MARGIN[2]
"""Order-2 distance from the declared set kept by AD draws (the dominant margin)."""
AD_RATIO_MIN = 0.25
"""Smallest ``nugget / sill`` of an AD draw: far above the singular-set margin, and it keeps the third derivative of
logdet in the relative nugget (order ``ratio^-3``) small enough that the second-order finite-difference check of
``check_grads`` (step ``u^(1/4)``) stays inside its tolerance (ratio 0.05 failed at 1.2e-5 against 1e-5)."""
COND_BOUND = 1.5e3
"""Bound on ``cond(C)`` of every subject: ``1 + n / RATIO_MIN = 1201`` by construction; sets the CG ``rtol``."""
_MAX_STEPS = 500  # algorithmic cap of every iterative grid operator (design 3.2a)
_N_PROBE = 16
_KERNELS: tuple[tuple[str, float], ...] = (("exponential", 0.5), ("matern", 1.5), ("matern", 2.5))
_SILL = (0.25, 4.0)
_RANGE = (0.25, 4.0)  # pixel spacings (numerical domain of the draw, not a physical constant)
_SHRINK = 0.75
_MAX_SHRINK = 6
_SEED_MAX = int(np.iinfo(np.int32).max)
_JUSTIFICATION = "generated test subject"
_FUNCTIONS = ("matvec", "solve", "logdet", "sample", "dense")
_ALL = ("jvp", "vjp", "hvp")
SUBJECTS_AD: dict[str, dict[str, tuple[str, ...]]] = {
    KEY: {"matvec": _ALL, "sample": _ALL, "dense": _ALL, "logdet": _ALL, "solve": ("jvp", "vjp")}
}
"""Design 5.1: exact paths (matvec, sample, dense, the dense logdet at n <= DENSE_LIMIT) carry all three modes;
solve is always CG, so jvp and vjp only (hvp is undeclared and asserted to raise)."""


class NoiseSubject(NamedTuple):
    """A drawn operator, the arrays and parameters it was built from (``inputs``) and its measured condition number."""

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


def _grid_of(ny: int, nx: int) -> RegularGrid:
    return RegularGrid(x0=0.0, y0=0.0, dx=1.0, dy=-1.0, nx=nx, ny=ny, crs="EPSG:32631")


def _make(inputs: dict[str, Any], sill: Any, range_: Any, nugget: Any) -> SumCovariance:
    """Build the sum of ``inputs`` with the given (possibly traced) ``sill``, ``range_`` and ``nugget`` variance."""
    n_epoch, ny, nx = inputs["shape"]
    n = n_epoch * ny * nx
    config = SolveConfig.for_dtype(np.float64, max_steps=_MAX_STEPS, cond_bound=COND_BOUND)
    probes = LogdetProbes(key=jax.random.key(0), n_probe=_N_PROBE, lanczos_steps=n)
    turbulence = TurbulenceOnGrid(
        grid=_grid_of(ny, nx),
        sill=sill,
        range_=range_,
        family=inputs["family"],
        nu=inputs["nu"],
        n_epoch=n_epoch,
        solve_config=config,
        probes=probes,
    )
    nug = IndependentPixelNoise(variance=nugget * jnp.ones(n), justification=_JUSTIFICATION, layout=(n_epoch, ny, nx))
    return SumCovariance(terms=(turbulence, nug), preconditioner=inputs["precond"], solve_config=config, probes=probes)


def _call(op: AbstractNoiseOperator, function: str, arrays: dict[str, Any]) -> Any:
    if function == "matvec":
        return op.matvec(arrays["vec_x"])
    if function == "solve":
        return op.solve(arrays["vec_b"])
    if function == "logdet":
        return op.logdet()
    if function == "sample":
        return op.sample(arrays["key"])
    if function == "dense":
        return op.dense()
    raise ValueError(f"undeclared function {function!r}; declared: {_FUNCTIONS}")


@eqx.filter_jit
def _evaluate(spec: tuple[Any, ...], sill: Any, range_: Any, nugget: Any, arrays: dict[str, Any], function: str) -> Any:
    """Compiled per (spec, function); parameters and data are arguments, so draws of one spec do not recompile."""
    shape, family, nu, precond = spec
    inputs = {"shape": shape, "family": family, "nu": nu, "precond": precond}
    return _call(_make(inputs, sill, range_, nugget), function, arrays)


def _ad_function(inputs: dict[str, Any], function: str) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    """Return ``(f, theta)`` with ``f(a, b, c)`` the declared function of ``(a sill, b range_, c nugget)``.

    ``theta = (1, 1, 1)``.

    The parameters are RELATIVE (multiplicative factors at 1): the curvature scale of the kernel and of the nugget
    is the parameter itself (``logdet`` has third derivative of order ``1 / nugget^3``), so absolute finite-difference
    steps of ``check_grads`` would leave the asymptotic regime at small ``nugget``; relative steps do not.
    """
    if function not in _FUNCTIONS:
        raise ValueError(f"undeclared function {function!r}; declared: {_FUNCTIONS}")
    spec = (inputs["shape"], inputs["family"], inputs["nu"], inputs["precond"])
    arrays = {k: inputs[k] for k in ("vec_x", "vec_b", "key")}

    base = tuple(jnp.asarray(inputs[k]) for k in ("sill", "range_", "nugget"))

    def f(a: Any, b: Any, c: Any) -> Any:
        return _evaluate(spec, base[0] * a, base[1] * b, base[2] * c, arrays, function)

    return f, tuple(jnp.ones_like(t) for t in base)


AD_FUNCTIONS: dict[str, Callable[[dict[str, Any], str], tuple[Callable[..., Any], tuple[Any, ...]]]] = {
    KEY: _ad_function
}
"""Entry key to ``(inputs, function) -> (f, theta)``; an undeclared function name raises ``ValueError``."""


def _vectors(seed: int, n: int) -> dict[str, Any]:
    key = jax.random.key(seed)
    return {f"vec_{name}": jax.random.normal(jax.random.fold_in(key, i), (n,)) for i, name in enumerate("xb")} | {
        "key": jax.random.fold_in(key, 2)
    }


def _embedding_gap(inputs: dict[str, Any]) -> float:
    """Smallest embedding eigenvalue of the turbulence term over its sill (negative when not nonnegative definite)."""
    _, ny, nx = inputs["shape"]
    lam = embedding_eigenvalues(
        _grid_of(ny, nx),
        jnp.asarray(inputs["sill"]),
        jnp.asarray(inputs["range_"]),
        family=inputs["family"],
        nu=inputs["nu"],
    )
    return float(jnp.min(lam)) / float(inputs["sill"])


def _near_singular(inputs: dict[str, Any], d: float) -> bool:
    """Return True strictly inside relative distance ``d`` of ``nugget = 0``."""
    return float(inputs["nugget"]) < d * float(inputs["sill"])


NON_SMOOTH: dict[str, Callable[[dict[str, Any], float], bool]] = {SINGULAR: _near_singular}
"""True strictly inside relative distance ``d`` of the set (nugget variance to the sill)."""


def _on_set(**over: Any) -> dict[str, Any]:
    return {"shape": SHAPES[0], "family": "exponential", "nu": 0.5, "sill": 1.0, "range_": 1.0, "nugget": 0.0} | over


NON_SMOOTH_ON_SET: dict[str, Callable[[], dict[str, Any]]] = {KEY: lambda: _on_set(nugget=0.0)}
"""Hand-placed inputs exactly on the declared set (zero nugget)."""


def _out(d: float) -> float:
    return d + 100 * unit_roundoff("float64")


NON_SMOOTH_AT_MARGIN: dict[str, Callable[[float], dict[str, Any]]] = {KEY: lambda d: _on_set(nugget=_out(d))}
"""Closest admissible inputs at relative distance ``d`` from the declared set (predicate False)."""


@st.composite
@_keep_random
def _subject(draw: Any, ad: bool = False) -> NoiseSubject:
    shape = SHAPES[0] if ad else draw(st.sampled_from(SHAPES))
    family, nu = draw(st.sampled_from(_KERNELS))
    sill = draw(st.floats(*_SILL, allow_nan=False, allow_infinity=False))
    range_ = draw(st.floats(*_RANGE, allow_nan=False, allow_infinity=False))
    ratio = draw(st.floats(AD_RATIO_MIN if ad else RATIO_MIN, 1.0, allow_nan=False, allow_infinity=False))
    precond = "circulant_sum" if ad else draw(st.sampled_from(("circulant_sum", "none")))
    inputs: dict[str, Any] = {
        "shape": shape,
        "family": family,
        "nu": nu,
        "sill": sill,
        "range_": range_,
        "nugget": ratio * sill,
        "ratio": ratio,
        "precond": precond,
        **_vectors(draw(st.integers(0, _SEED_MAX)), SUBJECT_SIZE),
    }
    for _ in range(_MAX_SHRINK):  # keep the embedding nonnegative definite so that sample is defined
        if _embedding_gap(inputs) > AD_MARGIN:
            break
        inputs["range_"] *= _SHRINK
    assume(_embedding_gap(inputs) > AD_MARGIN)
    op = _make(inputs, jnp.asarray(inputs["sill"]), jnp.asarray(inputs["range_"]), jnp.asarray(inputs["nugget"]))
    return NoiseSubject(op, inputs, float(np.linalg.cond(np.asarray(op.dense()))))


SUBJECTS: dict[str, Callable[..., SearchStrategy[NoiseSubject]]] = {KEY: _subject}
"""Registry key to a builder ``ad -> strategy of NoiseSubject`` (n = 12, shapes in ``SHAPES``)."""
