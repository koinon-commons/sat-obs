"""Strategies fragment of ``satobs.noise.stratified`` (phase-04 section 10): SUBJECTS, SUBJECTS_AD, NON_SMOOTH.

Also exports AD_FUNCTIONS.

``SUBJECTS[key](ad=False)`` returns a Hypothesis strategy of ``NoiseSubject`` (operator, inputs, target condition
number). A subject is ``marginal_covariance(base, delay)``: a dense SPD base (``noise_scenes.conditioned_spd``,
extreme eigenvalues 1 and ``cond_b``) plus a ``StratifiedDelay`` on six pixels whose heights are a drawn permutation
of fixed fractions of a drawn height scale (distinct, so every order is identifiable). The prior variance of the
``k``-th power column is the drawn fraction in ``[0.01, 1]`` divided by ``scale^(2k)``, so every scaled column has
entries of order 1 and ``cond(C) <= cond_b + n q``; the reported ``cond`` is measured on the dense matrix. Draw shapes
are fixed: non-AD draws use one or two epochs (``n`` 6 or 12); AD draws use two fixed configurations (``AD_CONFIGS``).
The AD function is of the prior variance only (design 5.1), in its scaled form ``s_k scale^(2k)`` so that tangents
are relative: ``AD_FUNCTIONS[key](inputs, function)`` returns ``(f, theta)`` with
``theta = (scaled prior,)``. The non-smooth set is ``min(s_k scale^(2k)) < d max(s_k scale^(2k))`` (prior
variances in scaled units); AD draws keep the ratio above ``AD_MARGIN``. Synthetic data only.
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
from satobs.noise.lowrank import marginal_covariance
from satobs.noise.operator import AbstractNoiseOperator
from satobs.noise.stratified import StratifiedDelay
from satobs.testing.noise_scenes import COND_MAX, conditioned_spd
from satobs.testing.strategies import NON_SMOOTH_MARGIN, ORDERS
from satobs.testing.tolerances import unit_roundoff

__all__ = [
    "AD_CONFIGS",
    "AD_FUNCTIONS",
    "AD_MARGIN",
    "AD_SIZES",
    "BASE_TERMS",
    "COND_BOUND",
    "KEY",
    "NON_SMOOTH",
    "NON_SMOOTH_AT_MARGIN",
    "NON_SMOOTH_ON_SET",
    "SUBJECTS",
    "SUBJECTS_AD",
    "SUBJECT_SIZES",
    "NoiseSubject",
]

KEY = "noise.stratified_delay"
BASE_TERMS = ("turbulent_atmosphere",)
COND_BOUND = COND_MAX
"""Bound on the measured condition number of every non-AD subject (design 5.3)."""
N_PIXEL = 6
HEIGHT_FRACTIONS = (0.1, 0.25, 0.4, 0.55, 0.8, 1.0)
HEIGHT_SCALES = (150.0, 600.0, 2500.0)
"""Test-scene height scales (metres); the fractions are of the scale. Not physical constants."""
NON_AD_EPOCHS = (1, 2)
SUBJECT_SIZES = tuple(e * N_PIXEL for e in NON_AD_EPOCHS)
AD_CONFIGS: tuple[tuple[int, int, str], ...] = ((2, 1, "independent"), (2, 2, "common"))
"""``(n_epoch, order, coupling)`` of the two AD shapes (each distinct shape recompiles the checks)."""
AD_SIZES = tuple(e * N_PIXEL for e, _, _ in AD_CONFIGS)
AD_MARGIN = NON_SMOOTH_MARGIN[max(ORDERS)]
"""Relative distance from the singular set kept by AD draws (the order-2 margin, which dominates order 1)."""
_FUNCTIONS = ("solve", "logdet", "dense")
_MODES = ("jvp", "vjp", "hvp")
SUBJECTS_AD: dict[str, dict[str, tuple[str, ...]]] = {KEY: dict.fromkeys(_FUNCTIONS, _MODES)}
"""Function table of design 5.1: Woodbury over an exact base is an exact path, so all three modes are declared."""
_PRIOR_RANGE = (0.01, 1.0)
_ORTHO_ENTRY = 8  # integer entries of the matrix whose QR factor gives the random orthogonal basis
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


def _ad_base(draw: Any, n: int) -> Any:
    eig = np.asarray(draw(st.lists(st.floats(1.0, 1.0 / (2.0 * AD_MARGIN), allow_nan=False), min_size=n, max_size=n)))
    eig[0] = 1.0
    entries = draw(st.lists(st.integers(-_ORTHO_ENTRY, _ORTHO_ENTRY), min_size=n * n, max_size=n * n))
    qm, _ = np.linalg.qr(np.asarray(entries, dtype=float).reshape(n, n))
    base = (qm * eig) @ qm.T
    return 0.5 * (base + base.T)


@st.composite
@_keep_random
def _delay_subject(draw: Any, ad: bool = False) -> NoiseSubject:
    if ad:
        n_epoch, order, coupling = draw(st.sampled_from(AD_CONFIGS))
    else:
        n_epoch = draw(st.sampled_from(NON_AD_EPOCHS))
        order = draw(st.sampled_from((1, 2)))
        coupling = draw(st.sampled_from(("independent", "common")))
    scale = draw(st.sampled_from(HEIGHT_SCALES))
    fractions = draw(st.permutations(HEIGHT_FRACTIONS))
    seed = draw(st.integers(0, _SEED_MAX))
    n = n_epoch * N_PIXEL
    if ad:  # base eigenvalues in [1, 1 / (2 AD_MARGIN)] (as the low-rank fragment); largest prior 1, rest above margin
        base = _ad_base(draw, n)
        rest = draw(st.lists(st.floats(2.0 * AD_MARGIN, 1.0, allow_nan=False), min_size=order - 1, max_size=order - 1))
        scaled = np.asarray([1.0, *rest])
    else:
        base, _ = draw(conditioned_spd(n))
        scaled = np.asarray(draw(st.lists(st.floats(*_PRIOR_RANGE, allow_nan=False), min_size=order, max_size=order)))
    height = scale * np.asarray(fractions)
    prior = scaled / scale ** (2.0 * np.arange(1, order + 1))
    basis = StratifiedDelay(
        jnp.asarray(height), order=order, n_epoch=n_epoch, coupling=coupling, prior_variance=jnp.asarray(prior)
    )
    op = marginal_covariance(DenseCovariance.from_matrix(jnp.asarray(base), terms=BASE_TERMS), basis)
    design = np.asarray(basis.design())
    cond = float(np.linalg.cond(np.asarray(base) + (design * np.asarray(basis.column_prior_variance())) @ design.T))
    inputs = {
        "base": jnp.asarray(base),
        "height": jnp.asarray(height),
        "basis": basis,
        "design": jnp.asarray(design),
        "prior_variance": jnp.asarray(prior),
        "scale": scale,
        "n_epoch": n_epoch,
        "order": order,
        "coupling": coupling,
        **_vectors(seed, n),
    }
    return NoiseSubject(op, inputs, cond)


SUBJECTS: dict[str, Callable[..., SearchStrategy[NoiseSubject]]] = {KEY: _delay_subject}
"""Entry key to builder; ``builder(ad=True)`` draws away from the declared non-smooth set."""


@functools.partial(jax.jit, static_argnames=("function", "n_epoch", "order", "coupling"))
def _core(
    prior: Any, a: Any, height: Any, x: Any, rhs: Any, *, function: str, n_epoch: int, order: int, coupling: str
) -> Any:
    """Jitted evaluation shared by every draw of one configuration (compiles once per function and shape)."""
    del x
    basis = StratifiedDelay(height, order=order, n_epoch=n_epoch, coupling=coupling, prior_variance=prior)
    op = marginal_covariance(DenseCovariance.from_matrix(a, terms=BASE_TERMS), basis)
    if function == "solve":
        return op.solve(rhs)
    if function == "logdet":
        return op.logdet()
    return op.dense()


def _delay_function(inputs: dict[str, Any], function: str) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    if function not in _FUNCTIONS:
        raise ValueError(f"undeclared function {function!r}; declared: {_FUNCTIONS}")

    powers = 2.0 * np.arange(1, inputs["order"] + 1)
    per_metre = float(inputs["scale"]) ** powers

    def f(scaled: Any) -> Any:
        """Differentiate in the scaled prior: ``prior_variance = scaled / scale^(2k)``."""
        prior = jnp.asarray(scaled) / jnp.asarray(per_metre)
        return _core(
            prior,
            inputs["base"],
            inputs["height"],
            inputs["vec_x"],
            inputs["vec_b"],
            function=function,
            n_epoch=inputs["n_epoch"],
            order=inputs["order"],
            coupling=inputs["coupling"],
        )

    return f, (jnp.asarray(inputs["prior_variance"]) * per_metre,)


AD_FUNCTIONS: dict[str, Callable[[dict[str, Any], str], tuple[Callable[..., Any], tuple[Any, ...]]]] = {
    KEY: _delay_function
}
"""Entry key to ``(inputs, function) -> (f, theta)``; an undeclared function name raises ``ValueError``."""


def _rank_drop(inputs: dict[str, Any], d: float) -> bool:
    """Return True when the smallest scaled prior variance is below ``d`` times the largest (the rank drops at 0)."""
    s = np.asarray(inputs["prior_variance"], dtype=float) * float(inputs.get("scale", 1.0)) ** (
        2.0 * np.arange(1, np.size(inputs["prior_variance"]) + 1)
    )
    return bool(np.min(s) < d * np.max(s))


NON_SMOOTH: dict[str, Callable[[dict[str, Any], float], bool]] = {"prior_variance=0: rank drop": _rank_drop}
"""True strictly inside relative distance ``d`` of ``prior_variance = 0`` (scaled units, relative to the largest)."""

NON_SMOOTH_ON_SET: dict[str, Callable[[], dict[str, Any]]] = {KEY: lambda: {"prior_variance": jnp.asarray([1.0, 0.0])}}
"""Hand-placed inputs exactly on the singular set (predicate True for any positive distance)."""


def _out(d: float) -> float:
    return d + 100 * unit_roundoff("float64")


NON_SMOOTH_AT_MARGIN: dict[str, Callable[[float], dict[str, Any]]] = {
    KEY: lambda d: {"prior_variance": jnp.asarray([1.0, _out(d)])}
}
"""Closest admissible inputs at relative distance ``d`` from the singular set (predicate False)."""
