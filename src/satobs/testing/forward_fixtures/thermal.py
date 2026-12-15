"""Fixture module for ``forward.thermal_deck`` (design phase-03 sections 2.5 and 10); exports ``FIXTURE``.

Strategies draw the expansion coefficient as a multiple of the registry leaf ``thermal_expansion_steel_concrete.
steel_per_k`` (read through ``reference``), the fixed bearing and the points on a dyadic grid (multiples of 2^-4 m, so
that reflections through the bearing are exact in float64), an axis azimuth and a temperature table whose knots are a
whole number of days apart. The temperature table, azimuth and draw ranges are test inputs, not model constants.

The only non-smooth set is the table knots, a kink in time. Derivatives are taken with respect to ``params`` only and
time is never differentiated, so the AD margin from that set is 0 (stated, not tuned). The analytic scene computes the
exact line of sight ``sigma g . u`` from the closed form with ``numpy`` (``np.interp``, ``np.sin``, ``np.cos``) and the
Phase 01 D1 vector, independent of the model code. The invariant checkers dispatch on ``metadata.key`` and raise
``ValueError`` for any other key.

No error terms included: deterministic prediction, arrays only.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# why: partially Unknown jax.numpy and hypothesis signatures (docs/decisions/tooling.md)
from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np
from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from satobs.core.interfaces import Provenance
from satobs.forward.thermal import ThermalDeck
from satobs.geometry import conventions
from satobs.obs.stack import EnuStack
from satobs.registry.entry import ModelEntry
from satobs.testing.forward_fixtures.spec import ForwardFixture
from satobs.testing.provenance import reference
from satobs.testing.scenes import Scene
from satobs.testing.strategies import Subject, keep_random
from satobs.testing.tolerances import assert_array_roundoff

__all__ = ["FIXTURE", "NON_SMOOTH_KNOTS", "default_model", "thermal_deck_scene"]

_DTYPE = jnp.float64
_KEY = "forward.thermal_deck"
NON_SMOOTH_KNOTS = ThermalDeck.metadata.non_smooth[0]
_ALPHA_LEAF = "thermal_expansion_steel_concrete.steel_per_k"
_Q = 2.0**-4  # dyadic grid step (m)
_E_MAX = 1600  # grid half-extent in steps of _Q: +-100 m
_N_OPS = 8
_DEFAULT_KNOTS = np.array([0.0, 30.0, 60.0, 90.0])  # days
_DEFAULT_VALUES = np.array([0.0, 12.0, 4.0, 20.0])  # kelvin differences only
_DEFAULT_T_REF = 2.0
_DEFAULT_AZIMUTH = 0.6  # rad


def default_model(azimuth: float = _DEFAULT_AZIMUTH) -> ThermalDeck:
    """Return a deck with the default four-knot table, ``t_ref = 2`` and the given axis azimuth (radians)."""
    return ThermalDeck(
        temp_times=jnp.asarray(_DEFAULT_KNOTS),
        temp_values=jnp.asarray(_DEFAULT_VALUES),
        t_ref=jnp.asarray(_DEFAULT_T_REF),
        axis_azimuth=jnp.asarray(azimuth),
    )


def entry_factory() -> ModelEntry:
    """Build the registry entry (kind ``forward_model``)."""
    return ModelEntry(metadata=ThermalDeck.metadata, kind="forward_model", target=ThermalDeck)


def params_strategy() -> SearchStrategy[Any]:
    """Draw ``(alpha, e_fix, n_fix)``: alpha as 0.25 to 2.5 times the registry steel value, bearing within +-50 m."""
    scale = st.integers(1, 10).map(lambda i: i * 0.25)
    grid = st.integers(-_E_MAX // 2, _E_MAX // 2).map(lambda i: i * _Q)
    return st.tuples(scale, grid, grid).map(
        lambda t: jnp.asarray([t[0] * reference(_ALPHA_LEAF).value, t[1], t[2]], dtype=_DTYPE)
    )


def points_strategy() -> SearchStrategy[Any]:
    """Draw ``(point, 3)`` (east, north, height) points on the dyadic grid within +-100 m, height 0 to 8 m."""
    grid = st.integers(-_E_MAX, _E_MAX).map(lambda i: i * _Q)
    pt = st.tuples(grid, grid, st.integers(0, 128).map(lambda i: i * _Q))
    return st.lists(pt, min_size=1, max_size=8).map(lambda ps: jnp.asarray(ps, dtype=_DTYPE))


def on_table_knot(inputs: dict[str, Any], d: float) -> bool:
    """Return True if any time lies within ``d`` days (inclusive) of a temperature-table knot."""
    knots = np.asarray(inputs.get("temp_times", _DEFAULT_KNOTS), dtype=float)
    times = np.asarray(inputs["times"], dtype=float)
    return bool(np.any(np.abs(times[:, None] - knots[None, :]) <= d))


def ad_margin(non_smooth: str, k: int) -> float:
    """Return the margin from the declared set at derivative order ``k`` (days): 0 for the table knots.

    The knots are kinks in time only; derivatives are with respect to ``params`` and the map is exactly bilinear in
    them at every time, so no margin is needed (logged in ``docs/design/phase-03-measurements/thermal.md``).
    """
    if non_smooth != NON_SMOOTH_KNOTS:
        raise KeyError(f"not a declared non-smooth set of {_KEY}: {non_smooth!r}")
    if k not in (0, 1, 2):
        raise ValueError(f"derivative order k={k}; the declared AD orders are 0, 1, 2")
    return 0.0


@st.composite
@keep_random
def _subject_inputs(draw: Any, ad: bool) -> Subject:
    params, params2 = draw(params_strategy()), draw(params_strategy())
    points = draw(points_strategy())
    gaps = draw(st.lists(st.integers(1, 30), min_size=1, max_size=5))
    knots = np.concatenate([[0.0], np.cumsum(np.asarray(gaps, dtype=float))])
    values = np.asarray(draw(st.lists(st.integers(-640, 640), min_size=len(knots), max_size=len(knots))), dtype=float)
    t_ref = draw(st.integers(-640, 640)) * _Q
    azimuth = draw(st.integers(0, 628)) / 100.0
    model = ThermalDeck(jnp.asarray(knots), jnp.asarray(values * _Q), jnp.asarray(t_ref), jnp.asarray(azimuth))
    times = jnp.asarray(draw(st.lists(st.floats(-5.0, float(knots[-1]) + 5.0), min_size=1, max_size=4)), dtype=_DTYPE)
    inputs = {
        "params": params,
        "params2": params2,
        "p2": params2,
        "points": points,
        "times": times,
        "temp_times": knots,
        "a": draw(st.integers(-1000, 1000)) / 1000,
        "b": draw(st.integers(-1000, 1000)) / 1000,
        "beta": draw(st.floats(0.1, 6.0)),
    }

    def fn(p: Any) -> Any:
        return model.displacement(p, points, times)

    return Subject(entry=entry_factory(), instance_or_fn=model, inputs=inputs, ad=(fn, (params,)) if ad else None)


def subject_builder(ad: bool = False) -> SearchStrategy[Subject]:
    """Strategy of ``Subject`` (instance, drawn inputs, optional AD function) for ``subjects``."""
    return _subject_inputs(ad)


def thermal_deck_scene(
    params: Any,
    pixels: Any,
    epochs: Any,
    incidence: float,
    heading: float,
    look_side: str,
    los_sign: str,
) -> Scene:
    """Analytic thermal-deck scene on ground pixels (height 0); exact LOS ``sigma g . u`` in numpy (D1, D2).

    The table has knots spanning the epochs (one day beyond each end), fixed values and ``t_ref``, and the default axis
    azimuth. The ENU values are written with ``np.interp``, ``np.sin`` and ``np.cos`` from the closed form
    ``alpha (T - t_ref) ell (sin psi, cos psi, 0)``; the model code is not called.
    Source ``analytic:thermal_deck_scene``.
    """
    ep = np.asarray(epochs, dtype=float)
    lo, hi = float(ep.min()) - 1.0, float(ep.max()) + 1.0
    knots = lo + (hi - lo) * (_DEFAULT_KNOTS / _DEFAULT_KNOTS[-1])  # same relative knot positions as the default table
    temp = np.interp(ep, knots, _DEFAULT_VALUES)
    px = np.asarray(pixels, dtype=float)
    alpha, e_fix, n_fix = (float(v) for v in np.asarray(params, dtype=float))
    psi = _DEFAULT_AZIMUTH
    ell = (px[:, 0] - e_fix) * np.sin(psi) + (px[:, 1] - n_fix) * np.cos(psi)
    u_axis = alpha * (temp - _DEFAULT_T_REF)[:, None] * ell[None, :]
    values = np.stack([u_axis * np.sin(psi), u_axis * np.cos(psi), np.zeros_like(u_axis)], axis=-1)
    s = conventions.look_side_sign(look_side)
    g = np.array([-s * np.sin(incidence) * np.cos(heading), s * np.sin(incidence) * np.sin(heading), np.cos(incidence)])
    mask = np.ones(values.shape[:2], dtype=bool)
    los = conventions.los_sign_factor(los_sign) * (values @ g)
    enu = EnuStack(
        values=jnp.asarray(values),
        pixels=jnp.asarray(px),
        epochs=jnp.asarray(ep),
        mask=jnp.asarray(mask),
        reference_pixel=-1,
        reference_epoch=-1,
        provenance=Provenance.synthetic("analytic:thermal_deck_scene"),
    )
    return Scene(enu, jnp.asarray(los), los_sign, incidence, heading, look_side)


def _require(subject: Subject, name: str) -> None:
    if subject.metadata.key != _KEY:
        raise ValueError(f"invariant {name!r} has no checker for registry key {subject.metadata.key!r}")


def check_forward_superposition(subject: Subject) -> dict[str, float]:
    """``F(a p1 + b p2) = a F(p1) + b F(p2)`` in alpha at fixed bearing, to round-off (``n_ops=8``)."""
    _require(subject, "forward_superposition")
    inp, model = subject.inputs, subject.instance_or_fn

    def f(alpha: Any) -> Any:
        return model.displacement(
            jnp.concatenate([jnp.reshape(alpha, (1,)), inp["params"][1:]]), inp["points"], inp["times"]
        )

    lhs = f(inp["a"] * inp["params"][0] + inp["b"] * inp["params2"][0])
    rhs = inp["a"] * f(inp["params"][0]) + inp["b"] * f(inp["params2"][0])
    assert_array_roundoff(lhs, rhs, n_ops=_N_OPS, dtype="float64", label=f"{_KEY} forward_superposition")
    return {"max_defect": float(jnp.max(jnp.abs(lhs - rhs)))}


def check_forward_symmetry(subject: Subject) -> dict[str, float]:
    """Odd about the bearing (``n_ops=8``), exactly zero vertical, exactly zero at the bearing."""
    _require(subject, "forward_symmetry")
    inp, model = subject.inputs, subject.instance_or_fn
    params, pts, times = inp["params"], inp["points"], inp["times"]
    fix = params[1:]
    reflected = jnp.concatenate([2.0 * fix[None, :] - pts[:, :2], pts[:, 2:]], axis=1)
    a = model.displacement(params, pts, times)
    b = model.displacement(params, reflected, times)
    assert_array_roundoff(b, -a, n_ops=_N_OPS, dtype="float64", label=f"{_KEY} forward_symmetry oddness")
    if not bool(jnp.all(a[..., 2] == 0.0)):
        raise AssertionError(f"{_KEY}: vertical displacement is not exactly zero")
    at_bearing = jnp.concatenate([fix, jnp.zeros(1)])[None, :]
    if not bool(jnp.all(model.displacement(params, at_bearing, times) == 0.0)):
        raise AssertionError(f"{_KEY}: displacement at the bearing is not exactly zero")
    return {"max_oddness_defect": float(jnp.max(jnp.abs(a + b)))}


_CHECKS: dict[str, Callable[[Subject], dict[str, float]]] = {
    "forward_symmetry": check_forward_symmetry,
    "forward_superposition": check_forward_superposition,
}

FIXTURE = ForwardFixture(
    entry_factory=entry_factory,
    params_strategy=params_strategy(),
    points_strategy=points_strategy(),
    non_smooth_predicates={NON_SMOOTH_KNOTS: on_table_knot},
    ad_margin=ad_margin,
    subject_builder=subject_builder,
    scene_builder=thermal_deck_scene,
    invariant_checks=_CHECKS,
    test_modules=(
        "tests/unit/forward/test_thermal_unit.py",
        "tests/verification/forward/structures_thermal.py",
    ),
    design={"time_ad_margin_days": 0.0, "n_ops": float(_N_OPS)},
)
