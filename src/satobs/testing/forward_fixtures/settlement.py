"""Fixture of the settlement model (design phase-03 section 10); exports ``FIXTURE`` and helpers.

Parameters are drawn inside the validity domain (``T_v >= T_V_MIN``) and, for AD, away from the load onset by the
measured margin ``T_V_AD`` (time factor units; converted per draw to days with ``margin_days``). The footprint
boundary is never differentiated, so its margin is 0. Strategy ranges are test inputs, not model constants.

``subject_builder(ad)`` returns a Hypothesis strategy of ``Subject``; ``scene_builder`` builds an analytic ENU scene
of the vertical settlement with exact line-of-sight values ``sigma cos(theta) u_u``.

No error terms included: deterministic prediction.
"""

# pyright: reportUnknownMemberType=false
# why: partially Unknown jax.numpy and hypothesis signatures (docs/decisions/tooling.md)
import math
from typing import Any

import jax.numpy as jnp
import numpy as np
from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from satobs.core.interfaces import Provenance
from satobs.forward.footprint import Footprint
from satobs.forward.settlement import (
    EPS_TRUNC,
    N_TERMS,
    T_V_AD,
    T_V_MIN,
    ConsolidatingFootprint,
)
from satobs.geometry import conventions
from satobs.obs.stack import EnuStack
from satobs.registry.entry import ModelEntry
from satobs.testing.forward_fixtures.spec import ForwardFixture
from satobs.testing.scenes import Scene
from satobs.testing.strategies import Subject, keep_random
from satobs.testing.tolerances import assert_array_roundoff

__all__ = ["FIXTURE", "build_model", "margin_days", "times_strategy"]

_ONSET, _BOUNDARY = ConsolidatingFootprint.metadata.non_smooth
_T0 = 100.0  # load day used by the strategies (a test input)
_SQUARE = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 8.0], [0.0, 8.0]])  # counter-clockwise footprint (m)
_CAPACITY = 6
_N_OPS = 4 * N_TERMS + 8


def build_model(t0: float = _T0, capacity: int = _CAPACITY) -> ConsolidatingFootprint:
    """Return a ``ConsolidatingFootprint`` over the square footprint with load day ``t0``."""
    fp = Footprint.from_polygon(jnp.asarray(_SQUARE), capacity)
    return ConsolidatingFootprint(footprint=fp, n_terms=N_TERMS, t0=jnp.asarray(t0))


def margin_days(c_v: float, h_dr: float, k: int = 2) -> float:
    """Return the AD margin in days, ``T_V_AD H_dr^2 / c_v`` (the same for every derivative order ``k <= 2``)."""
    if k not in (0, 1, 2):
        raise ValueError(f"derivative order k={k}; the measured margin covers k = 0, 1, 2")
    return T_V_AD * h_dr**2 / c_v


def _entry() -> ModelEntry:
    return ModelEntry(metadata=ConsolidatingFootprint.metadata, kind="forward_model", target=ConsolidatingFootprint)


def _arr(v: Any) -> Any:
    """Return ``v`` as a JAX array."""
    return jnp.asarray(v)


def _params(ad: bool = False) -> SearchStrategy[Any]:
    """Draw ``(s_inf, c_v, H_dr)``; ``ad`` is accepted for symmetry (the draws keep every derivative away from 0)."""
    del ad
    return st.tuples(st.floats(0.01, 0.5), st.floats(0.05, 5.0), st.floats(1.0, 10.0)).map(_arr)


def _points() -> SearchStrategy[Any]:
    """Draw points ``(point, 3)`` around the square footprint (inside and outside), height 0."""
    pt = st.tuples(st.floats(-5.0, 15.0), st.floats(-5.0, 13.0), st.just(0.0))
    return st.lists(pt, min_size=1, max_size=6).map(_arr)


def times_strategy(c_v: float, h_dr: float, *, ad: bool = False) -> SearchStrategy[Any]:
    """Draw times with ``T_v >= T_V_MIN`` (or ``T_v >= T_V_AD`` when ``ad``), at most 50 time factors after onset."""
    lo = (T_V_AD if ad else T_V_MIN) * h_dr**2 / c_v * (1.0 + 1e-9)
    hi = 50.0 * h_dr**2 / c_v
    return st.lists(st.floats(lo, hi), min_size=1, max_size=4).map(lambda xs: jnp.asarray([_T0 + x for x in xs]))


def _onset_inside(inputs: dict[str, Any], d: float) -> bool:
    """Return True where any time lies strictly within time-factor distance ``d`` of the load day (or before it)."""
    p = np.asarray(inputs["params"])
    tv = p[1] * (np.asarray(inputs["times"]) - float(inputs["t0"])) / p[2] ** 2
    return bool(np.any(tv < d))


def _boundary_inside(inputs: dict[str, Any], d: float) -> bool:
    """Return True where any point lies strictly within distance ``d`` (m) of the footprint boundary."""
    fp: Footprint = inputs["footprint"]
    v = np.asarray(fp.vertices)[: int(np.sum(np.asarray(fp.mask)))]
    a, b = v, np.roll(v, -1, axis=0)
    pts = np.asarray(inputs["points"])[:, :2][:, None, :]
    ab = b - a
    t = np.clip(np.sum((pts - a) * ab, axis=-1) / np.sum(ab * ab, axis=-1), 0.0, 1.0)
    dist = np.linalg.norm(pts - (a + t[..., None] * ab), axis=-1)
    return bool(np.any(dist < d))


def _ad_margin(non_smooth: str, k: int) -> float:
    """Return the margin from a declared set at order ``k``: ``T_V_AD`` at the onset, 0 at the boundary."""
    if non_smooth == _ONSET:
        if k not in (0, 1, 2):
            raise ValueError(f"derivative order k={k}; the measured margin covers k = 0, 1, 2")
        return T_V_AD
    if non_smooth == _BOUNDARY:
        return 0.0
    raise KeyError(f"not a declared non-smooth set of forward.settlement: {non_smooth!r}")


@st.composite
@keep_random
def _subject(draw: Any, ad: bool) -> Subject:
    params = draw(_params(ad))
    points = draw(_points())
    times = draw(times_strategy(float(params[1]), float(params[2]), ad=ad))
    model = build_model()
    inputs = {"params": params, "points": points, "times": times, "t0": _T0, "footprint": model.footprint}

    def fn(p: Any) -> Any:
        return model.displacement(p, points, times)

    return Subject(entry=_entry(), instance_or_fn=model, inputs=inputs, ad=(fn, (params,)) if ad else None)


def _subject_builder(ad: bool = False) -> SearchStrategy[Subject]:
    return _subject(ad)


def _scene(
    params: Any,
    pixels: Any,
    epochs: Any,
    incidence: float,
    heading: float,
    look_side: str,
    los_sign: str,
) -> Scene:
    """Analytic scene: vertical settlement field with exact LOS ``sigma cos(theta) u_u`` (all pixels valid)."""
    model = build_model()
    pts = jnp.concatenate([jnp.asarray(pixels), jnp.zeros((jnp.shape(pixels)[0], 1))], axis=1)
    values = model.displacement(jnp.asarray(params), pts, jnp.asarray(epochs))
    mask = jnp.ones(values.shape[:2], dtype=bool)
    sigma = conventions.los_sign_factor(los_sign)
    los = sigma * math.cos(incidence) * values[..., 2]
    stack = EnuStack(
        values=values,
        pixels=jnp.asarray(pixels),
        epochs=jnp.asarray(epochs),
        mask=mask,
        reference_pixel=-1,
        reference_epoch=-1,
        provenance=Provenance.synthetic(f"forward:{model.metadata.key}"),
    )
    return Scene(stack, los, los_sign, incidence, heading, look_side)


def _check_superposition(model: ConsolidatingFootprint, params: Any, points: Any, times: Any) -> None:
    """Check linearity in ``s_inf``: the field at ``s_inf`` is the mean of those at 0.5 and 1.5 times it."""
    p = jnp.asarray(params)
    q = p.at[0].set(0.5 * p[0])
    r = p.at[0].set(1.5 * p[0])
    lhs = model.displacement(p, points, times)
    mean = 0.5 * (model.displacement(q, points, times) + model.displacement(r, points, times))
    assert_array_roundoff(lhs, mean, n_ops=_N_OPS, dtype="float64", label="settlement_superposition")


def _check_symmetry(model: ConsolidatingFootprint, params: Any, points: Any, times: Any) -> None:
    """Zero horizontal displacement, zero outside the footprint (compact support), downward inside."""
    out = model.displacement(jnp.asarray(params), points, times)
    inside = model.footprint.contains(points[:, :2])
    assert bool(jnp.all(out[..., :2] == 0.0)), "settlement has no horizontal displacement"
    assert bool(jnp.all(jnp.where(inside[None, :], 0.0, out[..., 2]) == 0.0)), "settlement leaks outside the footprint"
    assert bool(jnp.all(out[..., 2] <= 0.0)), "settlement is downward (negative up)"


FIXTURE = ForwardFixture(
    entry_factory=_entry,
    params_strategy=_params(),
    points_strategy=_points(),
    non_smooth_predicates={_ONSET: _onset_inside, _BOUNDARY: _boundary_inside},
    ad_margin=_ad_margin,
    subject_builder=_subject_builder,
    scene_builder=_scene,
    invariant_checks={"forward_superposition": _check_superposition, "forward_symmetry": _check_symmetry},
    test_modules=(
        "tests/unit/forward/test_settlement_unit.py",
        "tests/verification/forward/structures_settlement.py",
    ),
    design={
        "n_terms": float(N_TERMS),
        "eps_trunc": EPS_TRUNC,
        "T_v_min": T_V_MIN,
        "T_v_ad": T_V_AD,
    },
)
