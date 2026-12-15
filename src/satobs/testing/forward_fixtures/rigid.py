"""Fixture module for ``forward.rigid_body`` (design phase-03 sections 2.6 and 10); exports ``FIXTURE``.

Strategies draw parameters inside the validity domain (``|om| <= OM_MAX``). The analytic scene computes the exact line
of sight ``sigma g . u`` from the closed form of ``u = t + om x (r - centre)`` and the Phase 01 D1 vector, written here
in numpy and independent of the model code. The invariant checkers dispatch on ``metadata.key`` and raise ``ValueError``
for any other key.

No error terms included: deterministic prediction, arrays only.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy, numpy linalg and hypothesis signatures (docs/decisions/tooling.md)
from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np
from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from satobs.forward.footprint import Footprint
from satobs.forward.rigid_body import OM_MAX, RigidFootprint
from satobs.geometry import conventions
from satobs.obs.stack import EnuStack
from satobs.registry.entry import ModelEntry
from satobs.testing.forward_fixtures.spec import ForwardFixture
from satobs.testing.scenes import Scene, synthetic_provenance
from satobs.testing.strategies import keep_random
from satobs.testing.tolerances import assert_array_roundoff, unit_roundoff

__all__ = ["FIXTURE", "NON_SMOOTH_FOOTPRINT", "default_footprint", "default_model", "rigid_scene"]

_DTYPE = "float64"
_KEY = "forward.rigid_body"
NON_SMOOTH_FOOTPRINT = RigidFootprint.metadata.non_smooth[0]
_VERTICES = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 8.0], [0.0, 8.0]])
_CAPACITY = 8
_CENTRE = np.array([4.0, 3.0, 2.0])
_T_MAX = 1.0
_N_OPS = 8
_GRID = 1000
_EXTENT = ((-5.0, 15.0), (-5.0, 13.0), (-1.0, 3.0))  # (e, n, h) box that includes points off the footprint


def default_footprint() -> Footprint:
    """Return the rectangular default footprint (10 m by 8 m, counter-clockwise, capacity 8)."""
    return Footprint.from_polygon(jnp.asarray(_VERTICES), _CAPACITY)


def default_model(history: Any = None) -> RigidFootprint:
    """Return the default model (default footprint, centre ``(4, 3, 2)``, constant history unless one is given)."""
    fp = default_footprint()
    c = jnp.asarray(_CENTRE)
    return RigidFootprint(centre=c, footprint=fp) if history is None else RigidFootprint(c, fp, history)


def entry_factory() -> ModelEntry:
    """Build the registry entry (kind ``forward_model``)."""
    return ModelEntry(metadata=RigidFootprint.metadata, kind="forward_model", target=RigidFootprint)


def params_strategy() -> SearchStrategy[Any]:
    """Draw ``(t_e, t_n, t_u, om_e, om_n, om_u)`` with translations in [-1, 1] m and rotations inside validity."""
    unit = st.integers(-_GRID, _GRID).map(lambda i: i / _GRID)  # grid values: no subnormals
    t = st.lists(unit.map(lambda x: x * _T_MAX), min_size=3, max_size=3)
    om = st.lists(unit.map(lambda x: x * OM_MAX), min_size=3, max_size=3)
    return st.tuples(t, om).map(lambda p: jnp.asarray(p[0] + p[1], dtype=_DTYPE))


def points_strategy() -> SearchStrategy[Any]:
    """Draw ``(point, 3)`` (east, north, height) points in a box that straddles the default footprint."""
    pt = st.tuples(
        *[st.integers(0, _GRID).map(lambda i, lo=lo, hi=hi: lo + (hi - lo) * i / _GRID) for lo, hi in _EXTENT]
    )
    return st.lists(pt, min_size=1, max_size=12).map(lambda ps: jnp.asarray(ps, dtype=_DTYPE))


def _distance_to_boundary(points_en: np.ndarray, vertices: np.ndarray) -> np.ndarray:  # pyright: ignore[reportMissingTypeArgument]
    """Return each point's Euclidean distance to the polygon boundary (all edges, closed polygon)."""
    a, b = vertices, np.roll(vertices, -1, axis=0)
    ab = b - a
    ap = points_en[:, None, :] - a[None, :, :]
    s = np.clip(np.einsum("pke,ke->pk", ap, ab) / np.einsum("ke,ke->k", ab, ab), 0.0, 1.0)
    norms: Any = np.linalg.norm(ap - s[..., None] * ab[None], axis=-1)
    out: Any = np.min(norms, axis=1)
    return out


def on_footprint_boundary(points: Any, footprint: Footprint | None = None, margin: float = 0.0) -> np.ndarray:  # pyright: ignore[reportMissingTypeArgument]
    """Return True at points whose horizontal distance to the used footprint boundary is at most ``margin``."""
    fp = default_footprint() if footprint is None else footprint
    used = int(np.sum(np.asarray(fp.mask)))
    en = np.asarray(points)[:, :2]
    return _distance_to_boundary(en, np.asarray(fp.vertices)[:used]) <= margin


def ad_margin(non_smooth: str, k: int) -> float:
    """Return the margin from the declared set at derivative order ``k``: ``100 k u**(1/(k+2))`` (design section 4).

    The footprint indicator does not depend on ``params``, so the margin is a placeholder for the generic contract.
    """
    if non_smooth != NON_SMOOTH_FOOTPRINT:
        raise ValueError(f"{_KEY}: unknown non-smooth set {non_smooth!r}")
    return 100.0 * k * unit_roundoff("float64") ** (1.0 / (k + 2))


@st.composite
@keep_random
def _subject_inputs(draw: Any, ad: bool) -> tuple[Any, dict[str, Any], Any]:
    model = default_model()
    params, params2 = draw(params_strategy()), draw(params_strategy())
    points = draw(points_strategy())
    ts = draw(st.lists(st.floats(0.0, 10.0), min_size=1, max_size=3))
    times = jnp.asarray(ts, dtype=_DTYPE)
    inputs = {
        "params": params,
        "params2": params2,
        "points": points,
        "times": times,
        "a": draw(st.integers(-_GRID, _GRID)) / _GRID,
        "b": draw(st.integers(-_GRID, _GRID)) / _GRID,
        "beta": draw(st.floats(0.1, 6.0)),
    }

    def f(p: Any) -> Any:
        return model.displacement(p, points, times)

    return model, inputs, (f, (params,)) if ad else None


def subject_builder(ad: bool = False) -> SearchStrategy[Any]:
    """Strategy of ``(instance, inputs, ad)`` triples for ``subjects`` (the ``_Built`` shape of testing.strategies)."""
    return _subject_inputs(ad)


def rigid_scene(
    pixels: Any,
    epochs: Any,
    mask: Any,
    *,
    params: Any,
    centre: Any,
    footprint: Footprint,
    incidence: float,
    heading: float,
    look_side: str,
    los_sign: str,
    factors: Any = None,
) -> Scene:
    """Analytic rigid-body scene on ground pixels (height 0); exact LOS ``sigma g . u`` in numpy (D1, D2).

    ``factors`` are per-epoch history factors (default 1). The ENU values are ``factor * 1[inside] * (t + om x r)``
    written with ``np.cross``; the model code is not called. Source ``analytic:rigid_scene``.
    """
    px = np.asarray(pixels, dtype=float)
    p, c = np.asarray(params, dtype=float), np.asarray(centre, dtype=float)
    r = np.concatenate([px, np.zeros((px.shape[0], 1))], axis=1) - c
    u = p[:3] + np.cross(p[3:], r)
    inside = np.asarray(footprint.contains(jnp.asarray(px)))
    u = np.where(inside[:, None], u, 0.0)
    f = np.ones(np.shape(epochs)[0]) if factors is None else np.asarray(factors, dtype=float)
    values = f[:, None, None] * u[None]
    s = conventions.look_side_sign(look_side)
    g = np.array([-s * np.sin(incidence) * np.cos(heading), s * np.sin(incidence) * np.sin(heading), np.cos(incidence)])
    m = np.asarray(mask)
    los = np.where(m, conventions.los_sign_factor(los_sign) * (values @ g), 0.0)
    enu = EnuStack(
        values=jnp.asarray(values),
        pixels=jnp.asarray(px),
        epochs=jnp.asarray(epochs),
        mask=jnp.asarray(m),
        reference_pixel=-1,
        reference_epoch=-1,
        provenance=synthetic_provenance("rigid_scene"),
    )
    return Scene(enu, jnp.asarray(los), los_sign, incidence, heading, look_side)


def _require(subject: Any, name: str) -> None:
    if subject.metadata.key != _KEY:
        raise ValueError(f"invariant {name!r} has no checker for registry key {subject.metadata.key!r}")


def check_forward_superposition(subject: Any) -> dict[str, float]:
    """``F(a p1 + b p2) = a F(p1) + b F(p2)`` in all six parameters at round-off (``n_ops=8``)."""
    _require(subject, "forward_superposition")
    inp, model = subject.inputs, subject.instance_or_fn

    def f(p: Any) -> Any:
        return model.displacement(p, inp["points"], inp["times"])

    lhs = f(inp["a"] * inp["params"] + inp["b"] * inp["params2"])
    rhs = inp["a"] * f(inp["params"]) + inp["b"] * f(inp["params2"])
    assert_array_roundoff(lhs, rhs, n_ops=_N_OPS, dtype=_DTYPE, label=f"{_KEY} forward_superposition")
    return {"max_defect": float(jnp.max(jnp.abs(lhs - rhs)))}


def check_forward_symmetry(subject: Any) -> dict[str, float]:
    """Pure ``om_u`` rotation covariance with a rotated footprint, and exactly 0 off the footprint (``n_ops=8``)."""
    _require(subject, "forward_symmetry")
    inp, model = subject.inputs, subject.instance_or_fn
    pts, times, beta = inp["points"], inp["times"], inp["beta"]
    rot = np.array([[np.cos(beta), -np.sin(beta)], [np.sin(beta), np.cos(beta)]])
    used = int(np.sum(np.asarray(model.footprint.mask)))
    verts = np.asarray(model.footprint.vertices)[:used] @ rot.T
    fp2 = Footprint.from_polygon(jnp.asarray(verts), model.footprint.vertices.shape[0])
    c = np.asarray(model.centre)
    c2 = jnp.asarray(np.concatenate([rot @ c[:2], c[2:]]))
    pts2 = jnp.asarray(np.concatenate([np.asarray(pts)[:, :2] @ rot.T, np.asarray(pts)[:, 2:]], axis=1))
    p = jnp.zeros(6).at[5].set(inp["params"][5])
    base = model.displacement(p, pts, times)
    moved = RigidFootprint(centre=c2, footprint=fp2, history=model.history).displacement(p, pts2, times)
    want = np.concatenate([np.asarray(base)[..., :2] @ rot.T, np.asarray(base)[..., 2:]], axis=-1)
    assert_array_roundoff(moved, want, n_ops=_N_OPS, dtype=_DTYPE, label=f"{_KEY} forward_symmetry rotation")
    full = model.displacement(inp["params"], pts, times)
    outside = ~np.asarray(model.footprint.contains(pts[:, :2]))
    off = np.asarray(full)[:, outside, :]
    if not np.array_equal(off, np.zeros_like(off)):
        raise AssertionError(f"{_KEY}: field is not exactly zero outside the footprint")
    return {"max_rotation_defect": float(np.max(np.abs(np.asarray(moved) - want)))}


_CHECKS: dict[str, Callable[[Any], dict[str, float]]] = {
    "forward_symmetry": check_forward_symmetry,
    "forward_superposition": check_forward_superposition,
}

FIXTURE = ForwardFixture(
    entry_factory=entry_factory,
    params_strategy=params_strategy(),
    points_strategy=points_strategy(),
    non_smooth_predicates={NON_SMOOTH_FOOTPRINT: on_footprint_boundary},
    ad_margin=ad_margin,
    subject_builder=subject_builder,
    scene_builder=rigid_scene,
    invariant_checks=_CHECKS,
    test_modules=(
        "tests/unit/forward/test_rigid_body_unit.py",
        "tests/verification/forward/structures_rigid.py",
    ),
    design={"om_max": OM_MAX, "t_max": _T_MAX},
)
