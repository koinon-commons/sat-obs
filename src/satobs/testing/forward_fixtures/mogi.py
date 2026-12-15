"""Fixture module of the Mogi forward model (design phase-03 sections 5, 10): entry, strategies, scene, checkers.

Exports ``FIXTURE``. The conductor wires the shared registry, strategies, scenes and invariant dispatch by importing
from here; no per-model logic lives in the shared files. Strategies draw on a dyadic grid (multiples of 2^-8 m) for
source position, depth and offsets, so that ``e - e_s`` is exact in float64 and the round-off tests measure the
model, not the construction of its inputs.

Notes
-----
Design parameters (never test tolerances): ``D_MIN`` (smallest drawn depth, m), ``LENGTH_UNIT`` (the metre in which
non-smooth margins are stated) and ``AD_MARGIN_FACTOR`` (margin of the non-smooth sets in units of
``FD_STEP[k]``); each is logged with its reason in ``docs/design/phase-03-measurements/mogi.md``.
Scene: ``mogi_scene`` is an ENU stack whose exact line of sight is computed here from the closed form
``u = (1 - nu) dV (de, dn, d) / (pi R^3)`` and the Phase 01 D1 vector, independent of ``MogiSource``.

No error terms included: deterministic fixtures, SYNTHETIC provenance (``analytic:mogi_scene``).
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# why: partially Unknown jax.numpy and hypothesis signatures (docs/decisions/tooling.md)
import functools
import math
import random
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy
from jaxtyping import Array, Bool, Float

from satobs.core.interfaces import Provenance
from satobs.forward.mogi import MOGI_NON_SMOOTH, MogiSource
from satobs.geometry import conventions
from satobs.obs.stack import EnuStack
from satobs.registry.entry import ModelEntry
from satobs.testing.forward_fixtures.spec import ForwardFixture
from satobs.testing.scenes import Scene
from satobs.testing.strategies import FD_STEP, Subject
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff

__all__ = [
    "AD_MARGIN_FACTOR",
    "D_MIN",
    "FIXTURE",
    "LENGTH_UNIT",
    "check_forward_superposition",
    "check_forward_symmetry",
    "mogi_params",
    "mogi_scene",
]

LENGTH_UNIT = 1.0
"""The metre: non-smooth margins are distances in metres (design parameter)."""
D_MIN = 20.0
"""Smallest drawn depth in metres: far above every AD margin (design parameter)."""
AD_MARGIN_FACTOR = 5000.0
"""Margin of the non-smooth sets in units of ``FD_STEP[k]`` metres (measured, see the measurements file)."""
_Q = 2.0**-8
_D_MAX = 5.0e3
_E_MAX = 2.0e4
_DV_LO, _DV_HI = 1.0e4, 1.0e8
_S_SINGULAR, _S_ABOVE = MOGI_NON_SMOOTH


@eqx.filter_jit
def _displace(inst: Any, params: Any, points: Any, times: Any) -> Any:
    """Jitted ``inst.displacement`` (eager dispatch costs ~50 ms per call under the type-check hook)."""
    return inst.displacement(params, points, times)


def _keep_random(f: Callable[..., Any]) -> Callable[..., Any]:
    """Restore the global ``random`` state after a draw (the jaxtyping hook's beartype consumes it on construction)."""

    @functools.wraps(f)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        state = random.getstate()
        try:
            return f(*args, **kwargs)
        finally:
            random.setstate(state)

    return wrapper


def _dyadic(lo: float, hi: float) -> SearchStrategy[float]:
    return st.integers(round(lo / _Q), round(hi / _Q)).map(lambda k: k * _Q)


def _positive_poisson() -> SearchStrategy[float]:
    return st.floats(0.0, 0.5, allow_subnormal=False)


@st.composite
def mogi_params(draw: Any, d_min: float = D_MIN, d_max: float = _D_MAX) -> Float[Array, " param"]:
    """Draw ``(e_s, n_s, d, dV)`` with ``d`` in ``[d_min, d_max]`` and ``|dV|`` in ``[1e4, 1e8]`` m^3."""
    e_s, n_s = draw(_dyadic(-_E_MAX, _E_MAX)), draw(_dyadic(-_E_MAX, _E_MAX))
    d = draw(_dyadic(d_min, d_max))
    mag = draw(st.floats(_DV_LO, _DV_HI, allow_subnormal=False))
    sign = draw(st.sampled_from((-1.0, 1.0)))
    return jnp.asarray([e_s, n_s, d, sign * mag])


@st.composite
def _points(draw: Any, max_points: int = 6) -> Float[Array, "point 3"]:
    n = draw(st.integers(1, max_points))
    e = [draw(_dyadic(-_E_MAX, _E_MAX)) for _ in range(n)]
    nn = [draw(_dyadic(-_E_MAX, _E_MAX)) for _ in range(n)]
    return jnp.stack([jnp.asarray(e), jnp.asarray(nn), jnp.zeros(n)], axis=-1)


def _horizontal_offset(inputs: dict[str, Any]) -> Any:
    p, pts = jnp.asarray(inputs["params"]), jnp.asarray(inputs["points"])
    return jnp.hypot(pts[..., 0] - p[0], pts[..., 1] - p[1])


def _near_singular(inputs: dict[str, Any], margin: float) -> bool:
    """Return True when some point is within ``margin`` metres of the singular set (d = 0, r = 0), i.e. R < margin."""
    d = jnp.asarray(inputs["params"])[2]
    return bool(jnp.any(jnp.hypot(_horizontal_offset(inputs), d) < margin * LENGTH_UNIT))


def _above_surface(inputs: dict[str, Any], margin: float) -> bool:
    """Return True when the source is above the free surface or within ``margin`` metres of it: d < margin."""
    return bool(jnp.asarray(inputs["params"])[2] < margin * LENGTH_UNIT)


def _ad_margin(non_smooth: str, k: int) -> float:
    """Distance in metres that AD inputs keep from the set ``non_smooth`` for derivative order ``k``."""
    if non_smooth not in MOGI_NON_SMOOTH:
        raise ValueError(f"unknown non-smooth set {non_smooth!r} for forward.mogi")
    return AD_MARGIN_FACTOR * FD_STEP[k] * LENGTH_UNIT


def _entry() -> ModelEntry:
    return ModelEntry(metadata=MogiSource.metadata, kind="forward_model", target=MogiSource)


@st.composite
@_keep_random
def _subject_parts(
    draw: Any, ad: bool
) -> tuple[Any, dict[str, Any], tuple[Callable[..., Any], tuple[Any, ...]] | None]:
    """Instance, inputs and the AD pair ``(fn, (params,))`` of one drawn subject (positions within a few depths)."""
    d = draw(_dyadic(D_MIN, _D_MAX))
    scale = 4.0 * d  # keeps the rotation check well conditioned (offsets and source within a few depths)
    e_s, n_s = draw(_dyadic(-scale, scale)), draw(_dyadic(-scale, scale))
    mag = draw(st.floats(_DV_LO, _DV_HI, allow_subnormal=False))
    dv = draw(st.sampled_from((-1.0, 1.0))) * mag
    dv2 = draw(st.floats(-_DV_HI, _DV_HI, allow_subnormal=False))
    n_pt = draw(st.integers(1, 5))
    off = [(draw(_dyadic(-scale, scale)), draw(_dyadic(-scale, scale))) for _ in range(n_pt)]
    pts = jnp.asarray([[e_s + a, n_s + b, 0.0] for a, b in off])
    nu = jnp.asarray(draw(_positive_poisson()))
    times = jnp.asarray([0.0, 1.0])
    params = jnp.asarray([e_s, n_s, d, dv])
    inst = MogiSource(poisson=nu)
    inputs = {
        "params": params,
        "p2": jnp.asarray([e_s, n_s, d, dv2]),
        "points": pts,
        "times": times,
        "poisson": nu,
        "a": draw(st.floats(-3.0, 3.0, allow_subnormal=False)),
        "b": draw(st.floats(-3.0, 3.0, allow_subnormal=False)),
        "beta": draw(st.floats(-math.pi, math.pi, allow_subnormal=False)),
    }

    def fn(p: Any) -> Any:
        return _displace(inst, p, pts, times)

    return inst, inputs, (fn, (params,)) if ad else None


def _subject_builder(ad: bool = False) -> SearchStrategy[Any]:
    """Strategy of ``(instance, inputs, ad_pair)`` triples as the Phase 01 builders return (AD draws are the same)."""
    return _subject_parts(ad)


def _rot(beta: float, e: Any, n: Any) -> tuple[Any, Any]:
    c, s = math.cos(beta), math.sin(beta)
    return c * e - s * n, s * e + c * n


def check_forward_symmetry(subject: Subject) -> dict[str, float]:
    """Axisymmetry of the Mogi field (design 5): rotation covariance (n_ops=12) and ``|u_h| d = r u_u`` (n_ops=12)."""
    key = subject.metadata.key
    if key != "forward.mogi":
        raise ValueError(f"forward_symmetry fixture check is for forward.mogi, not {key!r}")
    inst, inp = subject.instance_or_fn, subject.inputs
    params, pts, times, beta = inp["params"], inp["points"], inp["times"], inp["beta"]
    dt = str(params.dtype)
    u = _displace(inst, params, pts, times)
    c = params[:2]
    de, dn = _rot(beta, pts[:, 0] - c[0], pts[:, 1] - c[1])
    rpts = jnp.stack([c[0] + de, c[1] + dn, pts[:, 2]], axis=-1)
    ur = _displace(inst, params, rpts, times)
    ue, un = _rot(beta, u[..., 0], u[..., 1])
    want = jnp.stack([ue, un, u[..., 2]], axis=-1)
    assert_array_roundoff(ur, want, n_ops=12, dtype=dt, label="forward_symmetry[forward.mogi] rotation")
    r = jnp.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1])
    uh = jnp.hypot(u[..., 0], u[..., 1])
    assert_array_roundoff(
        uh * params[2], jnp.abs(u[..., 2]) * r, n_ops=12, dtype=dt, label="forward_symmetry[forward.mogi] ratio"
    )
    return {
        "rotation_defect": float(jnp.max(jnp.abs(ur - want))),
        "ratio_defect": float(jnp.max(jnp.abs(uh * params[2] - jnp.abs(u[..., 2]) * r))),
    }


def check_forward_superposition(subject: Subject) -> dict[str, float]:
    """``F(a p1 + b p2) = a F(p1) + b F(p2)`` for the strength ``dV`` with the other parameters fixed (n_ops=8)."""
    key = subject.metadata.key
    if key != "forward.mogi":
        raise ValueError(f"forward_superposition fixture check is for forward.mogi, not {key!r}")
    inst, inp = subject.instance_or_fn, subject.inputs
    p1, p2, pts, times, a, b = inp["params"], inp["p2"], inp["points"], inp["times"], inp["a"], inp["b"]
    combo = p1.at[3].set(a * p1[3] + b * p2[3])
    lhs = _displace(inst, combo, pts, times)
    rhs = a * _displace(inst, p1, pts, times) + b * _displace(inst, p2, pts, times)
    scale = max(
        float(jnp.max(jnp.abs(a * _displace(inst, p1, pts, times)))),
        float(jnp.max(jnp.abs(b * _displace(inst, p2, pts, times)))),
    )
    defect = float(jnp.max(jnp.abs(lhs - rhs)))
    assert_roundoff(defect, scale=scale, n_ops=8, dtype=str(p1.dtype), label="forward_superposition[forward.mogi]")
    return {"superposition_defect": defect}


def mogi_scene(
    pixels: Float[Array, "pixel 2"],
    epochs: Float[Array, " epoch"],
    mask: Bool[Array, "epoch pixel"],
    *,
    source: tuple[float, float, float],
    dv_rate: float,
    poisson: float,
    incidence: float,
    heading: float,
    look_side: str,
    los_sign: str,
) -> Scene:
    """Inflating Mogi source ``dV(t) = dv_rate (t - t_0)`` with exact LOS ``sigma g . u`` (analytic:mogi_scene).

    ``source = (e_s, n_s, d)``. The ENU values and the LOS are computed here with NumPy from
    ``u = (1 - nu) dV (de, dn, d) / (pi R^3)`` and the Phase 01 D1 vector ``g``, never from ``MogiSource``.
    """
    e_s, n_s, d = source
    px = np.asarray(pixels, dtype=float)
    de, dn = px[:, 0] - e_s, px[:, 1] - n_s
    r3 = (de**2 + dn**2 + d**2) ** 1.5
    unit = (1.0 - poisson) / math.pi * np.stack([de, dn, np.full_like(de, d)], axis=-1) / r3[:, None]
    dv = dv_rate * (np.asarray(epochs, dtype=float) - float(epochs[0]))
    values = dv[:, None, None] * unit[None, :, :]
    s = conventions.look_side_sign(look_side)
    g = np.asarray(
        [-s * math.sin(incidence) * math.cos(heading), s * math.sin(incidence) * math.sin(heading), math.cos(incidence)]
    )
    sigma = conventions.los_sign_factor(los_sign)
    msk = np.asarray(mask)
    los = np.where(msk, sigma * (values @ g), 0.0)
    enu = EnuStack(
        values=jnp.asarray(values),
        pixels=pixels,
        epochs=epochs,
        mask=mask,
        reference_pixel=-1,
        reference_epoch=-1,
        provenance=Provenance.synthetic("analytic:mogi_scene"),
    )
    return Scene(enu, jnp.asarray(los), los_sign, incidence, heading, look_side)


FIXTURE = ForwardFixture(
    entry_factory=_entry,
    params_strategy=mogi_params(),
    points_strategy=_points(),
    non_smooth_predicates={_S_SINGULAR: _near_singular, _S_ABOVE: _above_surface},
    ad_margin=_ad_margin,
    subject_builder=_subject_builder,
    scene_builder=mogi_scene,
    invariant_checks={"forward_symmetry": check_forward_symmetry, "forward_superposition": check_forward_superposition},
    test_modules=("tests/verification/forward/test_mogi.py", "tests/unit/forward/test_mogi_unit.py"),
    design={"D_MIN": D_MIN, "LENGTH_UNIT": LENGTH_UNIT, "AD_MARGIN_FACTOR": AD_MARGIN_FACTOR},
)
