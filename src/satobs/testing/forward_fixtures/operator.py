"""Fixture of the surface observation operator (design phase-03 sections 2.8, 5 and 10); exports ``FIXTURE``.

The operator wraps any forward model, so the subject builder draws a wrapped model from the fixtures of the models
that are importable (rigid body, settlement, Mogi, Okada, thermal), puts the drawn points on a regular pixel grid, and
draws geometry, sign, look side and reference indices. Strategy ranges are test inputs, not model constants.

``subject_builder(ad)`` yields the ``(instance, inputs, ad)`` triple of ``testing.strategies``; for ``ad=True`` the AD
pair is ``(f, (params,))`` with ``f = operator.predict`` at fixed ``spec`` (masks and references are closed over).
``operator_scene`` builds an analytic uplift or tilt scene whose exact LOS is ``sigma cos(theta) u_u`` (Phase 01 D1,
D2). The invariant checkers dispatch on ``metadata.key`` and raise ``ValueError`` for another key.

No error terms included: deterministic prediction, arrays only.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy and hypothesis signatures (docs/decisions/tooling.md)
import functools
import importlib
import inspect
import math
import random
from collections.abc import Callable
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from satobs.core.interfaces import ProvenanceTag, StackSpec
from satobs.forward.history import AbstractTimeHistory
from satobs.forward.observation import (
    MASKED_PIXELS,
    OPERATOR_KEY,
    OPERATOR_METADATA,
    SurfaceObservationOperator,
)
from satobs.forward.rigid_body import RigidFootprint
from satobs.geometry import conventions
from satobs.geometry.enu import LosProjection
from satobs.geometry.grid import RegularGrid
from satobs.geometry.los import ConstantGeometry
from satobs.obs.provenance import check_not_relabelled, describe
from satobs.registry.entry import ModelEntry
from satobs.testing.forward_fixtures.spec import ForwardFixture
from satobs.testing.jaxprs import eqn_count
from satobs.testing.scenes import Scene, tagged_provenance, uniform_uplift
from satobs.testing.tolerances import assert_roundoff

__all__ = [
    "CRS",
    "FIXTURE",
    "MODEL_FIXTURES",
    "NX",
    "NY",
    "N_EPOCH",
    "OperatorScene",
    "RampHistory",
    "available_models",
    "build_spec",
    "check_projection_linearity",
    "check_provenance_propagation",
    "check_reference_invariance_operator",
    "draw_model_subject",
    "grid_from_points",
    "keep_random",
    "operator_scene",
    "subject_builder",
]

_DTYPE = "float64"
CRS = "EPSG:32633"  # a projected metric CRS label (test input); StackSpec carries none
NX, NY, N_EPOCH = 4, 4, 3
MODEL_FIXTURES = ("rigid", "settlement", "mogi", "okada", "thermal")
_GRID_UNIT = 1000
# Static reference indices, sign and look side are compile-time constants: a small fixed set keeps the number of
# distinct compilations (per wrapped model) at 2 x 2 x 2 x 2 instead of one per example.
_REF_PIXELS = (-1, NX * NY // 3)
_REF_EPOCHS = (-1, N_EPOCH // 2)


def entry_factory() -> ModelEntry:
    """Build the registry entry (kind ``observation_operator``, generic metadata)."""
    return ModelEntry(metadata=OPERATOR_METADATA, kind="observation_operator", target=SurfaceObservationOperator)


def _load(name: str) -> Any:
    return importlib.import_module(f"satobs.testing.forward_fixtures.{name}")


def available_models() -> tuple[str, ...]:
    """Return the names in ``MODEL_FIXTURES`` whose fixture module imports and exposes a ``FIXTURE``."""
    out: list[str] = []
    for name in MODEL_FIXTURES:
        try:
            if isinstance(_load(name).FIXTURE, ForwardFixture):
                out.append(name)
        except (ImportError, AttributeError, TypeError):
            continue
    return tuple(out)


class RampHistory(AbstractTimeHistory):
    """Test history ``t - t0`` (not a factor in [0, 1]): turns a static field into a linear-in-time one."""

    t0: Any

    def __call__(self, times: Any) -> Any:
        """Return ``times - t0``."""
        return times - self.t0


def grid_from_points(points_en: Any, nx: int = NX, ny: int = NY) -> RegularGrid:
    """Return a regular grid of ``nx`` by ``ny`` pixels spanning the bounding box of ``points_en`` (span at least 1)."""
    p = np.asarray(points_en, dtype=float)[:, :2]
    lo, hi = p.min(axis=0), p.max(axis=0)
    span = np.maximum(hi - lo, 1.0)
    dx, dy = float(span[0] / nx), float(span[1] / ny)
    return RegularGrid.from_centres(float(lo[0]) + 0.5 * dx, float(lo[1]) + 0.5 * dy, dx, dy, nx, ny, CRS)


def build_spec(
    pixels: Any,
    epochs: Any,
    mask: Any = None,
    *,
    los_sign: str,
    reference_pixel: int = -1,
    reference_epoch: int = -1,
) -> StackSpec:
    """Return a ``StackSpec`` (all valid when ``mask`` is None)."""
    px = jnp.asarray(pixels, dtype=_DTYPE)
    ep = jnp.asarray(epochs, dtype=_DTYPE)
    m = jnp.ones((ep.shape[0], px.shape[0]), dtype=bool) if mask is None else jnp.asarray(mask, dtype=bool)
    return StackSpec(
        pixels=px,
        epochs=ep,
        mask=m,
        los_sign=los_sign,
        reference_pixel=reference_pixel,
        reference_epoch=reference_epoch,
    )


def keep_random(f: Callable[..., Any]) -> Callable[..., Any]:
    """Restore the global ``random`` state after a draw function (beartype hooks consume it; Hypothesis objects)."""

    @functools.wraps(f)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        state = random.getstate()
        try:
            return f(*args, **kwargs)
        finally:
            random.setstate(state)

    return wrapper


def draw_model_subject(draw: Any, name: str, ad: bool) -> tuple[Any, dict[str, Any]]:
    """Draw ``(model, inputs)`` from the fixture of model ``name`` (the builders differ in signature and return)."""
    fx = _load(name).FIXTURE
    builder = fx.subject_builder
    args: list[Any] = []
    if "entry" in inspect.signature(builder).parameters:
        args.append(fx.entry_factory())
    res = draw(builder(*args, ad)) if args else draw(builder(ad))
    if hasattr(res, "instance_or_fn"):
        return res.instance_or_fn, dict(res.inputs)
    return res[0], dict(res[1])


@st.composite
@keep_random
def _subject(draw: Any, ad: bool) -> tuple[Any, dict[str, Any], Any]:
    names = available_models()
    name = draw(st.sampled_from(names))
    model, m_inputs = draw_model_subject(draw, name, ad)
    params = jnp.asarray(m_inputs["params"], dtype=_DTYPE)
    params2 = jnp.asarray(m_inputs.get("params2", m_inputs["params"]), dtype=_DTYPE)
    grid = grid_from_points(m_inputs["points"])
    pixels = grid.centres()
    times = np.asarray(m_inputs["times"], dtype=float)
    step = max(float(np.ptp(times)), 1.0)
    epochs = float(times.min()) + step * np.arange(N_EPOCH)
    inc = draw(st.floats(0.1, 1.3))
    head = draw(st.floats(-math.pi, math.pi))
    side = draw(st.sampled_from(conventions.LOOK_SIDES))
    sign = draw(st.sampled_from(conventions.LOS_SIGNS))
    ref_p = draw(st.sampled_from(_REF_PIXELS))
    ref_e = draw(st.sampled_from(_REF_EPOCHS))
    geometry = ConstantGeometry(jnp.asarray(inc), jnp.asarray(head), side)
    op = SurfaceObservationOperator(model, geometry, CRS)
    spec = build_spec(pixels, epochs, los_sign=sign, reference_pixel=ref_p, reference_epoch=ref_e)
    inputs: dict[str, Any] = {
        **m_inputs,
        "model_name": name,
        "params": params,
        "params2": params2,
        "points": jnp.concatenate([pixels, jnp.zeros((pixels.shape[0], 1))], axis=1),
        "times": jnp.asarray(epochs),
        "spec": spec,
        "grid": grid,
        "incidence": inc,
        "heading": head,
        "look_side": side,
        "a": draw(st.integers(-_GRID_UNIT, _GRID_UNIT)) / _GRID_UNIT,
        "b": draw(st.integers(-_GRID_UNIT, _GRID_UNIT)) / _GRID_UNIT,
    }

    def f(p: Any) -> Any:
        return op.predict(p, spec)

    return op, inputs, (f, (params,)) if ad else None


def subject_builder(ad: bool = False) -> SearchStrategy[Any]:
    """Strategy of ``(instance, inputs, ad)`` triples for ``subjects`` (the ``_Built`` shape of testing.strategies)."""
    return _subject(ad)


class OperatorScene(NamedTuple):
    """An operator, its parameters and spec, and the exact LOS of the Phase 01 analytic scene."""

    operator: SurfaceObservationOperator
    params: Any
    spec: StackSpec
    scene: Scene


def operator_scene(
    pixels: Any,
    epochs: Any,
    mask: Any,
    *,
    kind: str,
    rate: float,
    slope: tuple[float, float],
    incidence: float,
    heading: float,
    look_side: str,
    los_sign: str,
    footprint: Any,
) -> OperatorScene:
    """Rigid-body uplift (``kind="uplift"``) or planar tilt (``"tilt"``) scene, linear in time since ``epochs[0]``.

    The wrapped model is a rigid footprint (``footprint`` must contain every pixel) with ramp history ``t - epochs[0]``,
    centre at the origin; uplift is ``t_u = rate``, tilt is ``om_e = slope[1]``, ``om_n = -slope[0]``. The returned
    scene is the Phase 01 ``uniform_uplift`` or ``planar_tilt`` with exact LOS ``sigma cos(theta) u_u``
    (analytic closed form, independent of the model code).
    """
    from satobs.testing.scenes import planar_tilt  # local: keep the import list small

    px = jnp.asarray(pixels, dtype=_DTYPE)
    ep = jnp.asarray(epochs, dtype=_DTYPE)
    mk = jnp.asarray(mask, dtype=bool)
    model = RigidFootprint(jnp.zeros(3, dtype=_DTYPE), footprint, RampHistory(ep[0]))
    geometry = ConstantGeometry(jnp.asarray(incidence), jnp.asarray(heading), look_side)
    op = SurfaceObservationOperator(model, geometry, CRS)
    spec = build_spec(px, ep, mk, los_sign=los_sign)
    if kind == "uplift":
        params = jnp.asarray([0.0, 0.0, rate, 0.0, 0.0, 0.0], dtype=_DTYPE)
        scene = uniform_uplift(
            px, ep, mk, rate=rate, incidence=incidence, heading=heading, look_side=look_side, los_sign=los_sign
        )
    elif kind == "tilt":
        params = jnp.asarray([0.0, 0.0, 0.0, slope[1], -slope[0], 0.0], dtype=_DTYPE)
        scene = planar_tilt(
            px, ep, mk, slope=slope, incidence=incidence, heading=heading, look_side=look_side, los_sign=los_sign
        )
    else:
        raise ValueError(f"kind={kind!r}; expected 'uplift' or 'tilt'")
    return OperatorScene(op, params, spec, scene)


def _require(subject: Any, name: str) -> None:
    if subject.metadata.key != OPERATOR_KEY:
        raise ValueError(f"invariant {name!r} has no checker for registry key {subject.metadata.key!r}")


def _predict_fn(op: Any, params: Any, spec: StackSpec) -> Any:
    return op.predict(params, spec)


def _predict_stack_fn(op: Any, params: Any, spec: StackSpec) -> Any:
    return op.predict_stack(params, spec)


def _predict_stack_prov_fn(op: Any, params: Any, spec: StackSpec, prov: Any) -> Any:
    return op.predict_stack(params, spec, param_provenance=prov)


def _enu_values_fn(model: Any, params: Any, spec: StackSpec) -> Any:
    from satobs.forward.project import enu_field  # local: only the dense check needs it

    return enu_field(model, params, spec).values


_PREDICT = eqx.filter_jit(_predict_fn)  # one jit object per module: compiled programs are cached across examples
_PREDICT_STACK = eqx.filter_jit(_predict_stack_fn)
_PREDICT_STACK_PROV = eqx.filter_jit(_predict_stack_prov_fn)
_ENU_VALUES = eqx.filter_jit(_enu_values_fn)
_N_OPS_CACHE: dict[tuple[Any, ...], int] = {}


def _jit_predict() -> Callable[..., Any]:
    return _PREDICT


def _n_ops(op: Any, params: Any, spec: StackSpec) -> int:
    """Return the equation count of the ``predict`` jaxpr (derived per case, an upper bound on the arithmetic ops)."""
    key = (
        type(op.model).__name__,
        jnp.shape(params),
        spec.reference_pixel,
        spec.reference_epoch,
        spec.los_sign,
        jnp.shape(spec.mask),
        getattr(op, "downsample", None) is None,
    )
    if key not in _N_OPS_CACHE:  # the equation count depends on structure only, not on values

        def fn(p: Any) -> Any:
            return op.predict(p, spec)

        _N_OPS_CACHE[key] = int(eqn_count(jax.make_jaxpr(fn)(params)))
    return _N_OPS_CACHE[key]


def _respec(spec: StackSpec, **kw: Any) -> StackSpec:
    fields: dict[str, Any] = {
        "pixels": spec.pixels,
        "epochs": spec.epochs,
        "mask": spec.mask,
        "los_sign": spec.los_sign,
        "reference_pixel": spec.reference_pixel,
        "reference_epoch": spec.reference_epoch,
    }
    fields.update(kw)
    return StackSpec(**fields)


def _strength_mix(model: Any, p1: Any, p2: Any, a: float, b: float) -> Any:
    names = [n.strip() for n in model.metadata.conventions["param_order"].split(",")]
    strength = {n.strip() for n in model.metadata.conventions["strength_params"].split(",")}
    mix = [a * p1[i] + b * p2[i] if n in strength else p1[i] for i, n in enumerate(names)]
    return jnp.stack(mix), jnp.stack([p2[i] if n in strength else p1[i] for i, n in enumerate(names)])


def _unref_scale(op: Any, params: Any, spec: StackSpec) -> float:
    """Return ``max |predict|`` with no reference: the size of the terms that referencing cancels (round-off scale)."""
    base = _respec(spec, reference_pixel=-1, reference_epoch=-1)
    return float(jnp.max(jnp.abs(_jit_predict()(op, params, base))))


def _model_internal_scale(model: Any, param_sets: Any, points: Any) -> float:
    """Return the size of the terms a model cancels internally, in LOS units, or 0 when the model has none known.

    Okada sums four signed Chinnery corner terms that cancel (its fixture states the scale), so a comparison of two
    evaluations is bounded against that sum and not against the result. The LOS value is ``g . u`` with
    ``|g| = 1``, hence at most sqrt(3) times the largest ENU component error.
    """
    if model.metadata.key != "forward.okada":
        return 0.0
    from satobs.testing.forward_fixtures.okada import chinnery_scale  # local: only Okada needs it

    return math.sqrt(3.0) * chinnery_scale(model, *param_sets, points=points)


def check_projection_linearity(subject: Any) -> dict[str, float]:
    """Predicted LOS is linear in the strength parameters and equals ``LosProjection.matrix`` on the ENU field.

    Referencing and downsampling are linear, so ``predict(a p1 + b p2) = a predict(p1) + b predict(p2)`` for the
    parameters named in ``conventions["strength_params"]`` (the others held at ``p1``); and, without references or
    downsampling, ``predict`` equals the dense Phase 01 matrix applied to ``vec`` of the ENU field.
    """
    _require(subject, "projection_linearity")
    op, inp = subject.instance_or_fn, subject.inputs
    spec = inp["spec"]
    f = _jit_predict()
    p_mix, p2 = _strength_mix(op.model, inp["params"], inp["params2"], inp["a"], inp["b"])
    lhs = f(op, p_mix, spec)
    rhs = inp["a"] * f(op, inp["params"], spec) + inp["b"] * f(op, p2, spec)
    n_ops = _n_ops(op, inp["params"], spec)
    scale = abs(inp["a"]) * _unref_scale(op, inp["params"], spec) + abs(inp["b"]) * _unref_scale(op, p2, spec)
    scale = max(scale, _model_internal_scale(op.model, (inp["params"], p2, p_mix), inp["points"]))
    defect = float(jnp.max(jnp.abs(lhs - rhs)))
    assert_roundoff(
        defect, scale=scale, n_ops=n_ops, dtype=_DTYPE, label=f"{OPERATOR_KEY} projection_linearity strength"
    )
    plain = _respec(spec, reference_pixel=-1, reference_epoch=-1)
    plain_op = SurfaceObservationOperator(op.model, op.geometry, op.crs)
    enu_values = _ENU_VALUES(op.model, inp["params"], plain)
    mat = LosProjection(op.geometry, plain.los_sign).matrix(plain)
    dense = jnp.reshape(mat @ jnp.reshape(enu_values, (-1,)), plain.mask.shape)
    got = f(plain_op, inp["params"], plain)
    dense_scale = float(jnp.max(jnp.abs(mat) @ jnp.abs(jnp.reshape(enu_values, (-1,)))))  # sum of |terms|
    assert_roundoff(
        float(jnp.max(jnp.abs(got - dense))),
        scale=dense_scale,
        n_ops=n_ops,
        dtype=_DTYPE,
        label=f"{OPERATOR_KEY} projection_linearity dense",
    )
    return {"max_defect": float(jnp.max(jnp.abs(lhs - rhs)))}


def check_reference_invariance_operator(subject: Any) -> dict[str, float]:
    """Check reference invariance of ``predict`` (design section 5), through ``predict`` only.

    With ``P`` the prediction at reference pixel ``p`` and epoch ``r`` and ``U`` the prediction with no reference:
    (a) ``P[:, p] = 0`` and ``P[r, :] = 0`` exactly; (b) a different reference pixel (epoch) ``q`` gives
    ``U - U[:, q]`` (``U - U[q, :]``) to round-off; (c) epoch subsampling to an index set containing ``r`` gives
    ``P[S, :]``; (d) ``P(p, r)`` equals ``P(p, -1)`` minus its row ``r`` (the order of the two references).
    """
    _require(subject, "reference_invariance")
    op, inp = subject.instance_or_fn, subject.inputs
    spec: StackSpec = inp["spec"]
    n_ep, n_pix = (int(s) for s in spec.mask.shape)
    p, r = spec.reference_pixel, spec.reference_epoch
    f = _jit_predict()
    base = _respec(spec, reference_pixel=-1, reference_epoch=-1)
    u0 = np.asarray(f(op, inp["params"], base))
    scale = float(np.max(np.abs(u0)))
    big = np.asarray(f(op, inp["params"], spec))
    n_ops = _n_ops(op, inp["params"], spec)
    defects: list[float] = []
    if p >= 0 and not np.array_equal(big[:, p], np.zeros(n_ep)):
        raise AssertionError(f"{OPERATOR_KEY}: reference pixel column is not exactly 0")
    if r >= 0 and not np.array_equal(big[r, :], np.zeros(n_pix)):
        raise AssertionError(f"{OPERATOR_KEY}: reference epoch row is not exactly 0")
    q = (max(p, 0) + 1) % n_pix
    got_q = np.asarray(f(op, inp["params"], _respec(base, reference_pixel=q)))
    want_q = u0 - u0[:, q : q + 1]
    assert_roundoff(
        float(np.max(np.abs(got_q - want_q))), scale=scale, n_ops=n_ops, dtype=_DTYPE, label="reference pixel change"
    )
    k = (max(r, 0) + 1) % n_ep
    got_k = np.asarray(f(op, inp["params"], _respec(base, reference_epoch=k)))
    want_k = u0 - u0[k : k + 1, :]
    assert_roundoff(
        float(np.max(np.abs(got_k - want_k))), scale=scale, n_ops=n_ops, dtype=_DTYPE, label="reference epoch change"
    )
    if r >= 0:
        pr = np.asarray(f(op, inp["params"], _respec(spec, reference_epoch=-1)))
        d = float(np.max(np.abs(big - (pr - pr[r : r + 1, :]))))
        assert_roundoff(d, scale=scale, n_ops=n_ops, dtype=_DTYPE, label="reference order")
        defects.append(d)
        keep = sorted({r, (r + 1) % n_ep})
        sub = _respec(
            spec,
            epochs=spec.epochs[jnp.asarray(keep)],
            mask=spec.mask[jnp.asarray(keep)],
            reference_epoch=keep.index(r),
        )
        got_s = np.asarray(f(op, inp["params"], sub))
        d = float(np.max(np.abs(got_s - big[keep, :])))
        assert_roundoff(d, scale=scale, n_ops=n_ops, dtype=_DTYPE, label="epoch subsampling")
        defects.append(d)
    return {"max_defect": max(defects, default=0.0)}


def check_provenance_propagation(subject: Any) -> dict[str, float]:
    """``predict_stack`` is SYNTHETIC; MEASURED parameter provenance gives a visible mix; eager equals jitted."""
    _require(subject, "provenance_propagation")
    op, inp = subject.instance_or_fn, subject.inputs
    spec = inp["spec"]
    plain = op.predict_stack(inp["params"], spec)  # the one eager call: eager equals jitted provenance
    own_tags = {ProvenanceTag.SYNTHETIC}
    if set(plain.provenance.tags) != own_tags or not plain.provenance.source.startswith("forward:"):
        raise AssertionError(f"{OPERATOR_KEY}: prediction not SYNTHETIC with a forward source: {plain.provenance}")
    measured = tagged_provenance(ProvenanceTag.MEASURED)
    mixed = _PREDICT_STACK_PROV(op, inp["params"], spec, measured)
    if not mixed.provenance.is_mixed or not describe(mixed.provenance).startswith("MIXED["):
        raise AssertionError(f"{OPERATOR_KEY}: measured parameters did not show as a mix: {mixed.provenance}")
    if ProvenanceTag.MEASURED not in mixed.provenance.tags:
        raise AssertionError(f"{OPERATOR_KEY}: mix lost the MEASURED tag")
    check_not_relabelled(plain.provenance, _PREDICT_STACK(op, inp["params"], spec).provenance)
    jitted = _PREDICT_STACK(op, inp["params"], spec)
    if set(jitted.provenance.tags) != own_tags:
        raise AssertionError(f"{OPERATOR_KEY}: jitted provenance differs: {jitted.provenance}")
    for field in ("tags", "products", "versions", "dates", "source"):
        if getattr(jitted.provenance, field) != getattr(plain.provenance, field):
            raise AssertionError(f"{OPERATOR_KEY}: eager and jitted provenance differ in {field}")
    # Values are not compared here: eager and jitted values differ by model-internal cancellation noise (for the
    # thermal deck ``T - t_ref``), whose scale only the model knows; value agreement is the composition tests' job.
    return {"max_defect": float(jnp.max(jnp.abs(jitted.values - plain.values)))}


def masked_pixels(inputs: Any, margin: float = 0.0) -> bool:
    """Return True where the spec has a masked entry (the operator's own listed set; ``margin`` is unused)."""
    del margin
    return bool(np.any(~np.asarray(inputs["spec"].mask)))


def ad_margin(non_smooth: str, k: int) -> float:
    """Return the margin for a declared set: 0 for the operator's own set, else that of the wrapped model's fixture."""
    if non_smooth == MASKED_PIXELS:
        return 0.0
    for name in available_models():
        try:
            return float(_load(name).FIXTURE.ad_margin(non_smooth, k))
        except (KeyError, ValueError):
            continue
    raise KeyError(f"not a declared non-smooth set of {OPERATOR_KEY} or its wrapped models: {non_smooth!r}")


def _predicates() -> dict[str, Callable[..., Any]]:
    out: dict[str, Callable[..., Any]] = {MASKED_PIXELS: masked_pixels}
    for name in available_models():
        out.update(_load(name).FIXTURE.non_smooth_predicates)
    return out


_CHECKS: dict[str, Callable[[Any], dict[str, float]]] = {
    "projection_linearity": check_projection_linearity,
    "reference_invariance": check_reference_invariance_operator,
    "provenance_propagation": check_provenance_propagation,
}


def _fixture() -> ForwardFixture:
    rigid = _load("rigid").FIXTURE
    return ForwardFixture(
        entry_factory=entry_factory,
        params_strategy=rigid.params_strategy,
        points_strategy=rigid.points_strategy,
        non_smooth_predicates=_predicates(),
        ad_margin=ad_margin,
        subject_builder=subject_builder,
        scene_builder=operator_scene,
        invariant_checks=_CHECKS,
        test_modules=(
            "tests/verification/forward/test_observation_operator.py",
            "tests/unit/forward/test_operator_unit.py",
        ),
        design={"n_pixel_x": float(NX), "n_pixel_y": float(NY), "n_epoch": float(N_EPOCH)},
    )


FIXTURE = _fixture()
