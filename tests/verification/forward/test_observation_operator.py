"""P03-C05 verification of satobs.forward.observation.SurfaceObservationOperator (design phase-03 2.7, 2.8, 7).

No reference key is read. The operator is checked against an explicit composition written here from Phase 01 parts
(model displacement, manual ``sigma g . u``, manual reference subtraction, dense ``BlockMean.matrix``) that never calls
``satobs.forward.project``; against analytic scenes whose exact LOS is the Phase 01 closed form; against hand-solvable
special-angle LOS values re-derived with SymPy (``derivations/operator.py``); and against the dense matrix form.
Round-off counts ``n_ops`` are derived per case from the jaxpr (equation count of the model plus the composition).
Evaluations go through ``eqx.filter_jit`` (eager dispatch is minutes per example set).
"""

import logging
import math
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
from hypothesis import assume, given
from hypothesis import strategies as st
from sibling import load_sibling  # pyright: ignore[reportMissingImports]  # tests/harness: pytest pythonpath only

from satobs.core.interfaces import AbstractForwardModel, DisplacementStack, ModelMetadata, Provenance, ProvenanceTag
from satobs.forward.footprint import Footprint
from satobs.forward.history import ConstantHistory
from satobs.forward.mogi import MogiSource
from satobs.forward.observation import SurfaceObservationOperator
from satobs.forward.project import enu_field
from satobs.forward.rigid_body import RigidFootprint
from satobs.geometry import conventions
from satobs.geometry.enu import LosProjection
from satobs.geometry.grid import RegularGrid
from satobs.geometry.los import ConstantGeometry, los_unit_vector
from satobs.obs.downsample import BlockMean
from satobs.obs.provenance import check_not_relabelled, describe
from satobs.obs.reference import ReferenceEpoch, ReferencePoint
from satobs.obs.stack import transform_covariance_dense
from satobs.testing.forward_fixtures import operator as fo
from satobs.testing.jaxprs import eqn_count
from satobs.testing.scenes import tagged_provenance
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.verification

der = load_sibling("tests/verification/forward/derivations/operator.py")
LOG = logging.getLogger(__name__)
F64 = "float64"
_LOOKS = (2, 2)
_SIGNS = conventions.LOS_SIGNS
_SIDES = conventions.LOOK_SIDES
_predict = eqx.filter_jit(lambda op, p, spec: op.predict(p, spec))
_disp = eqx.filter_jit(lambda m, p, x, t: m.displacement(p, x, t))
_UNIT = 1000
_SEED_COV = 7  # named constant: seed of the random SPD covariance of the dense-form test


def _model_strategy(name: str):
    @st.composite
    @fo.keep_random
    def draw_one(draw):
        model, inputs = fo.draw_model_subject(draw, name, False)
        return model, inputs

    return draw_one()


def _pixels_epochs(model_inputs):
    grid = fo.grid_from_points(model_inputs["points"])
    times = np.asarray(model_inputs["times"], dtype=float)
    step = max(float(np.ptp(times)), 1.0)
    epochs = float(times.min()) + step * np.arange(fo.N_EPOCH)
    return grid, jnp.asarray(epochs)


def _model_ops(model, params, points, epochs) -> int:
    return int(eqn_count(jax.make_jaxpr(lambda p: model.displacement(p, points, epochs))(params)))


@pytest.mark.parametrize("name", fo.available_models())
@given(data=st.data())
def test_operator_equals_composition(name, data):
    """Predict equals model -> manual g.u -> manual reference -> BlockMean.matrix, to round-off (all models)."""
    model, inp = data.draw(_model_strategy(name))
    params = jnp.asarray(inp["params"], dtype=F64)
    grid, epochs = _pixels_epochs(inp)
    pixels = grid.centres()
    inc = data.draw(st.floats(0.1, 1.3))
    head = data.draw(st.floats(-math.pi, math.pi))
    side, sign = data.draw(st.sampled_from(_SIDES)), data.draw(st.sampled_from(_SIGNS))
    ref_p, ref_e = data.draw(st.sampled_from([-1, 5])), data.draw(st.sampled_from([-1, 1]))
    geometry = ConstantGeometry(jnp.asarray(inc), jnp.asarray(head), side)
    op = SurfaceObservationOperator(model, geometry, fo.CRS, downsample=BlockMean(grid, _LOOKS))
    spec = fo.build_spec(pixels, epochs, los_sign=sign, reference_pixel=ref_p, reference_epoch=ref_e)
    points = jnp.concatenate([pixels, jnp.zeros((pixels.shape[0], 1))], axis=1)
    u = _disp(model, params, points, epochs)
    assume(bool(jnp.all(jnp.isfinite(u))))
    g = los_unit_vector(jnp.asarray(inc), jnp.asarray(head), side)
    los = conventions.los_sign_factor(sign) * jnp.sum(u * g, axis=-1)
    ref = los
    if ref_p >= 0:
        ref = ref - ref[:, ref_p : ref_p + 1]
    if ref_e >= 0:
        ref = ref - ref[ref_e : ref_e + 1, :]
    mat = BlockMean(grid, _LOOKS).matrix(spec)
    manual = jnp.reshape(mat @ jnp.reshape(ref, (-1,)), (epochs.shape[0], -1))
    got = _predict(op, params, spec)
    n_ops = _model_ops(model, params, points, epochs) + 8 + int(pixels.shape[0])  # dot, sign, 2 refs, block sum
    scale = float(jnp.max(jnp.abs(los)))
    defect = float(jnp.max(jnp.abs(got - manual)))
    LOG.info("composition %s defect=%.3e scale=%.3e n_ops=%d", name, defect, scale, n_ops)
    assert_roundoff(defect, scale=scale, n_ops=n_ops, dtype=F64, label=f"operator composition {name}")


def _big_footprint(grid: RegularGrid) -> Footprint:
    """Return a counter-clockwise rectangle that strictly contains every pixel of ``grid``."""
    px = np.asarray(grid.centres())
    lo, hi = px.min(axis=0) - 1.0, px.max(axis=0) + 1.0
    return Footprint.from_polygon(jnp.asarray([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]), 6)


_DYADIC = st.integers(-64, 64).map(lambda i: i / 8.0)
_RATE = st.integers(-_UNIT, _UNIT).map(lambda i: i / _UNIT)
_SLOPE = st.integers(-10, 10).map(lambda i: i * 1e-3)


@given(
    kind=st.sampled_from(["uplift", "tilt"]),
    x0=_DYADIC,
    y0=_DYADIC,
    rate=_RATE,
    sx=_SLOPE,
    sy=_SLOPE,
    inc=st.floats(0.0, 1.4),
    head=st.floats(-math.pi, math.pi),
    side=st.sampled_from(_SIDES),
    sign=st.sampled_from(_SIGNS),
)
def test_operator_analytic_scenes(kind, x0, y0, rate, sx, sy, inc, head, side, sign):
    """Rigid uplift t_u and a planar tilt give the Phase 01 scene LOS ``sigma cos(theta) u_u`` exactly."""
    grid = RegularGrid(x0=x0, y0=y0, dx=1.0, dy=1.0, nx=fo.NX, ny=fo.NY, crs=fo.CRS)
    epochs = jnp.asarray([10.0, 11.0, 13.5])
    mask = jnp.ones((3, fo.NX * fo.NY), dtype=bool)
    sc = fo.operator_scene(
        grid.centres(),
        epochs,
        mask,
        kind=kind,
        rate=rate,
        slope=(sx, sy),
        incidence=inc,
        heading=head,
        look_side=side,
        los_sign=sign,
        footprint=_big_footprint(grid),
    )
    got = _predict(sc.operator, sc.params, sc.spec)
    n_ops = 24
    scale = float(jnp.max(jnp.abs(sc.scene.los))) + float(jnp.max(jnp.abs(got)))
    assert_roundoff(
        float(jnp.max(jnp.abs(got - sc.scene.los))), scale=scale, n_ops=n_ops, dtype=F64, label=f"scene {kind}"
    )
    field = enu_field(sc.operator.model, sc.params, sc.spec)
    assert_array_roundoff(field.values, sc.scene.enu.values, n_ops=n_ops, dtype=F64, label=f"scene {kind} ENU")


_ANGLES = {"0": sp.Integer(0), "pi/6": sp.pi / 6, "pi/4": sp.pi / 4}
_HEADINGS = {"north": sp.Integer(0), "east": sp.pi / 2}


@pytest.mark.parametrize("inc_name", list(_ANGLES))
@pytest.mark.parametrize("head_name", list(_HEADINGS))
@pytest.mark.parametrize("side", _SIDES)
@pytest.mark.parametrize("sign", _SIGNS)
@given(
    t=st.lists(st.integers(-_UNIT, _UNIT).map(lambda i: i / _UNIT), min_size=3, max_size=3),
)
def test_operator_los_hand_solvable_rigid(inc_name, head_name, side, sign, t):
    """Rigid translation at special angles: LOS equals the exact SymPy value (surds, not float trig) to round-off."""
    inc, head = _ANGLES[inc_name], _HEADINGS[head_name]
    expr = der.exact_los((der.u_e, der.u_n, der.u_u), inc, head, side, sign)
    want_fn = sp.lambdify((der.u_e, der.u_n, der.u_u), expr, "numpy")
    fp = Footprint.from_polygon(jnp.asarray([[-1.0, -1.0], [9.0, -1.0], [9.0, 9.0], [-1.0, 9.0]]), 4)
    model = RigidFootprint(jnp.zeros(3), fp, ConstantHistory())
    geometry = ConstantGeometry(jnp.asarray(float(inc)), jnp.asarray(float(head)), side)
    op = SurfaceObservationOperator(model, geometry, fo.CRS)
    px = jnp.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    spec = fo.build_spec(px, [0.0, 1.0], None, los_sign=sign)
    params = jnp.asarray([t[0], t[1], t[2], 0.0, 0.0, 0.0])
    got = np.asarray(_predict(op, params, spec))
    want = float(want_fn(t[0], t[1], t[2]))
    assert_roundoff(float(np.max(np.abs(got - want))), scale=1.0, n_ops=16, dtype=F64, label="hand-solvable rigid LOS")


_PHI = {"east": (sp.Integer(0), (1.0, 0.0)), "north": (sp.pi / 2, (0.0, 1.0)), "west": (sp.pi, (-1.0, 0.0))}


@pytest.mark.parametrize("inc_name", list(_ANGLES))
@pytest.mark.parametrize("head_name", list(_HEADINGS))
@pytest.mark.parametrize("side", _SIDES)
@pytest.mark.parametrize("phi_name", list(_PHI))
@given(
    r=st.integers(1, 64).map(lambda i: i * 4.0),
    d=st.integers(4, 64).map(lambda i: i * 4.0),
    nu=st.sampled_from([0.0, 0.25, 0.5]),
    sign=st.sampled_from(_SIGNS),
)
def test_operator_mogi_hand_solvable(inc_name, head_name, side, phi_name, r, d, nu, sign):
    """Mogi LOS at special angles equals ``sigma u_u (cos t - s sin t (r/d) cos(a + phi))`` with u_u from the field."""
    inc, head = _ANGLES[inc_name], _HEADINGS[head_name]
    phi, (ce, cn) = _PHI[phi_name]
    closed = der.radial_field_los()
    sub = {
        der.theta: inc,
        der.alpha: head,
        der.s: der.LOOK_SIDE_S[side],
        der.sigma: der.LOS_SIGN_SIGMA[sign],
        der.phi: phi,
        der.ratio: sp.Rational(r) / sp.Rational(d),
    }
    factor = float(sp.simplify(closed.subs(sub) / der.u_u))  # LOS per unit u_u, exact surd evaluated once
    model = MogiSource(jnp.asarray(nu))
    geometry = ConstantGeometry(jnp.asarray(float(inc)), jnp.asarray(float(head)), side)
    op = SurfaceObservationOperator(model, geometry, fo.CRS)
    px = jnp.asarray([[r * ce, r * cn]])
    spec = fo.build_spec(px, [0.0], None, los_sign=sign)
    params = jnp.asarray([0.0, 0.0, d, 1.0e6])
    got = float(_predict(op, params, spec)[0, 0])
    uu = float(_disp(model, params, jnp.concatenate([px, jnp.zeros((1, 1))], axis=1), jnp.asarray([0.0]))[0, 0, 2])
    assert_roundoff(got - factor * uu, scale=abs(uu), n_ops=64, dtype=F64, label="mogi hand-solvable LOS")


class _Toy(AbstractForwardModel):
    """Linear toy model ``u = (p0, p1, p2) * (1 + e) * epoch`` used only for the dense matrix and mask checks."""

    metadata: ClassVar[ModelMetadata] = RigidFootprint.metadata  # pyright: ignore[reportIncompatibleVariableOverride]

    def displacement(self, params, points, times):
        return times[:, None, None] * (1.0 + points[None, :, :1]) * params[None, None, :3]


def _chain_specs(spec, p, r):
    """Return the specs seen by the reference transforms and by the downsampler (zero stacks, Phase 01 only)."""
    st0 = DisplacementStack(jnp.zeros(spec.mask.shape), spec, Provenance.synthetic("test"))
    s1 = st0
    spec1 = s1.spec
    if p >= 0:
        s1 = ReferencePoint(p)(s1)
    spec2 = s1.spec
    if r >= 0:
        s1 = ReferenceEpoch(r)(s1)
    return spec1, spec2, s1.spec


@given(
    mask_flat=st.lists(st.booleans(), min_size=3 * fo.NX * fo.NY, max_size=3 * fo.NX * fo.NY),
    p=st.sampled_from([-1, 0, 5]),
    r=st.sampled_from([-1, 0, 2]),
    side=st.sampled_from(_SIDES),
    sign=st.sampled_from(_SIGNS),
    params=st.lists(st.integers(-_UNIT, _UNIT).map(lambda i: i / _UNIT), min_size=3, max_size=3),
)
def test_operator_dense_matrix_form(mask_flat, p, r, side, sign, params):
    """For a linear-strength model, predict = M s with M from Phase 01 matrices; output covariance is M C M^T."""
    grid = RegularGrid(x0=0.0, y0=0.0, dx=2.0, dy=2.0, nx=fo.NX, ny=fo.NY, crs=fo.CRS)
    mask = jnp.asarray(np.asarray(mask_flat, dtype=bool).reshape(3, -1))
    assume(bool(np.all(np.asarray(mask)[:, p]) if p >= 0 else True))
    epochs = jnp.asarray([1.0, 2.0, 4.0])
    spec = fo.build_spec(grid.centres(), epochs, mask, los_sign=sign, reference_pixel=p, reference_epoch=r)
    geometry = ConstantGeometry(jnp.asarray(0.7), jnp.asarray(0.4), side)
    model = _Toy()
    op = SurfaceObservationOperator(model, geometry, fo.CRS, downsample=BlockMean(grid, _LOOKS))
    s = jnp.asarray(params)
    got = _predict(op, s, spec)
    points = jnp.concatenate([grid.centres(), jnp.zeros((grid.centres().shape[0], 1))], axis=1)
    gmat = jax.jacfwd(lambda q: _disp(model, q, points, epochs).reshape(-1))(s)  # (epoch pixel 3, 3), exactly linear
    spec1, spec2, spec3 = _chain_specs(spec, p, r)
    lmat = LosProjection(geometry, sign).matrix(spec)
    rp = ReferencePoint(p).matrix(spec1) if p >= 0 else jnp.eye(lmat.shape[0])
    re = ReferenceEpoch(r).matrix(spec2) if r >= 0 else jnp.eye(lmat.shape[0])
    dm = BlockMean(grid, _LOOKS).matrix(spec3)
    big = dm @ re @ rp @ lmat @ gmat
    want = jnp.reshape(big @ s, got.shape)
    assert_array_roundoff(got, want, n_ops=2 * int(lmat.shape[1]) + 64, dtype=F64, label="operator dense matrix form")
    n = lmat.shape[0]
    a = jax.random.normal(jax.random.PRNGKey(_SEED_COV), (n, n))
    cov = a @ a.T + jnp.eye(n)  # symmetric positive definite
    c1 = transform_covariance_dense(ReferencePoint(p), spec1, cov) if p >= 0 else cov
    c2 = transform_covariance_dense(ReferenceEpoch(r), spec2, c1) if r >= 0 else c1
    c3 = transform_covariance_dense(BlockMean(grid, _LOOKS), spec3, c2)
    mm = dm @ re @ rp
    assert_array_roundoff(c3, mm @ cov @ mm.T, n_ops=4 * n, dtype=F64, label="operator covariance M C M^T")


def _pole_model(e0: float, n0: float):
    class _Pole(AbstractForwardModel):
        metadata: ClassVar[ModelMetadata] = RigidFootprint.metadata  # pyright: ignore[reportIncompatibleVariableOverride]

        def displacement(self, params, points, times):
            r = jnp.sqrt((points[:, 0] - e0) ** 2 + (points[:, 1] - n0) ** 2)
            f = params[0] * jnp.log(r) + params[1] / r  # -inf / inf at the pole
            return times[:, None, None] * jnp.stack([f, f, f], axis=-1)[None]

    return _Pole()


def test_operator_masking_pole_and_per_epoch_nan():
    """A fully masked pixel at a singular point never reaches values or gradients; NaN at masked entries is inert."""
    pixels = jnp.asarray([[1.0, 1.0], [2.0, 3.0], [4.0, 1.0], [3.0, 3.0]])
    epochs = jnp.asarray([1.0, 2.0])
    geometry = ConstantGeometry(jnp.asarray(0.6), jnp.asarray(0.3), "right")
    op = SurfaceObservationOperator(_pole_model(2.0, 3.0), geometry, fo.CRS)
    mask = jnp.asarray([[True, False, True, True], [True, False, True, True]])
    spec = fo.build_spec(pixels, epochs, mask, los_sign="toward_satellite")
    params = jnp.asarray([0.5, 0.25])
    out = _predict(op, params, spec)
    jac = jax.jit(jax.jacfwd(lambda q: op.predict(q, spec)))(params)
    assert bool(jnp.all(jnp.isfinite(out))) and bool(jnp.all(jnp.isfinite(jac)))
    assert np.array_equal(np.asarray(out)[:, 1], np.zeros(2))
    assert np.array_equal(np.asarray(jac)[:, 1, :], np.zeros((2, 2)))
    # per-epoch mask: the model returns NaN at (epoch 0, pixel 3) only; masking that entry makes it inert
    nan_model = _NanAt(epoch=0, pixel=3)
    op2 = SurfaceObservationOperator(nan_model, geometry, fo.CRS)
    mask2 = jnp.asarray([[True, True, True, False], [True, True, True, True]])
    spec2 = fo.build_spec(pixels, epochs, mask2, los_sign="toward_satellite")
    p2 = jnp.asarray([0.5, 0.25, 0.1])
    out2 = _predict(op2, p2, spec2)
    jac2 = jax.jit(jax.jacfwd(lambda q: op2.predict(q, spec2)))(p2)
    assert bool(jnp.all(jnp.isfinite(out2))) and bool(jnp.all(jnp.isfinite(jac2)))
    assert float(out2[0, 3]) == 0.0 and np.array_equal(np.asarray(jac2)[0, 3], np.zeros(3))
    full = _predict(op2, p2, fo.build_spec(pixels, epochs, jnp.ones((2, 4), dtype=bool), los_sign="toward_satellite"))
    assert bool(jnp.isnan(full[0, 3]))  # unmasked, the NaN does reach the output: the mask is what protects it


class _NanAt(AbstractForwardModel):
    epoch: int = eqx.field(static=True)
    pixel: int = eqx.field(static=True)
    metadata: ClassVar[ModelMetadata] = RigidFootprint.metadata  # pyright: ignore[reportIncompatibleVariableOverride]

    def displacement(self, params, points, times):
        base = times[:, None, None] * points[None, :, :1] * params[None, None, :3]
        base = jnp.broadcast_to(base, (times.shape[0], points.shape[0], 3))
        return base.at[self.epoch, self.pixel, :].set(jnp.nan)


def test_operator_masked_reference_masks_epoch_and_empty_stack():
    """A masked reference pixel masks its epoch (Phase 01 D4''); a stack with no valid entry is rejected eagerly."""
    fp = Footprint.from_polygon(jnp.asarray([[-1.0, -1.0], [9.0, -1.0], [9.0, 9.0], [-1.0, 9.0]]), 4)
    model = RigidFootprint(jnp.zeros(3), fp, ConstantHistory())
    op = SurfaceObservationOperator(model, ConstantGeometry(jnp.asarray(0.5), jnp.asarray(0.2), "left"), fo.CRS)
    px = jnp.asarray([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    mask = jnp.asarray([[True, True, True], [False, True, True]])
    spec = fo.build_spec(px, [0.0, 1.0], mask, los_sign="away_from_satellite", reference_pixel=0)
    params = jnp.asarray([0.1, 0.2, 0.3, 0.0, 0.0, 0.0])
    stack = op.predict_stack(params, spec)
    assert not bool(jnp.any(stack.spec.mask[1]))
    assert np.array_equal(np.asarray(stack.values)[1], np.zeros(3))
    assert np.array_equal(np.asarray(stack.values)[:, 0], np.zeros(2))
    empty = fo.build_spec(px, [0.0, 1.0], jnp.zeros((2, 3), dtype=bool), los_sign="toward_satellite")
    with pytest.raises(ValueError, match="no valid entry"):
        op.predict_stack(params, empty)
    assert np.array_equal(np.asarray(_predict(op, params, empty)), np.zeros((2, 3)))


@given(sign=st.sampled_from(_SIGNS), side=st.sampled_from(_SIDES))
def test_operator_los_sign_authority(sign, side):
    """None follows the spec; flipping the spec sign negates exactly; an equal string passes; an unequal one raises."""
    other = next(s for s in _SIGNS if s != sign)
    fp = Footprint.from_polygon(jnp.asarray([[-1.0, -1.0], [9.0, -1.0], [9.0, 9.0], [-1.0, 9.0]]), 4)
    model = RigidFootprint(jnp.zeros(3), fp, ConstantHistory())
    geometry = ConstantGeometry(jnp.asarray(0.9), jnp.asarray(1.1), side)
    px = jnp.asarray([[1.0, 1.0], [2.0, 2.0]])
    params = jnp.asarray([0.1, -0.2, 0.3, 0.001, 0.002, 0.0])
    op = SurfaceObservationOperator(model, geometry, fo.CRS)
    a = _predict(op, params, fo.build_spec(px, [0.0], None, los_sign=sign))
    b = _predict(op, params, fo.build_spec(px, [0.0], None, los_sign=other))
    assert np.array_equal(np.asarray(a), -np.asarray(b))  # exact negation, no rounding
    equal = SurfaceObservationOperator(model, geometry, fo.CRS, los_sign=sign)
    assert np.array_equal(
        np.asarray(_predict(equal, params, fo.build_spec(px, [0.0], None, los_sign=sign))), np.asarray(a)
    )
    wrong = SurfaceObservationOperator(model, geometry, fo.CRS, los_sign=other)
    spec = fo.build_spec(px, [0.0], None, los_sign=sign)
    for call in (
        lambda: wrong.predict(params, spec),
        lambda: wrong.predict_stack(params, spec),
        lambda: wrong.output_spec(spec),
    ):
        with pytest.raises(ValueError, match=f"{other}.*{sign}"):
            call()


def test_operator_provenance():
    """Output is SYNTHETIC; MEASURED parameter provenance shows as a mix; never relabelled MEASURED."""
    fp = Footprint.from_polygon(jnp.asarray([[-1.0, -1.0], [9.0, -1.0], [9.0, 9.0], [-1.0, 9.0]]), 4)
    model = RigidFootprint(jnp.zeros(3), fp, ConstantHistory())
    op = SurfaceObservationOperator(model, ConstantGeometry(jnp.asarray(0.5), jnp.asarray(0.2), "right"), fo.CRS)
    spec = fo.build_spec(jnp.asarray([[1.0, 1.0], [2.0, 2.0]]), [0.0, 1.0], None, los_sign="toward_satellite")
    params = jnp.asarray([0.1, 0.2, 0.3, 0.0, 0.0, 0.0])
    plain = op.predict_stack(params, spec)
    assert plain.provenance.tags == (ProvenanceTag.SYNTHETIC,)
    assert plain.provenance.source == f"forward:{model.metadata.key}"
    for tag in (ProvenanceTag.MEASURED, ProvenanceTag.MEASURED_REPROCESSED):
        mixed = op.predict_stack(params, spec, param_provenance=tagged_provenance(tag))
        assert mixed.provenance.is_mixed and tag in mixed.provenance.tags
        assert describe(mixed.provenance).startswith("MIXED[")
        assert ProvenanceTag.SYNTHETIC in mixed.provenance.tags
        with pytest.raises(ValueError, match="relabelled"):
            check_not_relabelled(plain.provenance, mixed.provenance)
    check_not_relabelled(plain.provenance, op.predict_stack(params, spec).provenance)


@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:4979"])
def test_operator_geographic_crs_raises(crs):
    """A geographic CRS is rejected at construction; a projected one is accepted; malformed labels raise."""
    fp = Footprint.from_polygon(jnp.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]), 4)
    model = RigidFootprint(jnp.zeros(3), fp, ConstantHistory())
    geometry = ConstantGeometry(jnp.asarray(0.5), jnp.asarray(0.2), "right")
    with pytest.raises(ValueError, match="geographic"):
        SurfaceObservationOperator(model, geometry, crs)
    SurfaceObservationOperator(model, geometry, fo.CRS)
    with pytest.raises(ValueError, match="EPSG"):
        SurfaceObservationOperator(model, geometry, "not-a-crs")
