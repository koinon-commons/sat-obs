"""Unit tests for satobs.forward.rigid_body (design phase-03 section 2.6, key forward.rigid_body).

Laws checked: u = t + om x (r - centre) on the footprint and exactly 0 off it, the history factor scaling, linearity in
all six parameters (so the parameter Hessian is zero), the declared AD modes through satobs.forward.ad, finite
gradients at points outside the footprint, rotation covariance for pure om_u, metadata, validity and provenance.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from jax.test_util import check_grads

from satobs.core.interfaces import AbstractForwardModel, ProvenanceTag
from satobs.forward.ad import UndeclaredADModeError, check_declared, differentiate
from satobs.forward.footprint import Footprint
from satobs.forward.history import ConstantHistory, ExponentialHistory, StepHistory
from satobs.forward.rigid_body import OM_MAX, RigidFootprint, validate_params
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff, unit_roundoff

pytestmark = pytest.mark.unit

_F64 = "float64"
_SQUARE = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 8.0], [0.0, 8.0]])
_CENTRE = jnp.asarray([4.0, 3.0, 2.0])
_TIMES = jnp.asarray([0.0, 1.0, 2.0])
_N_OPS = 8
_FD = unit_roundoff(_F64) ** (1.0 / 3.0)

_DISP = eqx.filter_jit(lambda m, p, x, t: m.displacement(p, x, t))  # jit: eager dispatch is too slow for 200 examples
_MODEL = RigidFootprint(centre=_CENTRE, footprint=Footprint.from_polygon(jnp.asarray(_SQUARE), 6))
_INSIDE = jnp.asarray([[1.0, 1.0, 0.0], [5.0, 4.0, 0.5], [9.0, 7.0, 3.0], [2.5, 6.5, -1.0]])
_OUTSIDE = jnp.asarray([[-3.0, 2.0, 0.0], [12.0, 4.0, 1.0], [5.0, 20.0, 0.0], [5.0, -4.0, 2.0]])
_POINTS = jnp.concatenate([_INSIDE, _OUTSIDE])

# Grid-valued draws (multiples of 1/1000 of the range): no subnormals, where a relative round-off bound is void.
_GRID = 1000
_UNIT = st.integers(-_GRID, _GRID).map(lambda i: i / _GRID)
_SMALL_ROT = st.lists(_UNIT.map(lambda x: x * OM_MAX), min_size=3, max_size=3)
_TRANS = st.lists(_UNIT, min_size=3, max_size=3)
_PAR = st.tuples(_TRANS, _SMALL_ROT).map(lambda tr: jnp.asarray(tr[0] + tr[1]))


def _reference(params, points, centre):
    p = np.asarray(params)
    r = np.asarray(points) - np.asarray(centre)
    return p[:3] + np.cross(p[3:], r)


def test_is_a_forward_model_with_named_params():
    """The class implements AbstractForwardModel and names its six parameters."""
    assert isinstance(_MODEL, AbstractForwardModel)
    assert _MODEL.param_names == ("t_e", "t_n", "t_u", "om_e", "om_n", "om_u")
    assert _MODEL.metadata.key == "forward.rigid_body"


@given(_PAR)
def test_on_footprint_equals_translation_plus_cross_product(params):
    """U = t + om x (r - centre) at points inside the footprint, to round-off; shape is (time, point, 3)."""
    out = _DISP(_MODEL, params, _INSIDE, _TIMES)
    assert out.shape == (3, 4, 3)
    want = _reference(params, _INSIDE, _CENTRE)
    for k in range(3):
        assert_array_roundoff(out[k], want, n_ops=_N_OPS, dtype=_F64, label="rigid on-footprint field")


@given(_PAR)
def test_exactly_zero_outside_footprint(params):
    """Points outside the footprint get exactly 0 in all three components and all epochs."""
    out = _DISP(_MODEL, params, _OUTSIDE, _TIMES)
    assert np.array_equal(np.asarray(out), np.zeros((3, 4, 3)))


def test_padding_vertices_do_not_change_the_field():
    """The same polygon at a larger capacity gives an identical field (edges are index-defined)."""
    big = RigidFootprint(centre=_CENTRE, footprint=Footprint.from_polygon(jnp.asarray(_SQUARE), 11))
    p = jnp.asarray([0.1, -0.2, 0.3, 1e-3, -2e-3, 3e-3])
    assert np.array_equal(np.asarray(_DISP(big, p, _POINTS, _TIMES)), np.asarray(_DISP(_MODEL, p, _POINTS, _TIMES)))


def test_history_scales_the_static_field():
    """Constant history is 1; a step history multiplies by 0 before t0 and 1 from t0; exponential follows 1-exp."""
    p = jnp.asarray([0.1, -0.2, 0.3, 1e-3, -2e-3, 3e-3])
    base = _DISP(_MODEL, p, _POINTS, _TIMES)[0]
    step = RigidFootprint(
        centre=_CENTRE, footprint=_MODEL.footprint, history=StepHistory(t0=jnp.asarray(1.0))
    ).displacement(p, _POINTS, _TIMES)
    assert np.array_equal(np.asarray(step[0]), np.zeros((8, 3)))
    assert np.array_equal(np.asarray(step[1]), np.asarray(base))
    assert np.array_equal(np.asarray(step[2]), np.asarray(base))
    tau = jnp.asarray(1.5)
    expo = RigidFootprint(
        centre=_CENTRE, footprint=_MODEL.footprint, history=ExponentialHistory(t0=jnp.asarray(0.0), tau=tau)
    ).displacement(p, _POINTS, _TIMES)
    factor = float(1.0 - np.exp(-2.0 / float(tau)))
    assert_array_roundoff(expo[2], factor * base, n_ops=_N_OPS, dtype=_F64, label="rigid exponential history")
    assert isinstance(_MODEL.history, ConstantHistory)


@given(_PAR, _PAR, _UNIT, _UNIT)
def test_superposition_in_all_six_parameters(p1, p2, a, b):
    """F(a p1 + b p2) = a F(p1) + b F(p2) (linear, no offset)."""
    f = lambda p: _DISP(_MODEL, p, _POINTS, _TIMES)  # noqa: E731
    lhs = f(a * p1 + b * p2)
    rhs = a * f(p1) + b * f(p2)
    assert_array_roundoff(lhs, rhs, n_ops=_N_OPS, dtype=_F64, label="rigid superposition")


@given(_PAR)
def test_jvp_equals_field_of_direction_and_vjp_adjoint(params):
    """Linear map: J v = F(v); and <J v, w> = <v, J^T w> from differentiate (jvp, vjp)."""
    fn = lambda p: _DISP(_MODEL, p, _POINTS, _TIMES)  # noqa: E731
    v = jnp.flip(params)
    w = jnp.cos(jnp.arange(fn(params).size, dtype=_F64)).reshape(fn(params).shape)
    jv = differentiate(fn, _MODEL.metadata, "jvp")(params, v)
    assert_array_roundoff(jv, fn(v), n_ops=_N_OPS, dtype=_F64, label="rigid jvp equals F(v)")
    jtw = differentiate(fn, _MODEL.metadata, "vjp")(params, w)
    lhs, rhs = float(jnp.vdot(jv, w)), float(jnp.vdot(v, jtw))
    assert_roundoff(
        lhs - rhs, scale=float(jnp.vdot(jnp.abs(jv), jnp.abs(w))), n_ops=_N_OPS * fn(params).size, dtype=_F64,
        label="rigid adjoint dot product",
    )  # fmt: skip


@given(_PAR, _PAR)
def test_hvp_is_exactly_zero(params, v):
    """The Hessian with respect to params of <w, F> is zero for a linear map."""
    fn = lambda p: _DISP(_MODEL, p, _POINTS, _TIMES)  # noqa: E731
    w = jnp.sin(1.0 + jnp.arange(fn(params).size, dtype=_F64)).reshape(fn(params).shape)
    hv = differentiate(fn, _MODEL.metadata, "hvp", weights=w)(params, v)
    assert np.array_equal(np.asarray(hv), np.zeros(6))


def test_check_grads_all_declared_modes():
    """check_grads agrees with finite differences to order 2 in forward and reverse mode."""
    fn = lambda p: _DISP(_MODEL, jnp.asarray(p), _POINTS, _TIMES)  # noqa: E731
    p = jnp.asarray([0.1, -0.2, 0.3, 1e-3, -2e-3, 3e-3])
    check_grads(fn, (p,), order=2, modes=("fwd", "rev"), eps=_FD)


def test_gradients_finite_with_points_outside_the_footprint():
    """Both where-branches are finite: the gradient at off-footprint points is finite and exactly 0."""
    p = jnp.asarray([0.1, -0.2, 0.3, 1e-3, -2e-3, 3e-3])
    g = jax.jacfwd(lambda q: _DISP(_MODEL, q, _OUTSIDE, _TIMES))(p)
    assert bool(jnp.all(jnp.isfinite(g))) and np.array_equal(np.asarray(g), np.zeros(g.shape))
    mixed = jax.jacrev(lambda q: _DISP(_MODEL, q, _POINTS, _TIMES))(p)
    assert bool(jnp.all(jnp.isfinite(mixed)))


def test_declared_modes_and_undeclared_mode_raises():
    """All three modes are declared; an unknown mode raises naming the key."""
    md = _MODEL.metadata
    assert md.ad_modes == ("jvp", "vjp", "hvp")
    for mode in md.ad_modes:
        check_declared(md, mode)
    with pytest.raises(UndeclaredADModeError, match=r"forward.rigid_body"):
        check_declared(md, "grad")


@given(_UNIT, st.floats(0.1, 6.0))
def test_vertical_rotation_covariance_for_pure_om_u(om_u, beta):
    """Rot(beta) applied to points, centre and footprint gives u_h' = Rot(beta) u_h, u_u unchanged (pure om_u)."""
    rot = np.array([[np.cos(beta), -np.sin(beta)], [np.sin(beta), np.cos(beta)]])
    fp2 = Footprint.from_polygon(jnp.asarray(_SQUARE @ rot.T), 6)
    centre2 = jnp.asarray(np.concatenate([rot @ np.asarray(_CENTRE[:2]), np.asarray(_CENTRE[2:])]))
    pts2 = jnp.asarray(np.concatenate([np.asarray(_INSIDE[:, :2]) @ rot.T, np.asarray(_INSIDE[:, 2:])], axis=1))
    p = jnp.asarray([0.0, 0.0, 0.0, 0.0, 0.0, om_u])
    base = _DISP(_MODEL, p, _INSIDE, _TIMES)[0]
    moved = _DISP(RigidFootprint(centre=centre2, footprint=fp2), p, pts2, _TIMES)[0]
    want_h = np.asarray(base[:, :2]) @ rot.T
    assert_array_roundoff(
        moved[:, :2], want_h, n_ops=_N_OPS, dtype=_F64, label="rigid rotation covariance (horizontal)"
    )
    assert_array_roundoff(
        moved[:, 2], base[:, 2], n_ops=_N_OPS, dtype=_F64, label="rigid rotation covariance (vertical)"
    )


def test_metadata_conventions_and_claims():
    """Metadata states the design contract: invariants, one non-smooth string, validity, conventions keys."""
    md = _MODEL.metadata
    assert set(md.invariants) == {"forward_symmetry", "forward_superposition"}
    assert md.non_smooth == ("footprint boundary: indicator, not differentiable with respect to vertices",)
    assert md.validity["om"] == (-OM_MAX, OM_MAX)
    c = md.conventions
    assert c["param_order"] == "t_e, t_n, t_u, om_e, om_n, om_u"
    assert c["strength_params"] == "t_e, t_n, t_u, om_e, om_n, om_u"
    assert c["depth_sign"] == "positive down" and c["error_terms"].startswith("none")
    assert c["los_sign"].startswith("n/a") and c["reference_point"].startswith("n/a")
    for key in ("frame", "los_vector", "look_side", "incidence", "heading", "angle_units", "reference_date"):
        assert key in c


def test_validate_params_enforces_small_rotation_limit():
    """validate_params accepts |om| <= OM_MAX and raises ValueError above it or for non-finite entries."""
    validate_params(jnp.asarray([5.0, -5.0, 1.0, OM_MAX, -OM_MAX, 0.0]))
    with pytest.raises(ValueError, match="om"):
        validate_params(jnp.asarray([0.0, 0.0, 0.0, 0.0, 2 * OM_MAX, 0.0]))
    with pytest.raises(ValueError, match="finite"):
        validate_params(jnp.asarray([jnp.nan, 0.0, 0.0, 0.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="six"):
        validate_params(jnp.zeros(5))


def test_provenance_is_synthetic_forward_source():
    """Model output provenance is SYNTHETIC with source forward:forward.rigid_body."""
    pv = _MODEL.provenance()
    assert pv.tags == (ProvenanceTag.SYNTHETIC,) and pv.source == "forward:forward.rigid_body"


def test_jit_agrees_with_eager():
    """Under jit the field is identical to eager evaluation."""
    p = jnp.asarray([0.1, -0.2, 0.3, 1e-3, -2e-3, 3e-3])
    eager = _MODEL.displacement(p, _POINTS, _TIMES)
    jitted = eqx.filter_jit(_MODEL.displacement)(p, _POINTS, _TIMES)
    assert_array_roundoff(jitted, eager, n_ops=_N_OPS, dtype=_F64, label="rigid jit vs eager")
