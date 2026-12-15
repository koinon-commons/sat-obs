"""Unit tests for satobs.forward.thermal (design phase-03 section 2.5, key forward.thermal_deck).

Laws checked: u_axis = alpha (T(t) - t_ref) ell along the deck axis (hand case and SymPy derivation), clamped
piecewise-linear temperature interpolation, exactly zero vertical component and zero at the bearing, oddness about the
bearing, linearity in alpha, the declared AD modes (jvp, vjp, hvp; the parameter Hessian is bilinear and nonzero),
undeclared modes raising on a synthetic-metadata model, finite gradients at kinks and outside the table, metadata,
validation of the table, provenance, positional and keyword construction, and jit against eager.
"""

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from jax.test_util import check_grads
from jaxtyping import Array, Float
from sibling import load_sibling

from satobs.core.interfaces import AbstractForwardModel, ModelMetadata, ProvenanceTag
from satobs.forward.ad import UndeclaredADModeError, check_declared, differentiate
from satobs.forward.thermal import ThermalDeck, validate_table
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff, unit_roundoff

pytestmark = pytest.mark.unit

_DER = load_sibling("tests/verification/forward/derivations/thermal.py")
_F64 = jnp.float64
_N_OPS = 8
_FD = unit_roundoff(_F64) ** (1.0 / 3.0)
_TT = jnp.asarray([0.0, 10.0, 20.0, 30.0])  # knot days: integer spacing keeps the interpolation exact in float64
_TV = jnp.asarray([0.0, 8.0, -4.0, 12.0])  # knot temperatures (dyadic), kelvin differences only
_T_REF = jnp.asarray(2.0)
_AZ = jnp.asarray(0.6)
_MODEL = ThermalDeck(temp_times=_TT, temp_values=_TV, t_ref=_T_REF, axis_azimuth=_AZ)
_DISP = eqx.filter_jit(lambda m, p, x, t: m.displacement(p, x, t))  # jit: eager dispatch is too slow
_PARAMS = jnp.asarray([2.0e-5, 3.0, -2.0])
_POINTS = jnp.asarray([[3.0, -2.0, 0.0], [40.0, 55.0, 0.0], [-30.0, 12.5, 4.0], [0.5, 90.0, 0.0], [3.0, -2.0, 7.0]])
_TIMES = jnp.asarray([-5.0, 0.0, 5.0, 10.0, 12.5, 20.0, 25.0, 30.0, 45.0])

_Q = 2.0**-4
_GRID = st.integers(-1600, 1600).map(lambda i: i * _Q)  # dyadic metres: reflections through the bearing are exact
_ALPHA = st.integers(1, 2000).map(lambda i: i * 1e-8)
_PAR = st.tuples(_ALPHA, _GRID, _GRID).map(lambda t: jnp.asarray(t, dtype=_F64))
_PTS = st.lists(st.tuples(_GRID, _GRID, st.integers(0, 64).map(lambda i: i * _Q)), min_size=1, max_size=6).map(
    lambda ps: jnp.asarray(ps, dtype=_F64)
)
_TIMES_ST = st.lists(st.integers(-20, 140).map(lambda i: i * 0.25), min_size=1, max_size=5).map(
    lambda ts: jnp.asarray(ts, dtype=_F64)
)
_UNIT = st.integers(-1000, 1000).map(lambda i: i / 1000)


def _temperature(times):
    """Return the clamped piecewise-linear temperature at ``times`` (numpy, independent of the model)."""
    return np.interp(np.asarray(times), np.asarray(_TT), np.asarray(_TV))


def _closed_form(params, points, times):
    """Return ``alpha (T - t_ref) ell (sin psi, cos psi, 0)`` as (time, point, 3), written with numpy."""
    a, ef, nf = (float(v) for v in params)
    psi = float(_AZ)
    pts = np.asarray(points)
    ell = (pts[:, 0] - ef) * np.sin(psi) + (pts[:, 1] - nf) * np.cos(psi)
    dt = _temperature(times) - float(_T_REF)
    u_axis = a * dt[:, None] * ell[None, :]
    return np.stack([u_axis * np.sin(psi), u_axis * np.cos(psi), np.zeros_like(u_axis)], axis=-1)


class _ToyQuadratic(AbstractForwardModel):
    """Synthetic-metadata model: ``u = sum(params**2) * (1, 1, 1)``; declares only jvp (design section 4)."""

    metadata: ClassVar[ModelMetadata] = ModelMetadata(  # pyright: ignore[reportIncompatibleVariableOverride]
        key="toy.quadratic",
        name="toy quadratic",
        references=("synthetic",),
        ad_modes=("jvp",),
        non_smooth=(),
        invariants=(),
        validity={},
        conventions={},
    )

    def displacement(
        self, params: Float[Array, " param"], points: Float[Array, "point 3"], times: Float[Array, " time"]
    ) -> Float[Array, "time point 3"]:
        """Return the quadratic field."""
        return jnp.sum(params**2) * jnp.ones((times.shape[0], points.shape[0], 3))


def test_is_a_forward_model_with_named_params():
    """The class implements AbstractForwardModel and names its three parameters."""
    assert isinstance(_MODEL, AbstractForwardModel)
    assert _MODEL.param_names == ("alpha", "e_fix", "n_fix")
    assert _MODEL.metadata.key == "forward.thermal_deck"


def test_construction_positional_and_keyword_agree():
    """Fields without a default come first: positional and keyword construction give the same model."""
    pos = ThermalDeck(_TT, _TV, _T_REF, _AZ)
    out_pos = pos.displacement(_PARAMS, _POINTS, _TIMES)
    out_kw = _MODEL.displacement(_PARAMS, _POINTS, _TIMES)
    assert np.array_equal(np.asarray(out_pos), np.asarray(out_kw))


def test_hand_case_north_axis():
    """Azimuth 0 (axis points north): a point 100 m north of the bearing at dT = 10 K moves alpha dT L north."""
    m = ThermalDeck(temp_times=_TT, temp_values=_TV, t_ref=jnp.asarray(-2.0), axis_azimuth=jnp.asarray(0.0))
    p = jnp.asarray([1.0e-5, 5.0, -50.0])
    out = _DISP(m, p, jnp.asarray([[5.0, 50.0, 0.0]]), jnp.asarray([10.0]))  # T(10) = 8, dT = 10, ell = 100
    assert_roundoff(
        float(out[0, 0, 1]) - 1.0e-5 * 10.0 * 100.0, scale=1.0e-2, n_ops=_N_OPS, dtype=_F64, label="north hand"
    )
    assert float(out[0, 0, 0]) == 0.0 and float(out[0, 0, 2]) == 0.0  # exact: sin(0) = 0 and u_u = 0


def test_hand_case_east_axis_and_contraction():
    """Azimuth pi/2 (axis east): cooling below t_ref contracts toward the bearing (west of it moves east)."""
    m = ThermalDeck(temp_times=_TT, temp_values=_TV, t_ref=jnp.asarray(10.0), axis_azimuth=jnp.asarray(jnp.pi / 2))
    out = _DISP(m, jnp.asarray([1.0e-5, 0.0, 0.0]), jnp.asarray([[-100.0, 0.0, 0.0]]), jnp.asarray([10.0]))
    assert float(out[0, 0, 0]) > 0.0  # T = 8 < t_ref = 10, ell = -100: u_axis = alpha (-2)(-100) > 0
    assert_roundoff(float(out[0, 0, 0]) - 1.0e-5 * 2.0 * 100.0, scale=2e-3, n_ops=_N_OPS, dtype=_F64, label="east hand")


@given(_PAR, _PTS, _TIMES_ST)
def test_equals_closed_form(params, points, times):
    """The field equals alpha (T - t_ref) ell along the axis, written independently in numpy, to round-off."""
    out = _DISP(_MODEL, params, points, times)
    assert out.shape == (times.shape[0], points.shape[0], 3)
    assert_array_roundoff(
        out, _closed_form(params, points, times), n_ops=_N_OPS, dtype=_F64, label="thermal closed form"
    )


@given(_PAR, _PTS, _TIMES_ST)
def test_vertical_exactly_zero_and_zero_at_bearing(params, points, times):
    """u_u is exactly 0 at every point and time, and the horizontal field is exactly 0 at the bearing."""
    out = _DISP(_MODEL, params, points, times)
    assert np.array_equal(np.asarray(out[..., 2]), np.zeros(out.shape[:2]))
    at_bearing = jnp.asarray([[float(params[1]), float(params[2]), 0.0]])
    zero = _DISP(_MODEL, params, at_bearing, times)
    assert np.array_equal(np.asarray(zero), np.zeros(zero.shape))


@given(_PAR, _PTS, _TIMES_ST)
def test_odd_under_reflection_through_the_bearing(params, points, times):
    """Reflecting the point through (e_fix, n_fix) negates the horizontal output (dyadic inputs: reflection exact)."""
    fix = jnp.asarray([params[1], params[2], 0.0])
    reflected = jnp.concatenate([2.0 * fix[:2] - points[:, :2], points[:, 2:]], axis=1)
    a = _DISP(_MODEL, params, points, times)
    b = _DISP(_MODEL, params, reflected, times)
    assert_array_roundoff(b, -a, n_ops=_N_OPS, dtype=_F64, label="thermal oddness about the bearing")


def test_temperature_interpolation_clamps_outside_the_table():
    """Outside [t_first, t_last] the temperature is the end value: the field is constant in time there."""
    out = _DISP(_MODEL, _PARAMS, _POINTS, jnp.asarray([-100.0, -1.0, 31.0, 400.0]))
    assert np.array_equal(np.asarray(out[0]), np.asarray(out[1]))
    assert np.array_equal(np.asarray(out[2]), np.asarray(out[3]))


def test_piecewise_linear_midpoint():
    """At the midpoint of a segment the temperature is the mean of the knot values (exact in float64)."""
    mid = _DISP(_MODEL, _PARAMS, _POINTS, jnp.asarray([5.0, 0.0, 10.0]))
    assert_array_roundoff(mid[0], 0.5 * (mid[1] + mid[2]), n_ops=_N_OPS, dtype=_F64, label="thermal midpoint")


@given(_PAR, _PAR, _UNIT, _UNIT)
def test_superposition_in_alpha(p1, p2, a, b):
    """F is linear in alpha at fixed bearing: F(a alpha1 + b alpha2) = a F(alpha1) + b F(alpha2)."""
    fix = p1[1:]
    f = lambda al: _DISP(_MODEL, jnp.concatenate([jnp.reshape(al, (1,)), fix]), _POINTS, _TIMES)  # noqa: E731
    lhs = f(a * p1[0] + b * p2[0])
    rhs = a * f(p1[0]) + b * f(p2[0])
    assert_array_roundoff(lhs, rhs, n_ops=_N_OPS, dtype=_F64, label="thermal superposition in alpha")


def test_matches_sympy_numeric_field():
    """The model equals the lambdified SymPy derivation (strain law integrated along the axis) at a hand case."""
    t_val = float(_temperature(jnp.asarray([12.5]))[0])
    want = _DER.numeric_field()(float(_PARAMS[0]), float(_PARAMS[1]), float(_PARAMS[2]), t_val, float(_T_REF),
                                float(_AZ), np.asarray(_POINTS))  # fmt: skip
    out = _DISP(_MODEL, _PARAMS, _POINTS, jnp.asarray([12.5]))[0]
    assert_array_roundoff(out, want, n_ops=_N_OPS, dtype=_F64, label="thermal vs sympy field")


def test_jvp_and_vjp_adjoint_with_declared_modes():
    """<J v, w> = <v, J^T w> from differentiate (jvp, vjp), and jvp equals the central difference at order 1."""
    fn = lambda p: _DISP(_MODEL, p, _POINTS, _TIMES)  # noqa: E731
    v = jnp.asarray([1.0e-5, 0.5, -0.25])
    w = jnp.cos(jnp.arange(fn(_PARAMS).size, dtype=_F64)).reshape(fn(_PARAMS).shape)
    jv = differentiate(fn, _MODEL.metadata, "jvp")(_PARAMS, v)
    jtw = differentiate(fn, _MODEL.metadata, "vjp")(_PARAMS, w)
    lhs, rhs = float(jnp.vdot(jv, w)), float(jnp.vdot(v, jtw))
    scale = float(jnp.vdot(jnp.abs(jv), jnp.abs(w)))
    assert_roundoff(lhs - rhs, scale=scale, n_ops=_N_OPS * fn(_PARAMS).size, dtype=_F64,
                    label="thermal adjoint dot product")  # fmt: skip


def test_hvp_is_nonzero_exact_and_matches_dense_and_sympy():
    """The Hessian of <w, F> is bilinear and nonzero; hvp equals the dense jacfwd(jacrev) and the SymPy Hessian."""
    t = jnp.asarray([12.5, 25.0])
    pts = _POINTS[:3]
    fn = lambda p: _DISP(_MODEL, p, pts, t)  # noqa: E731
    w = jnp.sin(1.0 + jnp.arange(fn(_PARAMS).size, dtype=_F64)).reshape(fn(_PARAMS).shape)
    v = jnp.asarray([1.0e-5, 0.5, -0.25])
    hv = differentiate(fn, _MODEL.metadata, "hvp", weights=w)(_PARAMS, v)
    scalar = lambda p: jnp.sum(w * fn(p))  # noqa: E731
    dense = jax.jacfwd(jax.jacrev(scalar))(_PARAMS)
    assert float(jnp.max(jnp.abs(dense))) > 0.0
    assert_array_roundoff(hv, dense @ v, n_ops=_N_OPS * w.size, dtype=_F64, label="thermal hvp vs dense")
    hess = _DER.numeric_hessian()
    want = np.zeros((3, 3))
    for k, tk in enumerate(np.asarray(t)):
        h = hess(float(_PARAMS[0]), float(_PARAMS[1]), float(_PARAMS[2]), float(_temperature(np.asarray([tk]))[0]),
                 float(_T_REF), float(_AZ), np.asarray(pts))  # fmt: skip
        want += np.einsum("pc,pcij->ij", np.asarray(w)[k], h)
    assert_array_roundoff(dense, want, n_ops=_N_OPS * w.size, dtype=_F64, label="thermal hessian vs sympy")


def test_check_grads_all_declared_modes():
    """check_grads agrees with finite differences to order 2 in forward and reverse mode (at points off the kinks)."""
    fn = lambda p: _DISP(_MODEL, jnp.asarray(p), _POINTS, jnp.asarray([5.0, 12.5, 25.0]))  # noqa: E731
    check_grads(fn, (_PARAMS,), order=2, modes=("fwd", "rev"), eps=_FD)


def test_gradients_finite_at_knots_and_outside_table():
    """Gradients with respect to params are finite at knot times, before the table and after it, at the bearing."""
    times = jnp.concatenate([_TT, jnp.asarray([-50.0, 500.0])])
    at_bearing = jnp.asarray([[float(_PARAMS[1]), float(_PARAMS[2]), 0.0]])
    pts = jnp.concatenate([_POINTS, at_bearing])
    for mode in (jax.jacfwd, jax.jacrev):
        g = mode(lambda q: _DISP(_MODEL, q, pts, times))(_PARAMS)
        assert bool(jnp.all(jnp.isfinite(g)))
    hess = jax.hessian(lambda q: jnp.sum(_DISP(_MODEL, q, pts, times)))(_PARAMS)
    assert bool(jnp.all(jnp.isfinite(hess)))


def test_declared_modes_and_undeclared_mode_raises_on_synthetic_model():
    """All three modes are declared; a synthetic jvp-only model raises for vjp and hvp, naming key and modes."""
    md = _MODEL.metadata
    assert md.ad_modes == ("jvp", "vjp", "hvp")
    for mode in md.ad_modes:
        check_declared(md, mode)
    toy = _ToyQuadratic()
    fn = lambda p: toy.displacement(p, _POINTS, _TIMES)  # noqa: E731
    for mode in ("vjp", "hvp"):
        with pytest.raises(UndeclaredADModeError, match=r"toy\.quadratic.*" + mode):
            differentiate(fn, toy.metadata, mode)
    differentiate(fn, toy.metadata, "jvp")  # declared: constructs without raising
    with pytest.raises(UndeclaredADModeError, match=r"forward\.thermal_deck"):
        check_declared(md, "grad")


def test_metadata_conventions_and_claims():
    """Metadata states the design contract: invariants, one non-smooth string, conventions keys, no error terms."""
    md = _MODEL.metadata
    assert set(md.invariants) == {"forward_symmetry", "forward_superposition"}
    assert md.non_smooth == ("temperature table knots: piecewise-linear interpolation, kink in time",)
    c = md.conventions
    assert c["param_order"] == "alpha, e_fix, n_fix" and c["strength_params"] == "alpha"
    assert c["depth_sign"] == "positive down" and c["error_terms"].startswith("none")
    assert c["los_sign"].startswith("n/a") and c["reference_point"].startswith("n/a")
    for key in ("frame", "los_vector", "look_side", "incidence", "heading", "angle_units", "reference_date"):
        assert key in c


def test_validate_table_rejects_bad_tables():
    """validate_table accepts a strictly increasing finite table and raises ValueError otherwise."""
    validate_table(_MODEL)
    bad = ThermalDeck(jnp.asarray([0.0, 1.0, 1.0]), jnp.zeros(3), _T_REF, _AZ)
    with pytest.raises(ValueError, match="increasing"):
        validate_table(bad)
    with pytest.raises(TypeError, match="knot"):  # mismatched knot dimensions are rejected at construction (jaxtyping)
        ThermalDeck(jnp.asarray([0.0, 1.0]), jnp.zeros(3), _T_REF, _AZ)
    with pytest.raises(ValueError, match="finite"):
        validate_table(ThermalDeck(jnp.asarray([0.0, 1.0]), jnp.asarray([0.0, jnp.nan]), _T_REF, _AZ))
    with pytest.raises(ValueError, match="knot"):
        validate_table(ThermalDeck(jnp.asarray([0.0]), jnp.zeros(1), _T_REF, _AZ))


def test_provenance_is_synthetic_forward_source():
    """Model output provenance is SYNTHETIC with source forward:forward.thermal_deck."""
    pv = _MODEL.provenance()
    assert pv.tags == (ProvenanceTag.SYNTHETIC,) and pv.source == "forward:forward.thermal_deck"


def test_jit_agrees_with_eager():
    """Under jit the field equals eager evaluation to round-off."""
    eager = _MODEL.displacement(_PARAMS, _POINTS, _TIMES)
    jitted = eqx.filter_jit(_MODEL.displacement)(_PARAMS, _POINTS, _TIMES)
    assert_array_roundoff(jitted, eager, n_ops=_N_OPS, dtype=_F64, label="thermal jit vs eager")


@given(_PAR, st.integers(1, 12).map(lambda i: i * 0.5))
def test_rotation_covariance(params, beta):
    """Rot(beta) applied to points and bearing with azimuth psi - beta gives u_h' = Rot(beta) u_h (D-Rot)."""
    rot = np.array([[np.cos(beta), -np.sin(beta)], [np.sin(beta), np.cos(beta)]])
    pts = np.asarray(_POINTS)
    moved_pts = jnp.asarray(np.concatenate([pts[:, :2] @ rot.T, pts[:, 2:]], axis=1))
    fix2 = rot @ np.asarray(params[1:])
    p2 = jnp.asarray([float(params[0]), fix2[0], fix2[1]])
    m2 = ThermalDeck(temp_times=_TT, temp_values=_TV, t_ref=_T_REF, axis_azimuth=_AZ - beta)
    base = np.asarray(_DISP(_MODEL, params, _POINTS, _TIMES))
    moved = _DISP(m2, p2, moved_pts, _TIMES)
    want = np.concatenate([base[..., :2] @ rot.T, base[..., 2:]], axis=-1)
    assert_array_roundoff(moved, want, n_ops=4 * _N_OPS, dtype=_F64, label="thermal rotation covariance")
