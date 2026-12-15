"""Unit tests for satobs.forward.mogi.MogiSource and its fixture module (design phase-03 2.2, section 10).

Laws checked: hand-solvable special points of the point-dilatation field (D-Mogi), field order and final-class
construction (design M2), exact non-smooth strings and metadata, double-where branch finiteness for ``d <= 0``,
dtype preservation, absence of the ``while`` primitive and the declared AD modes through ``check_grads``.
Reference keys: none (the registry value is checked in tests/verification/forward/test_mogi.py).
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from jax.test_util import check_grads

from satobs.forward.ad import UndeclaredADModeError, check_declared, differentiate
from satobs.forward.history import ExponentialHistory, StepHistory
from satobs.forward.mogi import MOGI_NON_SMOOTH, MogiSource
from satobs.geometry import conventions
from satobs.testing.forward_fixtures.mogi import FIXTURE, mogi_params
from satobs.testing.jaxprs import primitive_counts
from satobs.testing.strategies import FD_STEP, Subject
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

_NU = st.floats(0.0, 0.5, allow_subnormal=False)
_D = st.floats(10.0, 5.0e3, allow_subnormal=False)
_DV = st.floats(1.0e4, 1.0e8, allow_subnormal=False)
_OFF = st.floats(-1.0e4, 1.0e4, allow_subnormal=False)
_T = jnp.asarray([0.0, 1.0])
_disp = eqx.filter_jit(lambda m, p, pts, t: m.displacement(p, pts, t))  # eager dispatch is ~50 ms per call


def test_construct_positionally_and_by_keyword():
    """Every field without a default precedes every defaulted one: both construction styles agree (design M2)."""
    nu = jnp.asarray(0.25)
    a, b = MogiSource(nu), MogiSource(poisson=nu)
    assert float(a.poisson) == float(b.poisson) and a.param_names == b.param_names == ("e_s", "n_s", "d", "dV")
    with pytest.raises(TypeError):
        MogiSource()  # pyright: ignore[reportCallIssue]  # poisson has no default


def test_metadata_strings_and_conventions():
    """Non-smooth strings are the exact design strings; conventions carry the nine Phase 01 keys and four more."""
    meta = MogiSource.metadata
    assert meta.key == "forward.mogi" and meta.ad_modes == ("jvp", "vjp", "hvp")
    assert (
        meta.non_smooth
        == MOGI_NON_SMOOTH
        == (
            "d=0 with r=0: source reaches the surface, field singular",
            "d<0: source above the free surface, invalid",
        )
    )
    assert set(meta.invariants) == {"forward_symmetry", "forward_superposition"}
    for k in (*conventions.REQUIRED_CONVENTION_KEYS, "param_order", "strength_params", "depth_sign", "error_terms"):
        assert k in meta.conventions, k
    assert meta.conventions["param_order"] == "e_s,n_s,d,dV" and meta.conventions["strength_params"] == "dV"
    assert meta.conventions["depth_sign"] == "positive down" and meta.conventions["error_terms"].startswith("none")
    assert meta.validity["d"][0] == 0.0 and meta.validity["poisson"] == (0.0, 0.5)
    assert FIXTURE.entry_factory().metadata is meta and FIXTURE.entry_factory().kind == "forward_model"


@given(nu=_NU, d=_D, dv=_DV)
def test_point_above_source_is_pure_uplift(nu, d, dv):
    """At r = 0 the field is vertical: u_u = (1 - nu) dV / (pi d^2), u_e = u_n = 0 exactly (D-Mogi)."""
    m = MogiSource(jnp.asarray(nu))
    u = _disp(m, jnp.asarray([3.0, -5.0, d, dv]), jnp.asarray([[3.0, -5.0, 0.0]]), _T[:1])
    assert u.shape == (1, 1, 3)
    assert float(u[0, 0, 0]) == 0.0 and float(u[0, 0, 1]) == 0.0
    want = (1.0 - nu) * dv / (math.pi * d**2)
    assert_roundoff(float(u[0, 0, 2]) - want, scale=want, n_ops=8, dtype="float64", label="mogi unit uplift at r=0")


@given(nu=_NU, d=_D, dv=_DV, off=_OFF)
def test_horizontal_direction_is_radial_outward(nu, d, dv, off):
    """For dV > 0 a point due east of the source moves east (u_e > 0, u_n = 0): inflation pushes outward."""
    if off < 1.0:
        off = 1.0 + abs(off)
    m = MogiSource(jnp.asarray(nu))
    u = _disp(m, jnp.asarray([0.0, 0.0, d, dv]), jnp.asarray([[off, 0.0, 0.0]]), _T[:1])[0, 0]
    assert float(u[0]) > 0.0 and float(u[1]) == 0.0 and float(u[2]) > 0.0


def test_height_of_points_is_not_used():
    """The free-surface field does not depend on ``points[:, 2]`` (documented limitation)."""
    m = MogiSource(jnp.asarray(0.3))
    p = jnp.asarray([1.0, 2.0, 100.0, 1.0e6])
    a = m.displacement(p, jnp.asarray([[50.0, 60.0, 0.0]]), _T)
    b = m.displacement(p, jnp.asarray([[50.0, 60.0, 7.0]]), _T)
    assert np.array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("d", [0.0, -1.0, -250.0])
def test_nonpositive_depth_is_nan_not_clamped(d):
    """Depth <= 0 is outside validity: the field is NaN everywhere (never clamped or mirrored), shape unchanged."""
    m = MogiSource(jnp.asarray(0.25))
    u = m.displacement(jnp.asarray([0.0, 0.0, d, 1.0e6]), jnp.asarray([[0.0, 0.0, 0.0], [30.0, 40.0, 0.0]]), _T)
    assert u.shape == (2, 2, 3) and bool(jnp.all(jnp.isnan(u)))


@pytest.mark.parametrize("d", [0.0, -1.0, 1.0e-12, 1.0])
def test_derivatives_are_finite_on_both_branches(d):
    """Double where: the Jacobian w.r.t. params is finite on the invalid branch (d <= 0, r = 0) and for d > 0."""
    m = MogiSource(jnp.asarray(0.25))
    pts = jnp.asarray([[0.0, 0.0, 0.0], [30.0, 40.0, 0.0]])

    def f(p):
        return jnp.nan_to_num(m.displacement(p, pts, _T), nan=0.0)

    jac = jax.jacfwd(f)(jnp.asarray([0.0, 0.0, d, 1.0e6]))
    assert bool(jnp.all(jnp.isfinite(jac)))
    jac_r = jax.jacrev(f)(jnp.asarray([0.0, 0.0, d, 1.0e6]))
    assert bool(jnp.all(jnp.isfinite(jac_r)))


def test_dtype_and_shape_follow_inputs():
    """Library code is dtype generic: float32 inputs give float32 outputs of shape (time, point, 3)."""
    m = MogiSource(jnp.asarray(0.25, dtype=jnp.float32))
    p = jnp.asarray([0.0, 0.0, 100.0, 1.0e5], dtype=jnp.float32)
    pts = jnp.asarray([[10.0, 20.0, 0.0], [0.0, 0.0, 0.0], [5.0, 5.0, 0.0]], dtype=jnp.float32)
    u = m.displacement(p, pts, jnp.asarray([0.0, 1.0, 2.0, 3.0], dtype=jnp.float32))
    assert u.dtype == jnp.float32 and u.shape == (4, 3, 3)


def test_time_axis_and_history_factor():
    """u(t) = history(t) u_static: a Step history zeroes the epochs before t0 exactly, an exponential one scales."""
    p = jnp.asarray([0.0, 0.0, 100.0, 1.0e6])
    pts = jnp.asarray([[10.0, 20.0, 0.0]])
    t = jnp.asarray([0.0, 1.0, 2.0, 3.0])
    static = MogiSource(jnp.asarray(0.25)).displacement(p, pts, t)
    assert bool(jnp.all(static == static[0]))
    step = MogiSource(jnp.asarray(0.25), StepHistory(jnp.asarray(1.5))).displacement(p, pts, t)
    assert bool(jnp.all(step[:2] == 0.0)) and bool(jnp.all(step[2:] == static[2:]))
    expo = MogiSource(jnp.asarray(0.25), ExponentialHistory(jnp.asarray(0.5), jnp.asarray(2.0))).displacement(p, pts, t)
    f = 1.0 - np.exp(-(np.asarray(t) - 0.5) / 2.0)
    assert float(expo[0, 0, 0]) == 0.0
    assert_array_roundoff(expo[1:], f[1:, None, None] * static[1:], n_ops=2, dtype="float64", label="mogi unit history")


def test_no_while_primitive_in_the_jaxpr():
    """Closed form: no ``while`` primitive (design section 0)."""
    m = MogiSource(jnp.asarray(0.25))
    pts = jnp.asarray([[10.0, 20.0, 0.0]])
    jaxpr = jax.make_jaxpr(lambda p: m.displacement(p, pts, _T))(jnp.asarray([0.0, 0.0, 100.0, 1.0e6]))
    assert primitive_counts(jaxpr).get("while", 0) == 0


def test_filter_jit_agrees_with_eager():
    """eqx.filter_jit and eager evaluation give the same field to round-off."""
    m = MogiSource(jnp.asarray(0.2))
    p = jnp.asarray([1.0, 2.0, 150.0, 5.0e5])
    pts = jnp.asarray([[10.0, 20.0, 0.0], [-300.0, 40.0, 0.0]])
    a = m.displacement(p, pts, _T)
    b = eqx.filter_jit(m.displacement)(p, pts, _T)
    assert_array_roundoff(a, b, n_ops=2, dtype="float64", label="mogi unit jit")


@given(params=mogi_params(), nu=_NU)
def test_declared_ad_modes_run_and_check_grads(params, nu):
    """jvp, vjp and hvp are declared and run; check_grads at the drawn parameters agrees with finite differences."""
    m = MogiSource(jnp.asarray(nu))
    pts = jnp.asarray([[params[0] + 0.5 * params[2], params[1] - params[2], 0.0], [params[0], params[1], 0.0]])
    w = jax.random.normal(jax.random.PRNGKey(0), (2, 2, 3))
    v = jnp.asarray([0.3, -0.2, 0.5, 0.1]) * jnp.asarray([params[2], params[2], params[2], params[3]])

    def fn(p):
        return _disp(m, jnp.asarray(p), pts, _T)  # check_grads passes NumPy arrays to its finite-difference calls

    for mode in ("jvp", "vjp", "hvp"):
        check_declared(m.metadata, mode)
    jv = differentiate(fn, m.metadata, "jvp")(params, v)
    jtw = differentiate(fn, m.metadata, "vjp")(params, w)
    hv = differentiate(fn, m.metadata, "hvp", weights=w)(params, v)
    assert bool(jnp.all(jnp.isfinite(jv))) and bool(jnp.all(jnp.isfinite(jtw))) and bool(jnp.all(jnp.isfinite(hv)))
    # adjoint (dot-product) identity <J v, w> = <v, J^T w> at round-off
    assert_roundoff(
        float(jnp.sum(jv * w) - jnp.sum(v * jtw)),
        scale=float(jnp.sum(jnp.abs(jv * w))),
        n_ops=64,
        dtype="float64",
        label="mogi unit dot-product",
    )
    check_grads(fn, (params,), order=1, modes=("fwd", "rev"), eps=FD_STEP[1])


def test_undeclared_mode_raises():
    """A mode outside ``ad_modes`` (here a bogus name) raises UndeclaredADModeError before tracing."""
    m = MogiSource(jnp.asarray(0.25))
    with pytest.raises(UndeclaredADModeError):
        differentiate(lambda p: m.displacement(p, jnp.zeros((1, 3)), _T), m.metadata, "hessian")


@given(st.data())
def test_fixture_strategies_stay_inside_validity(data):
    """The params strategy never leaves validity (d > 0) and stays beyond every declared non-smooth set."""
    p = data.draw(FIXTURE.params_strategy)
    pts = data.draw(FIXTURE.points_strategy)
    inputs = {"params": p, "points": pts}
    assert float(p[2]) > 0.0
    for name, pred in FIXTURE.non_smooth_predicates.items():
        assert not pred(inputs, FIXTURE.ad_margin(name, 2)), name


def test_fixture_predicates_detect_their_sets():
    """Predicates are True on hand-placed points of each set (d = 0 at r = 0; d < 0) and False well inside validity."""
    s_sing, s_above = MOGI_NON_SMOOTH
    on_singular = {"params": jnp.asarray([0.0, 0.0, 0.0, 1.0]), "points": jnp.asarray([[0.0, 0.0, 0.0]])}
    above = {"params": jnp.asarray([0.0, 0.0, -2.0, 1.0]), "points": jnp.asarray([[10.0, 0.0, 0.0]])}
    inside = {"params": jnp.asarray([0.0, 0.0, 100.0, 1.0]), "points": jnp.asarray([[0.0, 0.0, 0.0]])}
    pred = FIXTURE.non_smooth_predicates
    assert pred[s_sing](on_singular, 1.0e-3) and pred[s_above](above, 1.0e-3) and pred[s_above](on_singular, 1.0e-3)
    assert not pred[s_sing](inside, 1.0e-3) and not pred[s_above](inside, 1.0e-3)
    for k in (1, 2):
        assert FIXTURE.ad_margin(s_sing, k) == FIXTURE.ad_margin(s_above, k) > 0.0
    with pytest.raises(ValueError, match="unknown non-smooth set"):
        FIXTURE.ad_margin("not a declared set", 1)


@given(data=st.data())
def test_fixture_subject_and_invariant_checkers(data):
    """The drawn subject satisfies both claimed invariants; a wrong key and a broken model are rejected."""
    inst, inputs, ad = data.draw(FIXTURE.subject_builder(True))
    subj = Subject(FIXTURE.entry_factory(), inst, inputs, ad)
    out_s = FIXTURE.invariant_checks["forward_symmetry"](subj)
    out_l = FIXTURE.invariant_checks["forward_superposition"](subj)
    assert set(out_s) == {"rotation_defect", "ratio_defect"} and set(out_l) == {"superposition_defect"}


def test_invariant_checkers_fail_on_a_broken_subject():
    """A model with an anisotropic horizontal factor violates axisymmetry; the checker raises."""

    class Broken(MogiSource):
        def displacement(self, params, points, times):
            u = super().displacement(params, points, times)
            return u * jnp.asarray([1.0, 1.5, 1.0])

    inputs = {
        "params": jnp.asarray([0.0, 0.0, 100.0, 1.0e6]),
        "p2": jnp.asarray([0.0, 0.0, 100.0, 2.0e6]),
        "points": jnp.asarray([[300.0, 100.0, 0.0], [-50.0, 250.0, 0.0]]),
        "times": _T,
        "poisson": jnp.asarray(0.25),
        "a": 1.0,
        "b": 1.0,
        "beta": 0.7,
    }
    subj = Subject(FIXTURE.entry_factory(), Broken(jnp.asarray(0.25)), inputs, None)
    with pytest.raises(AssertionError):
        FIXTURE.invariant_checks["forward_symmetry"](subj)
    bad_key = Subject(FIXTURE.entry_factory(), MogiSource(jnp.asarray(0.25)), inputs, None)
    object.__setattr__(bad_key, "entry", type("E", (), {"metadata": type("M", (), {"key": "forward.okada"})()})())
    with pytest.raises(ValueError, match=r"forward\.okada"):
        FIXTURE.invariant_checks["forward_symmetry"](bad_key)


def test_scene_exact_los_matches_model_projection():
    """The scene's closed-form LOS equals sigma g . u of the model at round-off and is tagged SYNTHETIC."""
    from satobs.geometry.los import los_unit_vector

    pix = jnp.asarray([[100.0, 50.0], [-300.0, 20.0], [0.0, 0.0]])
    epochs = jnp.asarray([0.0, 1.0, 3.0])
    mask = jnp.asarray([[True, True, False], [True, True, True], [True, False, True]])
    theta, alpha = 0.6, 0.3
    sc = FIXTURE.scene_builder(
        pix,
        epochs,
        mask,
        source=(10.0, -20.0, 200.0),
        dv_rate=1.0e5,
        poisson=0.25,
        incidence=theta,
        heading=alpha,
        look_side="right",
        los_sign="toward_satellite",
    )
    assert sc.enu.provenance.source == "analytic:mogi_scene" and sc.enu.provenance.tags[0].name == "SYNTHETIC"
    m = MogiSource(jnp.asarray(0.25))
    pts = jnp.concatenate([pix, jnp.zeros((3, 1))], axis=1)
    g = los_unit_vector(jnp.asarray(theta), jnp.asarray(alpha), "right")
    for i, t in enumerate(np.asarray(epochs)):
        u = m.displacement(jnp.asarray([10.0, -20.0, 200.0, 1.0e5 * float(t)]), pts, jnp.asarray([0.0]))[0]
        want = jnp.where(mask[i], u @ g, 0.0)
        assert_array_roundoff(sc.los[i], want, n_ops=16, dtype="float64", label="mogi unit scene los")
