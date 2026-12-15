"""Unit tests for satobs.forward.okada (design phase-03 section 2.3; Okada 1985, no registry key except where read).

Laws checked: ``_fault_frame`` hand cases (rotation, handedness, A = R[:2, :2]); the Poisson identity
``mu/(lambda+mu) = 1 - 2 nu`` (SymPy); ``fault_top_centre`` round trip; the paper-equation gradient (31)-(41), (13)-(20)
against ``jax.jacfwd`` of the displacement away from singular points; finite values and gradients on every guarded set
(rules (i) to (iii) of p. 1148, the cos(dip) = 0 branch); the guarded-derivative regression (raw AD through the guard is
not the paper value); no ``while`` primitive; class construction positionally and by keyword; metadata strings.
"""

import math
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
from hypothesis import assume, given
from hypothesis import strategies as st

from satobs.forward import okada as ok
from satobs.forward.history import ConstantHistory
from satobs.testing.forward_fixtures.okada import FIXTURE
from satobs.testing.jaxprs import primitive_counts
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "harness"))
from sibling import load_sibling  # why: documented import route for derivation helpers

DER = load_sibling("tests/verification/forward/derivations/okada.py")
NU_SYM, _ = DER.poisson_from_lambda_mu()
NU = jnp.asarray(float(NU_SYM))
VTOL = FIXTURE.design["vertical_tol"]

pytestmark = pytest.mark.unit

_ANG = st.floats(-3.0, 3.0)


@jax.jit
def _grad_direct(params, pts):
    return ok.okada_displacement_gradient(params, pts, poisson=NU, vertical_tol=VTOL)[0]


@jax.jit
def _grad_auto(params, pts):
    """Return d u_paper / d (x, y) by jax.jacfwd of the displacement, rotated through the frame."""
    _, a = ok._fault_frame(params[3])

    def paper_u(en):
        return ok._okada_paper_displacement(params, en, poisson=NU, vertical_tol=VTOL)

    return jax.jacfwd(paper_u)(pts[0, :2]) @ a


@jax.jit
def _args(params, pts):
    return ok._chinnery_arguments(params, pts[0, :2], VTOL)


@jax.jit
def _point_direct(params, pts):
    return ok.okada_point_displacement_gradient(params, pts, poisson=NU, vertical_tol=VTOL)[0]


@jax.jit
def _point_auto(params, pts):
    rot, a = ok._fault_frame(params[3])

    def enu(en):
        return ok.okada_point_displacement(
            params, jnp.concatenate([en, jnp.zeros(1)])[None], poisson=NU, vertical_tol=VTOL
        )[0]

    return (rot.T @ jax.jacfwd(enu)(pts[0, :2])) @ a


_DISP = jax.jit(lambda m, params, pts, times: m.displacement(params, pts, times))
_POS = st.floats(1.0, 5.0)
_COORD = st.floats(-6.0, 6.0)


def test_fault_frame_hand_cases():
    """Frame (design 1): strike 0 maps paper (x, y, z) to (north, west, up); A = R[:2, :2]; R is a rotation."""
    rot, a = ok._fault_frame(jnp.asarray(0.0))
    assert np.array_equal(np.asarray(rot), np.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
    assert np.array_equal(np.asarray(a), np.asarray(rot)[:2, :2])
    rot2, _ = ok._fault_frame(jnp.asarray(math.pi / 2))  # strike east: x -> east, y -> north
    assert_array_roundoff(
        rot2 @ jnp.asarray([1.0, 0.0, 0.0]), jnp.asarray([1.0, 0.0, 0.0]), n_ops=4, dtype=jnp.float64, label="x to east"
    )
    assert_array_roundoff(
        rot2 @ jnp.asarray([0.0, 1.0, 0.0]),
        jnp.asarray([0.0, 1.0, 0.0]),
        n_ops=4,
        dtype=jnp.float64,
        label="y to north",
    )


@given(psi=_ANG)
def test_fault_frame_is_proper_rotation(psi):
    """R is orthogonal with determinant +1 (right-handed paper frame, x cross y = z)."""
    rot = np.asarray(_FRAME(psi)[0])
    assert_array_roundoff(rot @ rot.T, np.eye(3), n_ops=8, dtype=jnp.float64, label="R R^T = I")
    assert_roundoff(float(np.linalg.det(rot)) - 1.0, scale=1.0, n_ops=16, dtype=jnp.float64, label="det R = 1")


def test_poisson_derived_from_lambda_mu():
    """SymPy: nu = lambda / (2 (lambda + mu)) at lambda = mu is rational and mu/(lambda+mu) = 1 - 2 nu exactly."""
    nu, residual = DER.poisson_from_lambda_mu()
    assert isinstance(nu, sp.Rational)
    assert residual == 0
    assert float(ok._m_of(jnp.asarray(float(nu)))) == float(1 - 2 * nu)


_FTC = jax.jit(ok.fault_top_centre)
_FRAME = jax.jit(ok._fault_frame)


@given(psi=_ANG, e=_COORD, n=_COORD, d_top=_POS, dip=st.floats(0.3, 1.5), length=_POS, width=_POS)
def test_fault_top_centre_round_trip(psi, e, n, d_top, dip, length, width):
    """fault_top_centre then the top-edge midpoint in the paper frame returns the top centre and the top depth."""
    p = np.asarray(_FTC(e, n, d_top, psi, dip, length, width))
    assert p.shape == (7,)
    a = np.asarray(_FRAME(psi)[1])
    back = p[:2] + a @ np.asarray([length / 2.0, width * math.cos(dip)])
    scale = abs(e) + abs(n) + length + width  # sizes of the intermediate offsets, not only of the (possibly 0) result
    assert_roundoff(
        float(np.max(np.abs(back - np.asarray([e, n])))),
        scale=scale,
        n_ops=8,
        dtype=jnp.float64,
        label="top centre round trip",
    )
    assert_roundoff(
        float(p[2] - width * math.sin(dip)) - d_top, scale=abs(d_top) + width, n_ops=4, dtype=jnp.float64, label="d_top"
    )


def _params(dip, length=3.0, width=2.0, d=4.0, strike=0.3, u=(1.0, 0.7, -0.4)):
    return jnp.asarray([0.2, -0.1, d, strike, dip, length, width, *u])


@given(x=_COORD, y=_COORD, dip=st.floats(0.3, 1.45))
def test_gradient_equations_match_autodiff_finite(x, y, dip):
    """Paper strain/tilt (31)-(41) agree with jax.jacfwd of the displacement away from singular points."""
    params = _params(dip)
    pts = jnp.asarray([[x, y, 0.0]])
    xi, eta, q, r = _args(params, pts)
    assume(bool(jnp.all(jnp.abs(xi) > 0.05)) and bool(jnp.all(jnp.abs(q) > 0.05)))
    assume(bool(jnp.all(r + eta > 0.05)) and bool(jnp.all(r + xi > 0.05)))
    # n_ops: arithmetic primitives of the gradient jaxpr, a conservative Higham bound for the comparison
    n_ops = 4000
    assert_array_roundoff(
        _grad_auto(params, pts),
        _grad_direct(params, pts),
        n_ops=n_ops,
        dtype=jnp.float64,
        label="gradient equations vs jacfwd",
    )


@given(x=_COORD, y=_COORD, dip=st.floats(0.3, 1.45))
def test_point_gradient_equations_match_autodiff(x, y, dip):
    """Point-source strain/tilt (13)-(20) agree with jax.jacfwd of (8)-(12)."""
    params = jnp.asarray([0.2, -0.1, 4.0, 0.3, dip, 1.0, 0.7, -0.4])
    pts = jnp.asarray([[x, y, 0.0]])
    assert_array_roundoff(
        _point_auto(params, pts),
        _point_direct(params, pts),
        n_ops=400,
        dtype=jnp.float64,
        label="point gradient vs jacfwd",
    )


def _guard_points():
    """Points on each guarded set for the checklist-like fault (strike 0 at the origin): (params, (e, n))."""
    # case 3 and 4 geometry: q = 0, xi = 0, R+eta = 0
    out = [(_params(dip, strike=0.0).at[:2].set(0.0), (0.0, 0.0)) for dip in (math.pi / 2, -math.pi / 2)]
    out.append((_params(1.1, strike=0.0).at[:2].set(0.0), (0.0, 0.0)))  # xi = 0 corner on the x = 0 line
    return out


@pytest.mark.parametrize(("params", "en"), _guard_points())
def test_values_and_gradients_finite_on_guarded_points(params, en):
    """Both branches finite: displacement, its jacfwd and the paper gradient are finite on each guard set."""
    pt = jnp.asarray(en)
    val = ok._okada_paper_displacement(params, pt, poisson=NU, vertical_tol=VTOL)
    jac = jax.jacfwd(lambda p: ok._okada_paper_displacement(p, pt, poisson=NU, vertical_tol=VTOL))(params)
    g = ok.okada_displacement_gradient(params, jnp.asarray([[*en, 0.0]]), poisson=NU, vertical_tol=VTOL)
    assert bool(jnp.all(jnp.isfinite(val))) and bool(jnp.all(jnp.isfinite(jac))) and bool(jnp.all(jnp.isfinite(g)))


def test_guard_sets_of_cases_3_and_4():
    """Cases 3 and 4 corners (x = y = 0, |dip| = pi/2): the guard set derived by SymPy from the table parameters.

    Derived: q = y sin(dip) - d cos(dip) = 0 at all four corners, xi in {0, -L}, eta = p - {0, W} with
    p = d sin(dip). R + eta = 0 exactly at the two xi = 0 corners when sin(dip) < 0, and R + xi = 0 nowhere.
    """
    d, length, width = sp.Integer(4), sp.Integer(3), sp.Integer(2)
    for sgn, expect_reta in ((1, False), (-1, True)):
        dip = sgn * sp.pi / 2
        c, s = sp.cos(dip), sp.sin(dip)
        p = 0 * c + d * s
        q = 0 * s - d * c
        assert sp.simplify(q) == 0
        corners = [(0, p), (0, p - width), (-length, p), (-length, p - width)]
        flags_reta = [sp.simplify(sp.sqrt(xi**2 + eta**2 + q**2) + eta) == 0 for xi, eta in corners]
        flags_rxi = [sp.simplify(sp.sqrt(xi**2 + eta**2 + q**2) + xi) == 0 for xi, eta in corners]
        assert flags_reta == ([True, True, False, False] if expect_reta else [False] * 4)
        assert not any(flags_rxi)
        params = _params(float(dip), length=3.0, width=2.0, d=4.0, strike=0.0).at[:2].set(0.0)
        _, eta, qq, r = ok._chinnery_arguments(params, jnp.asarray([0.0, 0.0]), VTOL)
        assert [bool(v) for v in (r + eta == 0)] == flags_reta
        assert bool(jnp.all(qq == 0))


def test_guard_derivative_through_guard_is_not_the_paper_value():
    """test_okada_guard_derivative_not_zero: at the case-3 guard jax.jacfwd through the guard is not the paper gradient.

    The quantity differentiated is the paper-frame uy of a strike-slip rectangle (dip pi/2, x = y = 0) with respect to
    y; at q = 0 the arctangent guard returns the constant 0 so AD misses the q dependence of that term.
    """
    params = jnp.asarray([0.0, 0.0, 4.0, 0.0, math.pi / 2, 3.0, 2.0, 1.0, 0.0, 0.0])
    pt = jnp.asarray([0.0, 0.0])
    rot, a = ok._fault_frame(params[3])
    auto = (
        rot.T
        @ jax.jacfwd(
            lambda en: (
                ok.okada_paper_displacement(
                    params, jnp.concatenate([en, jnp.zeros(1)])[None], poisson=NU, vertical_tol=VTOL
                )[0]
                @ rot.T
            )
        )(pt)
    ) @ a
    paper = ok.okada_displacement_gradient(params, jnp.asarray([[0.0, 0.0, 0.0]]), poisson=NU, vertical_tol=VTOL)[0]
    assert bool(jnp.all(jnp.isfinite(auto)))
    assert float(jnp.max(jnp.abs(auto - paper))) > 1e-4, "raw AD through the guard coincides with the paper gradient"


def test_no_while_loop():
    """Closed form: no while primitive in the displacement, gradient or point jaxprs (design 0)."""
    params = _params(1.0)
    pts = jnp.asarray([[1.0, 2.0, 0.0]])
    for fn in (
        lambda p: ok.okada_paper_displacement(p, pts, poisson=NU, vertical_tol=VTOL),
        lambda p: ok.okada_displacement_gradient(p, pts, poisson=NU, vertical_tol=VTOL),
    ):
        assert primitive_counts(jax.make_jaxpr(fn)(params)).get("while", 0) == 0
    pp = jnp.asarray([0.0, 0.0, 4.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    f = lambda p: ok.okada_point_displacement(p, pts, poisson=NU, vertical_tol=VTOL)  # noqa: E731
    assert primitive_counts(jax.make_jaxpr(f)(pp)).get("while", 0) == 0


def test_construction_positional_and_keyword():
    """Field order (M2): required fields precede defaulted ones; both call styles build the same model."""
    a = ok.OkadaRectangle(NU, VTOL)
    b = ok.OkadaRectangle(poisson=NU, vertical_tol=VTOL, history=ConstantHistory())
    assert a.param_names == b.param_names == ("e_c", "n_c", "d", "strike", "dip", "L", "W", "U1", "U2", "U3")
    assert a.vertical_tol == VTOL


def test_metadata_strings_and_modes():
    """Declared AD modes, the five non-smooth strings of design 2.3 (exact) and the conventions keys."""
    m = ok.OkadaRectangle.metadata
    assert m.key == "forward.okada" and m.ad_modes == ("jvp", "vjp", "hvp")
    assert m.non_smooth == (
        "fault trace: top edge at the surface (d_top=0), displacement discontinuous across the trace",
        "edge-extension lines: xi=0, eta=0 or q=0 with R+xi=0 or R+eta=0 (logarithm and arctangent guards)",
        "dip within vertical_tol of +-pi/2: cos(dip)=0 branch switch",
        "d<=0, dip=0, |dip|>pi/2 or a rectangle edge at or above the free surface: outside the paper's domain",
        "corners of the surface projection: logarithmic singularity of tensile and dip-slip terms",
    )
    for key in ("param_order", "strength_params", "depth_sign", "error_terms", "frame"):
        assert key in m.conventions
    assert m.conventions["error_terms"].startswith("none: deterministic prediction")


@given(x=_COORD, y=_COORD, dip=st.floats(0.3, 1.45), psi=_ANG)
def test_displacement_shape_and_history(x, y, dip, psi):
    """Displacement returns (time, point, 3) and the history factor multiplies the static field."""
    model = ok.OkadaRectangle(NU, VTOL)
    params = _params(dip, strike=psi)
    pts = jnp.asarray([[x, y, 0.0], [y, x, 0.0]])
    out = _DISP(model, params, pts, jnp.asarray([0.0, 1.0]))
    assert out.shape == (2, 2, 3)
    assert bool(jnp.all(out[0] == out[1]))


# ---------------------------------------------------------------------------------------------- fixture module

_PRED = FIXTURE.non_smooth_predicates


def _inputs(params, points):
    return {"params": params, "points": points, "vertical_tol": VTOL}


def test_fixture_exports_and_entry():
    """FIXTURE carries the entry (kind forward_model), a predicate and a margin for each declared string."""
    entry = FIXTURE.entry_factory()
    assert entry.kind == "forward_model" and entry.target is ok.OkadaRectangle
    assert set(_PRED) == set(ok.OkadaRectangle.metadata.non_smooth)
    for name in ok.OkadaRectangle.metadata.non_smooth:
        for k in (1, 2):
            assert FIXTURE.ad_margin(name, k) > 0.0
    assert FIXTURE.design["vertical_tol"] == VTOL


def test_fixture_predicates_hand_placed():
    """Each predicate is True on a hand-placed point of its set and False far from every set."""
    far = _params(0.9, strike=0.0).at[:2].set(0.0)
    pts_far = jnp.asarray([[1.7, 2.1, 0.0]])
    inputs = _inputs(far, pts_far)
    assert not any(p(inputs, 1e-3) for p in _PRED.values())
    trace = far.at[2].set(1e-4)  # dip > 0: d_top = d - W sin(dip) < 1e-3 needs d near W sin(dip)
    trace = far.at[2].set(float(far[6]) * math.sin(0.9) + 1e-4)
    assert _PRED[ok.NON_SMOOTH_TRACE](_inputs(trace, pts_far), 1e-3)
    # xi = 0 line: the point above the reference corner column x = 0 (strike 0: (e, n) = (-y, x))
    assert _PRED[ok.NON_SMOOTH_EXTENSION](_inputs(far, jnp.asarray([[-2.0, 0.0, 0.0]])), 1e-3)
    assert _PRED[ok.NON_SMOOTH_VERTICAL](_inputs(far.at[4].set(math.pi / 2), pts_far), 1e-3)
    assert _PRED[ok.NON_SMOOTH_DOMAIN](_inputs(far.at[4].set(1e-4), pts_far), 1e-3)
    assert _PRED[ok.NON_SMOOTH_DOMAIN](_inputs(far.at[2].set(-1.0), pts_far), 1e-3)
    on_corner = trace.at[2].set(float(far[6]) * math.sin(0.9) + 1e-4)
    assert _PRED[ok.NON_SMOOTH_CORNERS](_inputs(on_corner, jnp.asarray([[0.0, 0.0, 0.0]])), 1e-3)


@given(data=st.data())
def test_fixture_checkers_hold_for_drawn_subjects(data):
    """check_forward_symmetry and check_forward_superposition hold for drawn subjects (design 5, derived tables)."""
    subj = data.draw(FIXTURE.subject_builder(FIXTURE.entry_factory(), ad=True))
    out_sym = FIXTURE.invariant_checks["forward_symmetry"](subj)
    out_sup = FIXTURE.invariant_checks["forward_superposition"](subj)
    assert all(math.isfinite(v) for v in (*out_sym.values(), *out_sup.values()))
    fn, args = subj.ad
    assert fn(*args).shape[1:] == (subj.inputs["points"].shape[0], 3)


class _Nonlinear(ok.OkadaRectangle):
    def displacement(self, params, points, times):
        return super().displacement(params.at[7].set(params[7] ** 2), points, times)


class _StrikeBlind(ok.OkadaRectangle):
    def displacement(self, params, points, times):
        return super().displacement(params.at[3].set(0.0), points, times)


def test_fixture_checkers_fail_on_broken_subject():
    """Planted faults: a U1-nonlinear model fails superposition, a strike-blind model fails rotation covariance."""
    from satobs.testing.strategies import Subject

    entry = FIXTURE.entry_factory()
    params = jnp.asarray([0.2, -0.1, 4.0, 0.3, 0.9, 3.0, 2.0, 1.0, 0.7, -0.4])
    pts = jnp.asarray([[1.7, 2.1, 0.0]])
    sup, sym = FIXTURE.invariant_checks["forward_superposition"], FIXTURE.invariant_checks["forward_symmetry"]
    good = Subject(entry, ok.OkadaRectangle(NU, VTOL), {"params": params, "points": pts})
    sup(good)
    sym(good)
    with pytest.raises(AssertionError):
        sup(Subject(entry, _Nonlinear(NU, VTOL), {"params": params, "points": pts}))
    with pytest.raises(AssertionError):
        sym(Subject(entry, _StrikeBlind(NU, VTOL), {"params": params, "points": pts}))


def test_fixture_scene_is_composition_of_model_field():
    """okada_scene LOS equals sigma g . u of the model field exactly (exact_by composition, SYNTHETIC provenance)."""
    from satobs.core.interfaces import ProvenanceTag
    from satobs.geometry.los import los_unit_vector

    pixels = jnp.asarray([[1.0, 2.0], [-3.0, 0.5]])
    epochs = jnp.zeros(1)
    mask = jnp.ones((1, 2), dtype=bool)
    params = jnp.asarray([0.2, -0.1, 4.0, 0.3, 0.9, 3.0, 2.0, 1.0, 0.7, -0.4])
    sc = FIXTURE.scene_builder(
        pixels,
        epochs,
        mask,
        params,
        poisson=NU,
        incidence=0.6,
        heading=-0.2,
        look_side="right",
        los_sign="toward_satellite",
    )
    g = los_unit_vector(jnp.asarray(0.6), jnp.asarray(-0.2), "right")
    pts = jnp.concatenate([pixels, jnp.zeros((2, 1))], axis=1)
    want = jnp.einsum("pc,c->p", ok.OkadaRectangle(NU, VTOL).displacement(params, pts, epochs)[0], g)
    assert_array_roundoff(sc.los[0], want, n_ops=8, dtype=jnp.float64, label="scene LOS composition")
    assert sc.enu.provenance.tags == (ProvenanceTag.SYNTHETIC,)
