"""P03-C04 rigid-body part (design phase-03 section 7): exact field on the footprint and plane recovery.

Sibling module of ``test_structures.py`` (loaded by ``load_sibling``): no module-level ``pytestmark``, no fixtures;
every marker is a decorator. No registry reference is read here: the expected values are derived in SymPy
(``derivations/rigid.py``) and the plane is recovered by a 3-point solve independent of the model code path.
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
from hypothesis import given
from hypothesis import strategies as st
from sibling import load_sibling

from satobs.forward.footprint import Footprint
from satobs.forward.history import StepHistory
from satobs.forward.rigid_body import OM_MAX, RigidFootprint
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff

_DER = load_sibling("tests/verification/forward/derivations/rigid.py")
_DISP = eqx.filter_jit(lambda m, p, x, t: m.displacement(p, x, t))  # jit: eager dispatch is too slow
_F64 = "float64"
_N_OPS = 8
_VERTS = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 8.0], [5.0, 11.0], [0.0, 8.0]])  # convex pentagon, CCW
_CENTRE = np.array([4.0, 3.0, 2.0])
_FOOT = Footprint.from_polygon(jnp.asarray(_VERTS), 9)
# Grid offset (0.3, 0.1) keeps every pixel off the polygon vertices and edges: the boundary classification of a point
# on a slanted edge is decided by round-off (design 2.4) and differs between eager and jit.
_E, _N = np.meshgrid(np.linspace(-2.7, 13.3, 17), np.linspace(-2.9, 14.1, 18))
_EN = np.stack([_E.ravel(), _N.ravel()], axis=1)
_INSIDE = np.asarray(_FOOT.contains(jnp.asarray(_EN)))
_GRID = 1000  # grid-valued draws: no subnormals, where a relative round-off bound is void
_UNIT = st.integers(-_GRID, _GRID).map(lambda i: i / _GRID)
_PAR = st.tuples(
    st.lists(_UNIT, min_size=3, max_size=3), st.lists(_UNIT.map(lambda x: x * OM_MAX), min_size=3, max_size=3)
).map(lambda p: np.asarray(p[0] + p[1]))


def _points(height: float) -> np.ndarray:
    return np.concatenate([_EN, np.full((_EN.shape[0], 1), height)], axis=1)


def _three_point_plane(pts_en: np.ndarray, vals: np.ndarray) -> tuple[float, float, float]:
    """Solve ``v = a + b e + c n`` through three non-collinear points; return ``(a, b, c)``."""
    mat = np.column_stack([np.ones(3), pts_en[:, 0], pts_en[:, 1]])
    a, b, c = np.linalg.solve(mat, vals)
    return float(a), float(b), float(c)


@pytest.mark.verification
@given(_PAR, st.floats(-1.0, 3.0))
def test_rigid_exact_on_footprint(params, height):
    """Footprint pixels get ``t + om x r``; off-footprint 0; a 3-point plane recovers -t_u and the slopes."""
    model = RigidFootprint(centre=jnp.asarray(_CENTRE), footprint=_FOOT)
    pts = _points(height)
    out = np.asarray(_DISP(model, jnp.asarray(params), jnp.asarray(pts), jnp.zeros(1))[0])
    want = _DER.numeric_field()(params[:3], params[3:], _CENTRE, pts)
    assert_array_roundoff(out[_INSIDE], want[_INSIDE], n_ops=_N_OPS, dtype=_F64, label="rigid exact on footprint")
    assert np.array_equal(out[~_INSIDE], np.zeros((int((~_INSIDE).sum()), 3)))
    idx = np.flatnonzero(_INSIDE)[[0, len(np.flatnonzero(_INSIDE)) // 2, -1]]
    a, b, c = _three_point_plane(_EN[idx], out[idx, 2])
    scale = float(np.max(np.abs(out[_INSIDE, 2]))) + 1.0
    settlement = -(a + b * _CENTRE[0] + c * _CENTRE[1])
    assert_roundoff(settlement + params[2], scale=scale, n_ops=_N_OPS, dtype=jnp.float64, label="rigid settlement -t_u")
    assert_roundoff(b + params[4], scale=scale, n_ops=_N_OPS, dtype=jnp.float64, label="rigid tilt slope d/de = -om_n")
    assert_roundoff(c - params[3], scale=scale, n_ops=_N_OPS, dtype=jnp.float64, label="rigid tilt slope d/dn = om_e")


@pytest.mark.verification
def test_rigid_field_symbolic_derivation():
    """SymPy: cross-product form equals the printed components; plane, height independence, Hessian, covariance."""
    assert sp.simplify(_DER.rigid_field() - _DER.printed_components()) == sp.zeros(3, 1)
    at_centre, d_e, d_n = _DER.vertical_plane()
    assert at_centre == _DER.t_u and d_e == -_DER.om_n and d_n == _DER.om_e
    assert _DER.height_independence_of_vertical() == 0
    assert _DER.hessian_wrt_params() == sp.zeros(18, 6)
    assert _DER.rotation_covariance_residual() == sp.zeros(2, 1)


@pytest.mark.verification
@given(_PAR)
def test_rigid_history_gates_the_field(params):
    """A step history leaves the footprint field untouched before t0 (exactly 0) and equal to the static field after."""
    model = RigidFootprint(centre=jnp.asarray(_CENTRE), footprint=_FOOT, history=StepHistory(t0=jnp.asarray(1.0)))
    pts = jnp.asarray(_points(0.0))
    out = np.asarray(_DISP(model, jnp.asarray(params), pts, jnp.asarray([0.5, 1.0, 2.0])))
    want = _DER.numeric_field()(params[:3], params[3:], _CENTRE, np.asarray(pts))
    want = np.where(_INSIDE[:, None], want, 0.0)
    assert np.array_equal(out[0], np.zeros_like(out[0]))
    for k in (1, 2):
        assert_array_roundoff(out[k], want, n_ops=_N_OPS, dtype=_F64, label="rigid step history after onset")
