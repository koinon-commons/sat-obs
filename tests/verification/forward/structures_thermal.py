"""Thermal part of P03-C04 (design phase-03 sections 2.5 and 7), loaded by test_structures.py via load_sibling.

No module-level ``pytestmark`` and no fixtures: the marker is on each function. The closed form is derived in SymPy
(``derivations/thermal.py``: the strain law integrated from the fixed bearing) and evaluated by a lambdified
expression, never read from the model. The registry is read only by ``test_thermal_expansion_realistic_alpha``, which
checks units and wiring and is circular by design: it validates neither the thermal physics nor the registry numbers
(the auditor verified those); every other test draws alpha.
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
from hypothesis import given
from hypothesis import strategies as st
from sibling import load_sibling

from satobs.forward.thermal import ThermalDeck
from satobs.testing.provenance import reference
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff

_DER = load_sibling("tests/verification/forward/derivations/thermal.py")
_DISP = eqx.filter_jit(lambda m, p, x, t: m.displacement(p, x, t))  # jit: eager dispatch is too slow
_F64 = "float64"
_N_OPS = 8
_Q = 2.0**-4
# Grid-valued draws: knot spacing is a whole number of days and times are quarter-day offsets, so the segment fraction
# is exact and numpy and JAX interpolation agree bit for bit; the expected value then differs only by arithmetic.
_GRID = st.integers(-1600, 1600).map(lambda i: i * _Q)
_ALPHA = st.integers(1, 3000).map(lambda i: i * 1e-8)
_TEMP = st.integers(-640, 640).map(lambda i: i * _Q)
_TABLE = st.tuples(
    st.lists(st.integers(1, 30), min_size=1, max_size=5),
    st.lists(_TEMP, min_size=2, max_size=6),
).filter(lambda t: len(t[1]) == len(t[0]) + 1)
_AZIMUTH = st.integers(0, 628).map(lambda i: i / 100.0)
_POINTS = st.lists(st.tuples(_GRID, _GRID, st.integers(0, 64).map(lambda i: i * _Q)), min_size=1, max_size=6)


def _deck(table, t_ref: float, azimuth: float) -> tuple[ThermalDeck, np.ndarray, np.ndarray]:
    gaps, values = table
    knots = np.concatenate([[0.0], np.cumsum(np.asarray(gaps, dtype=float))])
    vals = np.asarray(values, dtype=float)
    deck = ThermalDeck(jnp.asarray(knots), jnp.asarray(vals), jnp.asarray(t_ref), jnp.asarray(azimuth))
    return deck, knots, vals


@pytest.mark.verification
@given(_ALPHA, _GRID, _GRID, _TABLE, _TEMP, _AZIMUTH, _POINTS, st.lists(st.integers(-8, 160), min_size=1, max_size=5))
def test_thermal_equals_closed_form(alpha, e_fix, n_fix, table, t_ref, azimuth, points, quarter_days):
    """Field equals the SymPy-derived ``alpha (T - T_ref) ell`` along the axis; zero at the bearing; u_u exactly 0."""
    deck, knots, vals = _deck(table, t_ref, azimuth)
    pts = np.asarray(points, dtype=float)
    times = 0.25 * np.asarray(quarter_days, dtype=float)
    params = jnp.asarray([alpha, e_fix, n_fix])
    out = np.asarray(_DISP(deck, params, jnp.asarray(pts), jnp.asarray(times)))
    temp = np.interp(times, knots, vals)  # clamped piecewise-linear, exact on the dyadic grid
    field = _DER.numeric_field()
    want = np.stack([field(alpha, e_fix, n_fix, tk, t_ref, azimuth, pts) for tk in temp])
    assert_array_roundoff(out, want, n_ops=_N_OPS, dtype=_F64, label="thermal closed form")
    assert np.array_equal(out[..., 2], np.zeros(out.shape[:2]))
    at_bearing = np.asarray([[e_fix, n_fix, 0.0]])
    zero = np.asarray(_DISP(deck, params, jnp.asarray(at_bearing), jnp.asarray(times)))
    assert np.array_equal(zero, np.zeros_like(zero))


@pytest.mark.verification
def test_thermal_law_symbolic_derivation():
    """SymPy: strain law integrates to alpha dT L; field equals the printed form; odd; Hessian bilinear; covariant."""
    assert sp.simplify(_DER.length_change() - _DER.alpha * (_DER.temp - _DER.t_ref) * _DER.length) == 0
    assert sp.simplify(_DER.deck_field() - _DER.printed_components()) == sp.zeros(3, 1)
    assert _DER.oddness_residual() == sp.zeros(3, 1)
    hess = _DER.hessian_wrt_params()
    assert hess != sp.zeros(9, 3), "bilinear in (alpha, e_fix, n_fix): the Hessian is nonzero"
    d_temp = _DER.temp - _DER.t_ref
    assert sp.simplify(hess[0, 1] + d_temp * sp.sin(_DER.psi) ** 2) == 0  # d2 u_e / (d alpha d e_fix)
    assert sp.simplify(hess[3, 2] + d_temp * sp.cos(_DER.psi) ** 2) == 0  # d2 u_n / (d alpha d n_fix)
    assert hess[0, 0] == 0 and hess[1, 1] == 0 and hess[2, 2] == 0, "no pure second derivatives"
    assert _DER.rotation_covariance_residual() == sp.zeros(2, 1)


@pytest.mark.verification
@pytest.mark.parametrize(
    "key",
    [
        "thermal_expansion_steel_concrete.steel_per_k",
        "thermal_expansion_steel_concrete.steel_in_composite_per_k",
        "thermal_expansion_steel_concrete.concrete_per_k",
    ],
    ids=["steel", "steel_in_composite", "concrete"],
)
def test_thermal_expansion_realistic_alpha(key):
    """A 100 m deck over a stated 40 K swing lengthens by ``alpha dT L`` metres (units and wiring only).

    Leaf choice: ``steel_per_k`` (EN 1993-1-1 3.2.6) for a steel-only deck, ``steel_in_composite_per_k`` (EN 1991-1-5
    Table C.1 Note 6) for a composite concrete-steel deck, ``concrete_per_k`` (EN 1992-1-1 3.1.3(5)) for a concrete
    deck; the standard states a different value in a different context, not a conflict. Circular by design: the
    registered 1/K value is multiplied through the model, nothing more.
    """
    ref = reference(key)
    assert ref.units == "1/K"
    deck_length, swing, azimuth = 100.0, 40.0, 0.7  # test inputs: metres, kelvin, radians
    deck = ThermalDeck(jnp.asarray([0.0, 1.0]), jnp.asarray([0.0, swing]), jnp.asarray(0.0), jnp.asarray(azimuth))
    end = jnp.asarray([[deck_length * np.sin(azimuth), deck_length * np.cos(azimuth), 0.0]])
    out = np.asarray(_DISP(deck, jnp.asarray([ref.value, 0.0, 0.0]), end, jnp.asarray([1.0])))[0, 0]
    along = out[0] * np.sin(azimuth) + out[1] * np.cos(azimuth)  # displacement component along the deck axis, metres
    want = ref.value * swing * deck_length
    assert_roundoff(along - want, scale=want, n_ops=_N_OPS, dtype=_F64, label=f"thermal realistic alpha {key}")
    assert 0.0 < along < deck_length, "an expansion of a few centimetres, in metres"
    across = -out[0] * np.cos(azimuth) + out[1] * np.sin(azimuth)
    assert_roundoff(across, scale=want, n_ops=_N_OPS, dtype=_F64, label=f"thermal realistic alpha across {key}")
    length_symbolic = float(
        _DER.length_change().subs({_DER.alpha: ref.value, _DER.temp: swing, _DER.t_ref: 0.0, _DER.length: deck_length})
    )
    assert_roundoff(along - length_symbolic, scale=want, n_ops=_N_OPS, dtype=_F64, label=f"thermal sympy length {key}")
