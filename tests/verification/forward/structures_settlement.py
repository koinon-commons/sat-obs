"""Settlement part of P03-C04 (design phase-03 sections 2.4 and 7), loaded by test_structures.py via load_sibling.

No module-level ``pytestmark`` and no fixtures: the marker is on each function. The test derives every value itself
(SymPy and 50-digit mpmath, ``derivations/settlement.py``) and reads the registry only to cross-check the stored
half-consolidation time factor. Expected values are never read from the model.
"""

import math

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from jax.test_util import check_grads
from sibling import load_sibling

from satobs.forward.footprint import Footprint
from satobs.forward.settlement import (
    EPS_TRUNC,
    N_TERMS,
    T_V_AD,
    T_V_MIN,
    ConsolidatingFootprint,
    degree_of_consolidation,
    tail_bound,
)
from satobs.testing.provenance import reference
from satobs.testing.strategies import FD_STEP
from satobs.testing.tolerances import (
    assert_array_roundoff,
    assert_exponential_convergence,
    assert_roundoff,
    assert_within_band,
    roundoff_atol,
)

_D = load_sibling("tests/verification/forward/derivations/settlement.py")
_SQUARE = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 8.0], [0.0, 8.0]])
_T0 = 50.0
_N_OPS = 4 * N_TERMS + 8
_MP_BAND = mp.mpf(10) ** (-(_D.DPS - 10))  # numerical-summation accuracy of 50-digit mpmath sums (declared)


def _model() -> ConsolidatingFootprint:
    fp = Footprint.from_polygon(jnp.asarray(_SQUARE), 6)
    return ConsolidatingFootprint(footprint=fp, n_terms=N_TERMS, t0=jnp.asarray(_T0))


@pytest.mark.verification
def test_terzaghi_pde_bcs_ic():
    """SymPy: each mode solves the PDE and both boundary conditions; coefficients give the IC; Parseval."""
    s = _D.sympy_symbols()
    assert _D.sympy_pde_residual(s) == 0
    drained, impermeable = _D.sympy_bc_residuals(s)
    assert drained == 0 and impermeable == 0
    assert _D.sympy_cos_eigen_condition(s) == 0
    m, p0 = s["m"], s["p0"]
    coeff = _D.sympy_fourier_coefficient(s)
    assert sp.simplify(coeff - 2 * p0 / _D.sympy_eigenvalue(m)) == 0
    for j, k in ((0, 1), (1, 3), (2, 5)):
        assert _D.sympy_orthogonality(j, k) == 0
    for j in (0, 1, 4):
        assert _D.sympy_orthogonality(j, j) == sp.Rational(1, 2)
    # Completeness of the initial condition (Parseval): sum_m 2 / M_m^2 = 1, so U(0) = 0 exactly. Closed form:
    # sum_{m>=0} 1/(2m+1)^2 = zeta(2) - zeta(2)/4 = pi^2/8 (even terms are zeta(2)/4), hence 8/pi^2 * pi^2/8 = 1.
    total = 8 / sp.pi**2 * (sp.zeta(2) - sp.zeta(2) / 4)
    assert sp.simplify(total) == 1
    assert_within_band(
        float(_D.mp_tail(0, 0)) - 1.0,
        ref=0.0,
        band=float(_MP_BAND),
        label="settlement_parseval_mp",
        band_kind="derived",
    )


@pytest.mark.verification
def test_terzaghi_series_equals_derivation():
    """Model equals the 50-digit infinite series within the stated truncation bound; error decays with n_terms."""
    for t_v in (T_V_MIN, 0.05, 0.1, 0.3, 1.0, 3.0):
        exact = float(_D.mp_u(t_v))
        model = float(degree_of_consolidation(jnp.asarray(t_v), N_TERMS))
        band = tail_bound(N_TERMS, t_v) + roundoff_atol(_N_OPS, 1.0, "float64")
        assert_within_band(model, ref=exact, band=band, label=f"settlement_series_T{t_v:.3g}", band_kind="derived")
    # exponential (Gaussian in N) convergence of the model's error with the term count at a fixed time factor
    t_conv = 0.02
    ns = list(range(1, 14))
    exact = float(_D.mp_u(t_conv))
    errs = [abs(float(degree_of_consolidation(jnp.asarray(t_conv), n)) - exact) for n in ns]
    assert_exponential_convergence(ns, errs, reference_abs=1.0, label="settlement_series_n_terms")
    # the displacement path: u_u = -s_inf U on the footprint equals the 50-digit series times s_inf
    params = jnp.asarray([0.37, 2.1, 4.3])
    tau = 300.0
    t_v = float(params[1]) * tau / float(params[2]) ** 2
    out = _model().displacement(params, jnp.asarray([[5.0, 4.0, 0.0]]), jnp.asarray([_T0 + tau]))
    expected = -float(params[0]) * float(_D.mp_u(t_v))
    band = float(params[0]) * (tail_bound(N_TERMS, t_v) + roundoff_atol(_N_OPS, 1.0, "float64"))
    assert_within_band(
        float(out[0, 0, 2]), ref=expected, band=band, label="settlement_displacement", band_kind="derived"
    )


@pytest.mark.verification
def test_terzaghi_limits():
    """U(0)=0 and U(inf)=1 (series), monotone, linear in s_inf, zero outside the footprint and before t0."""
    assert_within_band(float(_D.mp_u(0)), ref=0.0, band=float(_MP_BAND), label="settlement_U_zero", band_kind="derived")
    assert_within_band(
        float(_D.mp_u(40)) - 1.0, ref=0.0, band=float(_MP_BAND), label="settlement_U_inf", band_kind="derived"
    )
    grid = jnp.asarray([T_V_MIN * 1.0, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0])
    assert bool(jnp.all(jnp.diff(degree_of_consolidation(grid, N_TERMS)) > 0.0))
    pts = jnp.asarray([[5.0, 4.0, 0.0], [-2.0, 4.0, 0.0], [5.0, 30.0, 0.0]])
    times = jnp.asarray([_T0 - 10.0, _T0, _T0 + 100.0, _T0 + 5000.0])
    a = _model().displacement(jnp.asarray([0.3, 2.0, 5.0]), pts, times)
    b = _model().displacement(jnp.asarray([0.9, 2.0, 5.0]), pts, times)
    assert_array_roundoff(b, 3.0 * a, n_ops=2, dtype="float64", label="settlement_linear_s_inf")
    assert bool(jnp.all(a[:2] == 0.0)) and bool(jnp.all(a[:, 1:] == 0.0)) and bool(jnp.all(a[..., :2] == 0.0))
    assert float(a[3, 0, 2]) < float(a[2, 0, 2]) < 0.0


@pytest.mark.verification
def test_terzaghi_time_factor_half_consolidation():
    """The model gives U = 1/2 at the registry time factor; the test also re-derives that factor from the series."""
    ref = reference("terzaghi_consolidation")
    derived = float(_D.mp_half_time_factor())
    assert_within_band(
        float(ref.value), ref=derived, band=float(_MP_BAND), label="settlement_half_registry", band_kind="derived"
    )
    assert float(ref.value) > T_V_MIN and float(ref.value) > T_V_AD
    band = tail_bound(N_TERMS, float(ref.value)) + roundoff_atol(_N_OPS, 1.0, "float64")
    u_half = float(degree_of_consolidation(jnp.asarray(float(ref.value)), N_TERMS))
    assert_within_band(u_half, ref=0.5, band=band, label="settlement_U_at_registry_half", band_kind="derived")
    # end to end through displacement: tau = T_v H^2 / c_v gives half of s_inf
    c_v, h_dr, s_inf = 1.7, 3.1, 0.8
    tau = float(ref.value) * h_dr**2 / c_v
    out = _model().displacement(
        jnp.asarray([s_inf, c_v, h_dr]), jnp.asarray([[5.0, 4.0, 0.0]]), jnp.asarray([_T0 + tau])
    )
    assert_within_band(
        -float(out[0, 0, 2]),
        ref=0.5 * s_inf,
        band=s_inf * band,
        label="settlement_half_displacement",
        band_kind="derived",
    )


@pytest.mark.verification
def test_terzaghi_validity_bound_logged():
    """T_v_min derived from n_terms and eps_trunc at 50 digits; realised error at T_v_min below the bound; logged."""
    root = _D.mp_t_v_min(N_TERMS, EPS_TRUNC)
    assert_roundoff(T_V_MIN - float(root), scale=float(root), n_ops=400, dtype="float64", label="settlement_T_v_min")
    realised = _D.mp_u_partial(root, N_TERMS) - _D.mp_u(root)  # exact arithmetic of the model's formula (= tail)
    assert_within_band(
        float(realised),
        ref=0.0,
        band=EPS_TRUNC,
        label="settlement_realised_truncation_at_T_v_min",
        band_kind="derived",
    )
    assert 0.0 < float(realised) <= float(_D.mp_tail_bound(N_TERMS, root))
    model = float(degree_of_consolidation(jnp.asarray(T_V_MIN), N_TERMS))
    assert_within_band(
        model,
        ref=float(_D.mp_u(root)),
        band=EPS_TRUNC + roundoff_atol(_N_OPS, 1.0, "float64"),
        label="settlement_model_error_at_T_v_min",
        band_kind="derived",
    )


def _f_params(t_v: float):
    """Return ``f(params) -> displacement`` at one inside point and one time with ``T_v = t_v`` at the base point."""
    c0, h0 = 2.0, 5.0
    tau = t_v * h0**2 / c0
    model = _model()
    pts = jnp.asarray([[5.0, 4.0, 0.0]])
    times = jnp.asarray([_T0 + tau])
    return (lambda p: model.displacement(jnp.asarray(p), pts, times)), jnp.asarray([0.4, c0, h0]), tau


@pytest.mark.verification
def test_terzaghi_ad_margin_measured():
    """T_V_AD equals the order 0, 1, 2 derivative-tail root (rounded up, 6 decimals); AD agrees with mpmath there."""
    tails = [float(_D.mp_t_v_tail(N_TERMS, EPS_TRUNC, k)) for k in (0, 1, 2)]
    assert math.ceil(max(tails) * 1e6) / 1e6 == T_V_AD, "T_V_AD is the largest tail root rounded up to 6 decimals"
    assert float(reference("terzaghi_consolidation").value) > T_V_AD
    for t_v in (T_V_AD, 1.25 * T_V_AD, 0.1, 0.3, 1.0):
        f, p, tau = _f_params(t_v)
        for order in (1, 2):  # check_grads at FD_STEP[k] with JAX default tolerances, modes jvp (fwd) and vjp (rev)
            check_grads(f, (p,), order=order, modes=("fwd", "rev"), eps=FD_STEP[order])
        s_inf, c_v, h_dr = (float(x) for x in p)
        big_t = mp.mpf(c_v) * mp.mpf(tau) / mp.mpf(h_dr) ** 2
        d = _D.mp_u_derivatives(c_v, h_dr, tau)
        chain = max(1.0, tau / h_dr**2, 2.0 * c_v * tau / h_dr**3)
        tail1 = float(_D.mp_tail_derivative(N_TERMS, big_t, 1))
        floor = roundoff_atol(_N_OPS * 8, 1.0, "float64")
        jac = np.asarray(jax.jacfwd(f)(p))[0, 0, 2]
        want = (-float(_D.mp_u(big_t)), -s_inf * float(d["dU_dc"]), -s_inf * float(d["dU_dH"]))
        for got, ref_value, name in zip(jac, want, ("s_inf", "c_v", "H_dr"), strict=True):
            band = s_inf * chain * (tail1 + floor) + floor * abs(ref_value)
            assert_within_band(
                float(got), ref=ref_value, band=band, label=f"settlement_jac_{name}_T{t_v:.3g}", band_kind="derived"
            )
        # Hessian entry d2/dc2 of -s_inf U(c tau / H^2) = -s_inf U''(T) (tau/H^2)^2 against 50 digits
        hess = np.asarray(jax.hessian(lambda q, f=f: f(q)[0, 0, 2])(p))
        want_cc = -s_inf * float(_D.mp_u_second_derivative_t(big_t)) * (tau / h_dr**2) ** 2
        tail2 = float(_D.mp_tail_derivative(N_TERMS, big_t, 2))
        band = s_inf * chain**2 * (tail2 + floor) + floor * abs(want_cc)
        assert_within_band(
            float(hess[1, 1]), ref=want_cc, band=band, label=f"settlement_hess_cc_T{t_v:.3g}", band_kind="derived"
        )
