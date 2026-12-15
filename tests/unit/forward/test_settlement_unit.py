"""Unit tests for satobs.forward.settlement (design phase-03 section 2.4, key forward.settlement).

Laws checked: u_u = -s_inf U(T_v) on the footprint and 0 elsewhere with U the Terzaghi average degree of
consolidation, zero horizontal displacement, exact zero at and before the load day, finite gradients with respect to
every parameter at and before t0 (double-where), the derived validity bound T_v_min against a 50-digit root, the
declared AD modes through satobs.forward.ad, no while primitive, metadata, provenance and the n_terms contract.
"""

import functools
import importlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from sibling import load_sibling

from satobs.core.interfaces import AbstractForwardModel, ProvenanceTag
from satobs.forward.ad import UndeclaredADModeError, check_declared, differentiate
from satobs.forward.footprint import Footprint
from satobs.forward.settlement import (
    EPS_TRUNC,
    N_TERMS,
    T_V_MIN,
    ConsolidatingFootprint,
    degree_of_consolidation,
    t_v_min,
    tail_bound,
)
from satobs.testing.jaxprs import primitive_counts
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

_SQUARE = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 8.0], [0.0, 8.0]])
_T0 = 100.0
_INSIDE = jnp.asarray([[1.0, 1.0, 0.0], [5.0, 4.0, 0.5], [9.0, 7.0, 3.0]])
_OUTSIDE = jnp.asarray([[-3.0, 2.0, 0.0], [12.0, 4.0, 1.0], [5.0, 20.0, 0.0]])
_POINTS = jnp.concatenate([_INSIDE, _OUTSIDE])
_TIMES = jnp.asarray([_T0 - 5.0, _T0, _T0 + 50.0, _T0 + 400.0, _T0 + 4000.0])
_N_OPS = 4 * N_TERMS + 8

_POS = st.floats(0.5, 20.0)
_PARAMS = st.tuples(_POS, _POS, _POS).map(jnp.asarray)  # (s_inf, c_v, H_dr), strictly positive draws


@functools.cache
def _mp():
    """Load the derivations sibling (mpmath reference) by path."""
    return load_sibling("tests/verification/forward/derivations/settlement.py")


def _model(capacity: int = 6, n_terms: int = N_TERMS) -> ConsolidatingFootprint:
    fp = Footprint.from_polygon(jnp.asarray(_SQUARE), capacity)
    return ConsolidatingFootprint(footprint=fp, n_terms=n_terms, t0=jnp.asarray(_T0))


def test_is_a_final_forward_model_with_named_params():
    """The class implements AbstractForwardModel and names its parameters in the contract order."""
    model = _model()
    assert isinstance(model, AbstractForwardModel)
    assert model.param_names == ("s_inf", "c_v", "H_dr")
    assert model.metadata.key == "forward.settlement"
    assert model.metadata.conventions["param_order"] == "s_inf,c_v,H_dr"


def test_metadata_declares_modes_non_smooth_invariants_and_validity():
    """Metadata carries the declared modes, both non-smooth strings, both invariants and the derived T_v validity."""
    md = _model().metadata
    assert md.ad_modes == ("jvp", "vjp", "hvp")
    assert md.non_smooth == (
        "t=t0: load onset, one-sided derivative in time",
        "footprint boundary: indicator, not differentiable with respect to vertices",
    )
    assert set(md.invariants) == {"forward_superposition", "forward_symmetry"}
    assert md.references == ("terzaghi_consolidation",)
    assert md.validity["T_v"] == (T_V_MIN, float("inf"))
    assert md.conventions["strength_params"] == "s_inf"
    assert md.conventions["depth_sign"] == "positive down"
    assert md.conventions["error_terms"] == "none: deterministic prediction"
    assert md.conventions["trunc_bound"] == f"{EPS_TRUNC!r}"
    assert md.conventions["frame"]
    assert md.conventions["los_vector"].startswith("n/a")


def test_provenance_is_synthetic_forward_source():
    """The provenance of a settlement prediction is SYNTHETIC with source forward:<key>."""
    prov = _model().provenance()
    assert prov.tags == (ProvenanceTag.SYNTHETIC,)
    assert prov.source == "forward:forward.settlement"
    assert prov.products == () and prov.versions == () and prov.dates == ()


def test_n_terms_below_design_value_is_rejected():
    """A smaller n_terms than the declared design value would void the validity bound and raises."""
    with pytest.raises(ValueError, match="n_terms"):
        _model(n_terms=N_TERMS - 1)
    assert _model(n_terms=N_TERMS + 5).n_terms == N_TERMS + 5


def test_displacement_shape_horizontal_zero_and_footprint_support():
    """Output is (time, point, 3); e and n are exactly 0; u is nonzero inside and exactly 0 outside the footprint."""
    out = _model().displacement(jnp.asarray([0.3, 2.0, 5.0]), _POINTS, _TIMES)
    assert out.shape == (_TIMES.shape[0], _POINTS.shape[0], 3)
    assert bool(jnp.all(out[..., :2] == 0.0))
    assert bool(jnp.all(out[:, 3:, 2] == 0.0))
    assert bool(jnp.all(out[2:, :3, 2] < 0.0))  # settlement is downward, negative up


def test_exactly_zero_at_and_before_load_day():
    """At t = t0 and before it the displacement is exactly 0 (no truncation residue of the finite series)."""
    out = _model().displacement(jnp.asarray([0.3, 2.0, 5.0]), _POINTS, _TIMES)
    assert bool(jnp.all(out[:2] == 0.0))


@given(params=_PARAMS, tau=st.floats(0.1, 1.0e4))
def test_matches_series_formula_written_independently(params, tau):
    """u_u equals -s_inf (1 - sum 2/M^2 exp(-M^2 T)) with M = pi (2m+1)/2, evaluated here in float64 term by term."""
    s_inf, c_v, h_dr = (float(x) for x in params)
    t_v = c_v * tau / h_dr**2
    ms = np.pi * (2.0 * np.arange(N_TERMS) + 1.0) / 2.0
    expected = -s_inf * (1.0 - np.sum(2.0 / ms**2 * np.exp(-(ms**2) * t_v)))
    out = _model().displacement(params, _INSIDE[:1], jnp.asarray([_T0 + tau]))
    assert_roundoff(
        float(out[0, 0, 2]) - expected,
        scale=max(abs(expected), s_inf),
        n_ops=_N_OPS,
        dtype="float64",
        label="settlement_series",
    )


def test_degree_of_consolidation_limits_and_monotone():
    """U is 1 - sum_m 2/M^2 exp(-M^2 T): near 0 at tiny T for large N, 1 for large T, nondecreasing in T."""
    t = jnp.asarray([T_V_MIN, 0.2, 0.5, 1.0, 2.0, 5.0])
    u = degree_of_consolidation(t, N_TERMS)
    assert bool(jnp.all(jnp.diff(u) > 0.0))
    assert_roundoff(
        float(degree_of_consolidation(jnp.asarray(50.0), N_TERMS)) - 1.0,
        scale=1.0,
        n_ops=_N_OPS,
        dtype="float64",
        label="U_inf",
    )
    assert float(u[0]) > 0.0


def test_half_consolidation_value_from_the_series_root():
    """Solving U(T) = 1/2 by bisection on the model's U reproduces the 50-digit root to round-off."""
    lo, hi = 0.05, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(degree_of_consolidation(jnp.asarray(mid), N_TERMS)) < 0.5:
            lo = mid
        else:
            hi = mid
    root = float(_mp().mp_half_time_factor())
    assert_roundoff(
        0.5 * (lo + hi) - root, scale=root, n_ops=_N_OPS * 10, dtype="float64", label="half_consolidation_root"
    )


def test_t_v_min_is_the_root_of_the_tail_bound():
    """t_v_min(N, eps) is the T_v where the closed tail bound equals eps (50-digit root); T_V_MIN is that value."""
    mp = _mp()
    root = float(mp.mp_t_v_min(N_TERMS, EPS_TRUNC))
    assert_roundoff(t_v_min(N_TERMS, EPS_TRUNC) - root, scale=root, n_ops=400, dtype="float64", label="T_v_min_root")
    assert t_v_min(N_TERMS, EPS_TRUNC) == T_V_MIN
    assert_roundoff(
        tail_bound(N_TERMS, T_V_MIN) - EPS_TRUNC, scale=EPS_TRUNC, n_ops=400, dtype="float64", label="bound_at_T_v_min"
    )


def test_t_v_min_decreases_with_more_terms():
    """More terms push the validity bound to smaller time factors."""
    values = [t_v_min(n, EPS_TRUNC) for n in (N_TERMS, N_TERMS + 4, N_TERMS + 8)]
    assert values[0] > values[1] > values[2] > 0.0


def test_capacity_and_padding_do_not_change_the_field():
    """The footprint capacity (padding vertices) does not change the displacement."""
    p = jnp.asarray([0.3, 2.0, 5.0])
    a = _model(capacity=4).displacement(p, _POINTS, _TIMES)
    b = _model(capacity=9).displacement(p, _POINTS, _TIMES)
    assert bool(jnp.all(a == b))


def test_linear_in_s_inf_exactly():
    """Doubling s_inf doubles the field (the strength parameter is multiplicative)."""
    m = _model()
    a = m.displacement(jnp.asarray([0.3, 2.0, 5.0]), _POINTS, _TIMES)
    b = m.displacement(jnp.asarray([0.6, 2.0, 5.0]), _POINTS, _TIMES)
    assert_array_roundoff(b, 2.0 * a, n_ops=2, dtype="float64", label="s_inf_scaling")


def test_no_while_primitive_in_the_jaxpr():
    """The series has a static term count and a jnp.sum; no while loop appears (design section 0)."""
    m = _model()
    jaxpr = jax.make_jaxpr(lambda p: m.displacement(p, _POINTS, _TIMES))(jnp.asarray([0.3, 2.0, 5.0]))
    counts = primitive_counts(jaxpr.jaxpr)
    assert counts.get("while", 0) == 0


def test_gradients_finite_at_and_before_t0():
    """The unselected branch is finite: jvp and vjp wrt params are finite (and exactly 0) for t <= t0."""
    m = _model()
    times = jnp.asarray([_T0 - 30.0, _T0])
    f = lambda p: m.displacement(p, _INSIDE, times)  # noqa: E731
    p = jnp.asarray([0.3, 2.0, 5.0])
    _, jt = jax.jvp(f, (p,), (jnp.asarray([1.0, 1.0, 1.0]),))
    assert bool(jnp.all(jnp.isfinite(jt))) and bool(jnp.all(jt == 0.0))
    g = jax.grad(lambda q: jnp.sum(f(q)))(p)
    assert bool(jnp.all(jnp.isfinite(g))) and bool(jnp.all(g == 0.0))
    h = jax.hessian(lambda q: jnp.sum(f(q)))(p)
    assert bool(jnp.all(jnp.isfinite(h)))


def test_declared_modes_run_and_undeclared_mode_raises():
    """jvp, vjp and hvp run through satobs.forward.ad with finite results; an unknown mode raises."""
    m = _model()
    p = jnp.asarray([0.3, 2.0, 5.0])
    times = jnp.asarray([_T0 + 400.0])
    f = lambda q: m.displacement(q, _INSIDE, times)  # noqa: E731
    w = jnp.ones((1, 3, 3))
    v = jnp.asarray([0.1, 0.2, -0.3])
    assert bool(jnp.all(jnp.isfinite(differentiate(f, m.metadata, "jvp")(p, v))))
    assert bool(jnp.all(jnp.isfinite(differentiate(f, m.metadata, "vjp")(p, w))))
    assert bool(jnp.all(jnp.isfinite(differentiate(f, m.metadata, "hvp", weights=w)(p, v))))
    for mode in ("jvp", "vjp", "hvp"):
        check_declared(m.metadata, mode)
    with pytest.raises(UndeclaredADModeError):
        check_declared(m.metadata, "fwd")


def test_hvp_matches_closed_form_second_derivative_in_s_inf_and_c_v():
    """The mixed second derivative d2 u / d s_inf d c_v equals -U'(T) tau / H^2 with U' = sum 2 exp(-M^2 T)."""
    m = _model()
    tau = 400.0
    p = jnp.asarray([0.3, 2.0, 5.0])
    pt = _INSIDE[:1]
    times = jnp.asarray([_T0 + tau])
    f = lambda q: m.displacement(q, pt, times)  # noqa: E731
    w = jnp.ones((1, 1, 3))
    hv = differentiate(f, m.metadata, "hvp", weights=w)(p, jnp.asarray([0.0, 1.0, 0.0]))  # H e_c
    t_v = float(p[1]) * tau / float(p[2]) ** 2
    ms2 = (np.pi * (2.0 * np.arange(N_TERMS) + 1.0) / 2.0) ** 2
    du_dt = float(np.sum(2.0 * np.exp(-ms2 * t_v)))
    expected = -du_dt * tau / float(p[2]) ** 2
    assert_roundoff(
        float(hv[0]) - expected, scale=abs(expected) + 1.0, n_ops=_N_OPS, dtype="float64", label="hvp_s_inf_c_v"
    )


def test_module_is_importable_by_name():
    """The module path is satobs.forward.settlement."""
    assert importlib.import_module("satobs.forward.settlement").ConsolidatingFootprint is ConsolidatingFootprint
