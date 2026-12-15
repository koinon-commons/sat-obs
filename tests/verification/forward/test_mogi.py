"""P03-C01 verification of satobs.forward.mogi.MogiSource against SymPy-derived closed forms (design 2.2, 5, 7).

Key ``mogi1958`` (VERIFIED, derived): the coefficient c = 3/4 of Mogi 1958 eqs (1) and (2) at lambda = mu. The general
Poisson-ratio field is compared with ``half_space_dilatation()`` (tests/verification/forward/derivations/mogi.py),
which verifies the Navier equation and the traction-free surface symbolically. Nothing physical is typed here: the
Poisson ratio at lambda = mu is derived in SymPy, ``c`` is read through ``reference()``, every other number is drawn.
Points are drawn on a dyadic grid (multiples of 2^-8 m) so that ``e - e_s`` is exact in float64.
"""

import logging
import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
from hypothesis import assume, given
from hypothesis import strategies as st
from sibling import load_sibling  # pyright: ignore[reportMissingImports]  # tests/harness: pytest pythonpath only

from satobs.forward.history import ConstantHistory, ExponentialHistory, StepHistory
from satobs.forward.mogi import MogiSource
from satobs.testing.forward_fixtures.mogi import FIXTURE
from satobs.testing.provenance import reference
from satobs.testing.tolerances import (
    assert_array_roundoff,
    assert_convergence_order,
    assert_exponential_convergence,
    assert_positive,
    assert_roundoff,
    assert_within_band,
)

der = load_sibling("tests/verification/forward/derivations/mogi.py")
LOG = logging.getLogger(__name__)
F64 = "float64"
_Q = 2.0**-8


def _grid(lo: float, hi: float):
    return st.integers(round(lo / _Q), round(hi / _Q)).map(lambda k: k * _Q)


_NU = st.floats(0.0, 0.5, allow_subnormal=False)
_DEPTH = _grid(20.0, 5.0e3)
_OFFSET = _grid(-2.0e4, 2.0e4)
_CENTRE = _grid(-2.0e4, 2.0e4)
_DV = st.floats(1.0e4, 1.0e8, allow_subnormal=False)
_T = jnp.asarray([0.0])
_disp = eqx.filter_jit(lambda m, p, pts, t: m.displacement(p, pts, t))  # eager dispatch is ~50 ms per call


def _model(nu: float, history=None) -> MogiSource:
    return MogiSource(jnp.asarray(nu)) if history is None else MogiSource(jnp.asarray(nu), history)


def _field(nu, e_s, n_s, d, dv, de, dn, times=_T, history=None):
    pts = jnp.asarray([[e_s + de, n_s + dn, 0.0]])
    return _disp(_model(nu, history), jnp.asarray([e_s, n_s, d, dv]), pts, times)


@pytest.mark.verification
@given(
    a=st.floats(1.0, 200.0, allow_subnormal=False),
    pressure=st.floats(1.0e5, 1.0e8, allow_subnormal=False),
    mu=st.floats(1.0e9, 1.0e11, allow_subnormal=False),
    e_s=_CENTRE,
    n_s=_CENTRE,
    f=_DEPTH,
    de=_OFFSET,
    dn=_OFFSET,
)
def test_mogi_matches_primary_source_form_at_nu_quarter(a, pressure, mu, e_s, n_s, f, de, dn):
    """Mogi 1958 eqs (1), (2) at lambda = mu (key mogi1958): u_z = c a^3 P/mu f/R^3, u_h = c a^3 P/mu r/R^3.

    nu = lambda / (2 (lambda + mu)) is derived in SymPy at lambda = mu, dV = pi a^3 P / mu is the infinite-medium
    cavity volume change (SymPy: 4 pi a^2 u_r(a)), and c is read from the registry.
    """
    ref = reference("mogi1958")
    nu = float(der.poisson_at_lambda_mu())
    assert_within_band(
        float(der.primary_source_coefficient_lambda_mu()),
        ref=float(ref.value),
        band=ref.band,
        label="mogi1958 c = 1 - nu at lambda = mu",
        band_kind=ref.band_kind,
    )
    assert der.cavity_volume_change() == 1
    dv = math.pi * a**3 * pressure / mu
    got = _field(nu, e_s, n_s, f, dv, de, dn)[0, 0]
    k = ref.value * a**3 * pressure / mu
    r2 = de**2 + dn**2
    r3 = (f**2 + r2) ** 1.5
    want = jnp.asarray([k * de / r3, k * dn / r3, k * f / r3])
    assert_array_roundoff(got, want, n_ops=16, dtype=F64, label="mogi primary form nu=1/4 (u_e, u_n, u_z)")
    uh = math.hypot(float(got[0]), float(got[1]))
    assert_roundoff(
        uh - k * math.sqrt(r2) / r3, scale=k * math.sqrt(r2) / r3, n_ops=16, dtype=F64, label="mogi primary |u_h|"
    )


@pytest.mark.verification
def test_derivation_is_verified_symbolically(record_property):
    """SymPy: Navier and traction-free surface hold identically; coefficient (1 - nu) dV/pi; identities (i) to (iii)."""
    d = der.half_space_dilatation()
    r, dep, nu, dv = der.R_SYM, der.D_SYM, der.NU_SYM, der.DV_SYM
    LOG.info(
        "half-space dilatation: surface u_r = %s, u_z = %s, coefficients %s",
        d.surface_u_r,
        d.surface_u_z,
        d.coefficients,
    )
    record_property("derivation", f"u_r={d.surface_u_r}; u_z={d.surface_u_z}; coefficients={d.coefficients}")
    assert d.navier_residuals == (0, 0) and d.traction_residuals == (0, 0)
    assert sp.simplify(d.coefficient - (1 - nu) * dv / sp.pi) == 0
    assert sp.simplify(d.surface_u_r / d.surface_u_z - r / dep) == 0  # (i)
    assert sp.simplify(der.uplift_volume() - 2 * (1 - nu) * dv) == 0  # (ii)
    assert der.decay_orders() == (-2, -3)  # (iii)


@pytest.mark.verification
@given(nu=_NU, e_s=_CENTRE, n_s=_CENTRE, d=_DEPTH, dv=_DV, sign=st.sampled_from((-1.0, 1.0)), de=_OFFSET, dn=_OFFSET)
def test_mogi_equals_closed_form(nu, e_s, n_s, d, dv, sign, de, dn):
    """Model equals the SymPy-derived half-space surface field for general nu (design 2.2 check 2, n_ops=16)."""
    r = math.hypot(de, dn)
    assume(r >= 1.0)
    dv = sign * dv
    d_ = der.half_space_dilatation()
    u_r = sp.lambdify((der.R_SYM, der.D_SYM, der.NU_SYM, der.DV_SYM), d_.surface_u_r, "math")(r, d, nu, dv)
    u_z = sp.lambdify((der.R_SYM, der.D_SYM, der.NU_SYM, der.DV_SYM), d_.surface_u_z, "math")(r, d, nu, dv)
    want = jnp.asarray([u_r * de / r, u_r * dn / r, u_z])
    got = _field(nu, e_s, n_s, d, dv, de, dn)[0, 0]
    assert_array_roundoff(got, want, n_ops=16, dtype=F64, label="mogi closed form (derived, general nu)")


@pytest.mark.verification
@given(nu=_NU, e_s=_CENTRE, n_s=_CENTRE, d=_DEPTH, dv=_DV, de=_OFFSET, dn=_OFFSET, beta=st.floats(-math.pi, math.pi))
def test_mogi_axisymmetric(nu, e_s, n_s, d, dv, de, dn, beta):
    """Axisymmetry (design 5): rotation covariance about the source and |u_h| d = r u_u (D-Rot, ratio r/d)."""
    c, s = math.cos(beta), math.sin(beta)
    rde, rdn = c * de - s * dn, s * de + c * dn
    pts = jnp.asarray([[e_s + de, n_s + dn, 0.0], [e_s + rde, n_s + rdn, 0.0]])
    u = _disp(MogiSource(jnp.asarray(nu)), jnp.asarray([e_s, n_s, d, dv]), pts, _T)[0]
    ue, un = c * u[0, 0] - s * u[0, 1], s * u[0, 0] + c * u[0, 1]
    # the rotated point is itself rounded (e_s + rde): the defect scales with (|e_s| + r) / R, so n_ops widens
    scale_pos = (abs(e_s) + abs(n_s) + math.hypot(de, dn)) / math.hypot(math.hypot(de, dn), d)
    assume(scale_pos < 1.0e2)
    assert_array_roundoff(
        u[1],
        jnp.asarray([ue, un, u[0, 2]]),
        n_ops=12 + 4 * math.ceil(scale_pos),
        dtype=F64,
        label="mogi rotation covariance",
    )
    r = math.hypot(de, dn)
    uh = jnp.hypot(u[0, 0], u[0, 1])
    assert_roundoff(
        float(uh * d - u[0, 2] * r), scale=float(u[0, 2] * r), n_ops=12, dtype=F64, label="mogi |u_h| d = r u_u"
    )


@pytest.mark.verification
@given(nu=_NU, d=_DEPTH, dv=_DV, phi=st.floats(-math.pi, math.pi))
def test_mogi_far_field_decay(nu, d, dv, phi):
    """At fixed depth u_h ~ r^-2 and u_u ~ r^-3 (derived orders -2, -3): observed on a geometric radius sequence."""
    radii = np.asarray([d * 10.0**k for k in (1, 2, 3, 4)])
    pts = jnp.asarray([[r * math.cos(phi), r * math.sin(phi), 0.0] for r in radii])
    u = _disp(MogiSource(jnp.asarray(nu)), jnp.asarray([0.0, 0.0, d, dv]), pts, _T)[0]
    uh, uu = np.hypot(np.asarray(u[:, 0]), np.asarray(u[:, 1])), np.abs(np.asarray(u[:, 2]))
    hs = 1.0 / radii  # field ~ h^p with h = 1/r: observed order is minus the decay exponent
    orders = der.decay_orders()
    assert_convergence_order(
        hs, uh, expected=-float(orders[0]), reference_abs=float(uh[0]), label="mogi decay u_h (r^-2)"
    )
    assert_convergence_order(
        hs, uu, expected=-float(orders[1]), reference_abs=float(uu[0]), label="mogi decay u_u (r^-3)"
    )


@pytest.mark.verification
@given(nu=_NU, d=_DEPTH, dv=_DV, sign=st.sampled_from((-1.0, 1.0)))
def test_mogi_uplift_volume(nu, d, dv, sign):
    """Uplift volume int u_u dA = 2 (1 - nu) dV (derived, identity ii); mapped Gauss-Legendre, exponential in nodes."""
    dv = sign * dv
    exact = float(sp.lambdify((der.NU_SYM, der.DV_SYM), der.uplift_volume(), "math")(nu, dv))
    model = MogiSource(jnp.asarray(nu))
    ns, errs = list(range(2, 26, 2)), []
    for n in ns:
        x, w = np.polynomial.legendre.leggauss(n)
        t, wt = 0.5 * (x + 1.0), 0.5 * w  # r = d t / (1 - t) maps (0, 1) onto (0, inf)
        r = d * t / (1.0 - t)
        pts = jnp.stack([jnp.asarray(r), jnp.zeros(n), jnp.zeros(n)], axis=-1)
        uz = np.asarray(_disp(model, jnp.asarray([0.0, 0.0, d, dv]), pts, _T)[0, :, 2])
        approx = float(np.sum(wt * 2.0 * math.pi * r * uz * d / (1.0 - t) ** 2))
        errs.append(abs(approx - exact))
    assert_exponential_convergence(ns, errs, reference_abs=abs(exact), label="mogi uplift volume vs 2(1-nu)dV")


@pytest.mark.verification
@given(nu=_NU, e_s=_CENTRE, n_s=_CENTRE, d=_DEPTH, dv=_DV, de=_OFFSET, dn=_OFFSET)
def test_mogi_depth_and_sign(nu, e_s, n_s, d, dv, de, dn):
    """Inflation (dV > 0) gives u_u > 0, deflation u_u < 0; d <= 0 is outside validity (NaN, never clamped)."""
    up = float(_field(nu, e_s, n_s, d, dv, de, dn)[0, 0, 2])
    down = float(_field(nu, e_s, n_s, d, -dv, de, dn)[0, 0, 2])
    # (1 - nu) = 0.5 at nu = 0.5 is the smallest factor: positive for every nu in the domain
    assert_positive([up, -down], scale=abs(dv) / (math.pi * (d**2 + de**2 + dn**2)), label="mogi uplift sign")
    bad = _field(nu, e_s, n_s, -d, dv, de, dn)
    assert bool(jnp.all(jnp.isnan(bad)))


@pytest.mark.verification
@given(data=st.data())
def test_mogi_strategy_exclusion_self_test(data):
    """The fixture's params strategy never draws d <= 0 and stays beyond the AD margin of both non-smooth sets."""
    p = data.draw(FIXTURE.params_strategy)
    pts = data.draw(FIXTURE.points_strategy)
    assert float(p[2]) > 0.0
    for name, pred in FIXTURE.non_smooth_predicates.items():
        assert not pred({"params": p, "points": pts}, FIXTURE.ad_margin(name, 2))
    on = {"params": p.at[2].set(-abs(p[2])), "points": pts}
    assert any(pred(on, 0.0) for pred in FIXTURE.non_smooth_predicates.values())


@pytest.mark.verification
@given(
    nu=_NU, e_s=_CENTRE, n_s=_CENTRE, d=_DEPTH, dv=_DV, de=_OFFSET, dn=_OFFSET,
    t0=st.floats(-10.0, 10.0, allow_subnormal=False), tau=st.floats(0.5, 20.0, allow_subnormal=False),
    times=st.lists(st.floats(-20.0, 40.0, allow_subnormal=False), min_size=3, max_size=3),
)  # fmt: skip
def test_mogi_time_history(nu, e_s, n_s, d, dv, de, dn, t0, tau, times):
    """Step and Exponential factors multiply the static field exactly (design 2.1, n_ops=2)."""
    t = jnp.asarray(times)
    static = _field(nu, e_s, n_s, d, dv, de, dn, t, ConstantHistory())
    for hist in (StepHistory(jnp.asarray(t0)), ExponentialHistory(jnp.asarray(t0), jnp.asarray(tau))):
        got = _field(nu, e_s, n_s, d, dv, de, dn, t, hist)
        want = hist(t)[:, None, None] * static
        assert_array_roundoff(got, want, n_ops=2, dtype=F64, label=f"mogi history {type(hist).__name__}")


@pytest.mark.verification
@given(
    nu=_NU, e_s=_CENTRE, n_s=_CENTRE, d=_DEPTH, dv1=_DV, dv2=_DV, de=_OFFSET, dn=_OFFSET,
    a=st.floats(-3.0, 3.0, allow_subnormal=False), b=st.floats(-3.0, 3.0, allow_subnormal=False),
)  # fmt: skip
def test_mogi_linear_in_source_strength(nu, e_s, n_s, d, dv1, dv2, de, dn, a, b):
    """Superposition (forward_superposition): F(a dV1 + b dV2) = a F(dV1) + b F(dV2) (n_ops=8)."""
    f1 = _field(nu, e_s, n_s, d, dv1, de, dn)
    f2 = _field(nu, e_s, n_s, d, dv2, de, dn)
    both = _field(nu, e_s, n_s, d, a * dv1 + b * dv2, de, dn)
    scale = float(jnp.max(jnp.abs(a * f1))) + float(jnp.max(jnp.abs(b * f2)))
    assert_roundoff(
        float(jnp.max(jnp.abs(both - (a * f1 + b * f2)))), scale=scale, n_ops=8, dtype=F64, label="mogi superposition"
    )
