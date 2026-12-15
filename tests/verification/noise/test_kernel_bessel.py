"""Independent derivation of the half-integer Matern kernels from the Bessel definition (phase-04 design 3.4, rule 1).

Law checked: Matern covariance C(h) = sill 2^(1 - nu) / Gamma(nu) (sqrt(2 nu) r)^nu K_nu(sqrt(2 nu) r), r = h / rho
(Stein 1999, Interpolation of Spatial Data; Rasmussen and Williams 2006, ch. 4). Two routes, neither shares code with
the library: SymPy ``besselk`` of order 1/2, 3/2 and 5/2 reduced to elementary functions, and ``mpmath.besselk`` at 30
digits at drawn lags. The library kernels are compared against both, and the limit h -> 0 gives the sill (SymPy
``limit``). The rho parameterisation is the working one of design 3.4 (no rescaling). ``mpmath`` is a transitive
dependency of ``sympy`` and is imported by tests only. This file carries no reference key on purpose: a wrong kernel
cannot hide behind an unverified registry key. Synthetic data only; no test calls ``transform``.
"""

import functools
import math
from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from hypothesis import given
from hypothesis import strategies as st

from satobs.noise.turbulence import covariance_function
from satobs.testing.tolerances import assert_roundoff

pytestmark = pytest.mark.verification

DT = np.dtype(np.float64)
DPS = 30  # digits of the mpmath route
N_OPS = 12  # operation count of the library closed form (one sqrt, a polynomial, one exp, a product)
NU_HALF = sp.Rational(1, 2)
CASES = (
    ("exponential", 0.5, NU_HALF),
    ("matern", 0.5, NU_HALF),
    ("matern", 1.5, 3 * NU_HALF),
    ("matern", 2.5, 5 * NU_HALF),
)

_R = sp.symbols("r", positive=True)
_SILL = sp.symbols("sill", positive=True)


def _bessel_definition(nu: Any) -> sp.Expr:
    """Return the Bessel-definition kernel as a SymPy expression in (sill, r) with the K_nu left unevaluated."""
    s = sp.sqrt(2 * nu) * _R
    return _SILL * 2 ** (1 - nu) / sp.gamma(nu) * s**nu * sp.besselk(nu, s)


@functools.cache
def _elementary(nu: Any) -> sp.Expr:
    """Reduce the Bessel definition to elementary functions (route 1)."""
    out = sp.simplify(_bessel_definition(nu).rewrite(sp.exp))
    assert not out.has(sp.besselk), f"nu={nu}: K_nu not reduced to elementary functions: {out}"
    return out


def _mp_kernel(nu: Any, sill: float, r: float) -> Any:
    """Route 2: the Bessel definition evaluated with mpmath at DPS digits."""
    with mp.workdps(DPS):
        n = mp.mpf(nu.p) / mp.mpf(nu.q)
        s = mp.sqrt(2 * n) * mp.mpf(r)
        return mp.mpf(sill) * 2 ** (1 - n) / mp.gamma(n) * s**n * mp.besselk(n, s)


@functools.cache
def _sympy_callable(snu: Any) -> Callable[[Any, Any], Any]:
    """Return the SymPy elementary form compiled once to an mpmath function of (sill, r)."""
    return sp.lambdify((_SILL, _R), _elementary(snu), modules="mpmath")


def _sympy_value(snu: Any, sill: float, r: float) -> float:
    with mp.workdps(DPS):
        return float(_sympy_callable(snu)(mp.mpf(sill), mp.mpf(r)))


@pytest.mark.parametrize(("family", "nu", "snu"), CASES, ids=[f"{c[0]}-{c[1]}" for c in CASES])
def test_sympy_reduction_is_elementary_and_has_sill_limit(family: str, nu: float, snu: Any) -> None:
    """SymPy reduces K_nu (nu = 1/2, 3/2, 5/2) to elementary functions and lim_{r->0} C = sill (Stein 1999, ch. 2)."""
    expr = _elementary(snu)
    assert sp.limit(expr, _R, 0, "+") == _SILL
    assert sp.limit(_bessel_definition(snu), _R, 0, "+") == _SILL
    zero = covariance_function(jnp.asarray(0.0), jnp.asarray(2.5), jnp.asarray(3.0), family=family, nu=nu)
    assert float(zero) == 2.5


@pytest.mark.parametrize(("family", "nu", "snu"), CASES, ids=[f"{c[0]}-{c[1]}" for c in CASES])
@given(
    h=st.floats(1e-3, 40.0, allow_nan=False, allow_infinity=False),
    rho=st.floats(0.5, 12.0, allow_nan=False, allow_infinity=False),
    sill=st.floats(0.25, 4.0, allow_nan=False, allow_infinity=False),
)
def test_library_kernel_matches_sympy_and_mpmath(
    family: str, nu: float, snu: Any, h: float, rho: float, sill: float
) -> None:
    """The library kernel equals the SymPy elementary form and the 30-digit mpmath Bessel value at drawn lags."""
    r = h / rho
    lib = float(covariance_function(jnp.asarray(h), jnp.asarray(sill), jnp.asarray(rho), family=family, nu=nu))
    ref_mp = _mp_kernel(snu, sill, r)
    ref_sp = _sympy_value(snu, sill, r)
    scale = float(abs(ref_mp))
    # exp(-s) carries relative error s u from the rounded argument s = sqrt(2 nu) h / rho (Higham 2002, sec. 1.17)
    n_ops = N_OPS + math.ceil(math.sqrt(2.0 * nu) * r)
    # the two independent routes agree with each other far below the library round-off
    assert abs(ref_sp - float(ref_mp)) <= 1e-14 * max(scale, 1e-300) + 1e-300
    assert_roundoff(lib - float(ref_mp), scale=scale, n_ops=n_ops, dtype=DT, label=f"bessel {family} nu={nu} mpmath")
    assert_roundoff(lib - ref_sp, scale=scale, n_ops=n_ops, dtype=DT, label=f"bessel {family} nu={nu} sympy")


def test_matern_half_is_the_exponential_kernel() -> None:
    """Nu = 1/2: SymPy reduces the Bessel definition to sill exp(-r), the exponential kernel (rho: e-folding length)."""
    assert sp.simplify(_elementary(NU_HALF) - _SILL * sp.exp(-_R)) == 0
