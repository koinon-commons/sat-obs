"""SymPy derivation and 50-digit mpmath reference for 1D consolidation settlement (design phase-03 section 2.4).

Not a test module (no ``test_`` names, no markers, no fixtures); loaded by path through ``load_sibling``.

Equations derived here (gates.md rule 1), source Terzaghi, Theoretical Soil Mechanics (1943), Art. 99 eq 99(8),
Art. 101 eqs 101(2a-d), 101(3a,b), Art. 102 eq 102(7) as located in the registry entry ``terzaghi_consolidation``:

* excess pore pressure ``p_w(z, t)`` (never ``u``), ``dp_w/dt = c_v d2p_w/dz2``, ``z`` measured from the drained
  surface, ``p_w(0, t) = 0`` (drained), ``dp_w/dz(H, t) = 0`` (impermeable), ``p_w(z, 0) = p_0``;
* separation of variables: ``sin(M z / H)`` with ``cos(M) = 0``, so ``M_m = pi (2m + 1) / 2``;
* Fourier coefficient ``2 p_0 / M_m``; depth average of each mode ``2 p_0 / M_m^2``;
* ``U(T_v) = 1 - sum_m 2 / M_m^2 exp(-M_m^2 T_v)``, ``T_v = c_v t / H^2``.

The mpmath helpers evaluate the infinite series and tail sums at 50 digits; they never read the model.
"""

import math
from typing import Any

import mpmath as mp
import sympy as sp

DPS = 50  # working precision (digits) of every mpmath evaluation
mp.mp.dps = DPS


# ------------------------------------------------------------------------------------------ SymPy derivation
def sympy_symbols() -> dict[str, Any]:
    """Return the symbols of the derivation (integer mode index ``m``)."""
    return {
        "m": sp.Symbol("m", integer=True, nonnegative=True),
        "z": sp.Symbol("z", positive=True),
        "t": sp.Symbol("t", positive=True),
        "H": sp.Symbol("H", positive=True),
        "c": sp.Symbol("c", positive=True),
        "p0": sp.Symbol("p0", positive=True),
    }


def sympy_eigenvalue(m: Any) -> Any:
    """Return ``M_m = pi (2m + 1) / 2`` (the roots of ``cos(M) = 0``)."""
    return sp.pi * (2 * m + 1) / 2


def sympy_mode(s: dict[str, Any]) -> Any:
    """Return one mode of ``p_w(z, t)``: ``(2 p0 / M) sin(M z / H) exp(-M^2 c t / H^2)``."""
    M = sympy_eigenvalue(s["m"])
    return 2 * s["p0"] / M * sp.sin(M * s["z"] / s["H"]) * sp.exp(-(M**2) * s["c"] * s["t"] / s["H"] ** 2)


def sympy_pde_residual(s: dict[str, Any]) -> Any:
    """Return ``simplify(dp/dt - c d2p/dz2)`` for one mode; the PDE holds iff this is 0."""
    mode = sympy_mode(s)
    return sp.simplify(sp.diff(mode, s["t"]) - s["c"] * sp.diff(mode, s["z"], 2))


def sympy_bc_residuals(s: dict[str, Any]) -> tuple[Any, Any]:
    """Return ``(mode at z=0, d(mode)/dz at z=H)``; both are 0 for the drained surface and the impermeable base."""
    mode = sympy_mode(s)
    return sp.simplify(mode.subs(s["z"], 0)), sp.simplify(sp.diff(mode, s["z"]).subs(s["z"], s["H"]))


def sympy_cos_eigen_condition(s: dict[str, Any]) -> Any:
    """Return ``simplify(cos(M_m))``, which is 0 for every integer ``m`` (the eigenvalue condition)."""
    return sp.simplify(sp.cos(sympy_eigenvalue(s["m"])))


def sympy_fourier_coefficient(s: dict[str, Any]) -> Any:
    """Return ``(2/H) int_0^H p0 sin(M z/H) dz``, the initial-condition coefficient (equals ``2 p0 / M``)."""
    M = sympy_eigenvalue(s["m"])
    z, H, p0 = s["z"], s["H"], s["p0"]
    return sp.simplify(2 / H * sp.integrate(p0 * sp.sin(M * z / H), (z, 0, H)))


def sympy_depth_average(s: dict[str, Any]) -> Any:
    """Return ``(1/H) int_0^H mode dz`` (equals ``8 p0 exp(...)/(pi^2 (2m+1)^2)`` = ``(2 p0 / M^2) exp(...)``)."""
    z, H = s["z"], s["H"]
    return sp.simplify(sp.integrate(sympy_mode(s), (z, 0, H)) / H)


def sympy_orthogonality(j: int, k: int) -> Any:
    """Return ``int_0^1 sin(M_j x) sin(M_k x) dx`` for integers ``j, k``; 0 for ``j != k``, 1/2 for ``j == k``."""
    x = sp.Symbol("x", positive=True)
    return sp.simplify(sp.integrate(sp.sin(sympy_eigenvalue(j) * x) * sp.sin(sympy_eigenvalue(k) * x), (x, 0, 1)))


# -------------------------------------------------------------------------------------------- mpmath reference
def mp_lambda(m: Any) -> Any:
    """Return ``M_m^2 = (pi (2m + 1) / 2)^2`` at working precision."""
    return (mp.pi * (2 * m + 1) / 2) ** 2


def _mode_sum(term: Any, t_v: Any, start: int = 0) -> Any:
    """Sum ``term(m, M_m^2)`` over ``m >= start`` explicitly until ``exp(-M_m^2 T)`` is below ``10^-(DPS + 10)``.

    For ``T > 0`` the cutoff index is ``m_max = ceil((2 / pi) sqrt(E / T))`` with ``E = (DPS + 10) ln 10`` (the term
    is bounded by ``exp(-M^2 T)`` times a polynomial of low degree whose size is below the margin of 10 digits).
    """
    t = mp.mpf(t_v)
    exponent = (DPS + 10) * mp.log(10)
    m_max = int(mp.ceil(2 / mp.pi * mp.sqrt(exponent / t))) + 2
    return mp.fsum(term(m, mp_lambda(m)) for m in range(start, max(m_max, start + 1)))


def mp_u(t_v: Any) -> Any:
    """Return the infinite-series degree of consolidation ``U(T_v)`` at 50 digits (explicit sum, see ``_mode_sum``)."""
    t = mp.mpf(t_v)
    if t == 0:
        return mp.mpf(0)  # U(0) = 1 - sum 2/M^2 = 0 (Parseval, SymPy in the structures test)
    return 1 - _mode_sum(lambda _m, lam: 2 / lam * mp.exp(-lam * t), t)


def mp_u_partial(t_v: Any, n_terms: int) -> Any:
    """Return ``U`` truncated to ``n_terms`` modes at 50 digits (the model's formula in exact arithmetic)."""
    t = mp.mpf(t_v)
    return 1 - mp.fsum(2 / mp_lambda(m) * mp.exp(-mp_lambda(m) * t) for m in range(n_terms))


def mp_tail(n_terms: int, t_v: Any) -> Any:
    """Return the exact tail ``sum_{m >= N} (2 / M_m^2) exp(-M_m^2 T_v)`` at 50 digits."""
    t = mp.mpf(t_v)
    if t == 0:
        # sum_{m>=N} 8 / (pi^2 (2m+1)^2) = (8 / pi^2) zeta(2, N + 1/2) / 4 (Hurwitz zeta), exact at working precision
        return 8 / mp.pi**2 * mp.zeta(2, n_terms + mp.mpf(1) / 2) / 4
    return _mode_sum(lambda _m, lam: 2 / lam * mp.exp(-lam * t), t, n_terms)


def mp_tail_bound(n_terms: int, t_v: Any) -> Any:
    """Return the closed tail bound ``(2/M_N^2) exp(-M_N^2 T) / (1 - exp(-(M_{N+1}^2 - M_N^2) T))`` at 50 digits.

    Derivation: for ``T > 0`` the terms decrease in ``m`` and the ratio of consecutive terms is bounded by
    ``exp(-(M_{N+1}^2 - M_N^2) T)`` for ``m >= N`` (the gaps ``M_{m+1}^2 - M_m^2`` grow with ``m`` and the
    prefactor ``1/M^2`` decreases), so the tail is dominated by a geometric series.
    """
    t = mp.mpf(t_v)
    a, b = mp_lambda(n_terms), mp_lambda(n_terms + 1)
    return 2 / a * mp.exp(-a * t) / (1 - mp.exp(-(b - a) * t))


def mp_tail_derivative(n_terms: int, t_v: Any, order: int) -> Any:
    """Return the tail ``sum_{m >= N} (2/M^2) (1 + 2 M^2 T)^k exp(-M^2 T)`` for derivative order ``k`` (50 digits).

    Each differentiation of ``exp(-M^2 c t / H^2)`` with respect to ``log c``, ``log H`` or ``t`` multiplies a
    term by a polynomial in ``x = M^2 T`` of degree one (``-x``, ``2x``, ``-x``), and the second derivative has
    leading part ``x^2`` plus ``x``; the factor ``(1 + 2x)^k`` bounds its modulus for ``k = 0, 1, 2``.
    """
    t = mp.mpf(t_v)
    return _mode_sum(lambda _m, lam: 2 / lam * (1 + 2 * lam * t) ** order * mp.exp(-lam * t), t, n_terms)


def mp_solve_log(fn: Any, target: Any, guess: float) -> Any:
    """Return the root in ``T`` of ``log(fn(T)) = log(target)`` at working precision."""
    return mp.findroot(lambda t: mp.log(fn(t)) - mp.log(mp.mpf(target)), mp.mpf(guess))


def mp_t_v_min(n_terms: int, eps_trunc: float) -> Any:
    """Return the root in ``T_v`` of ``bound(N, T_v) = eps_trunc`` at 50 digits (the derived validity bound)."""
    return mp_solve_log(lambda t: mp_tail_bound(n_terms, t), eps_trunc, 0.2)


def mp_t_v_tail(n_terms: int, eps_trunc: float, order: int) -> Any:
    """Return the root in ``T`` of ``tail_k(N, T) = eps_trunc`` (the order-k derivative-series tail), 50 digits."""
    guess = float(mp_t_v_min(n_terms, eps_trunc))
    return mp_solve_log(lambda t: mp_tail_derivative(n_terms, t, order), eps_trunc, guess)


def mp_u_derivatives(c_v: float, h_dr: float, tau: float) -> dict[str, Any]:
    """Return the exact (infinite series) first derivatives of ``U`` at ``T = c_v tau / H^2`` w.r.t. ``c_v, H, tau``.

    ``dU/dT = sum_m 2 exp(-M_m^2 T)`` (``2 / M^2 * M^2``); the chain rule gives ``dT/dc_v = tau/H^2``,
    ``dT/dH = -2 c_v tau / H^3`` and ``dT/dtau = c_v / H^2``. The sum is ``(1/2)`` of a Jacobi theta value at its
    boundary and is summed explicitly.
    """
    c, h, t = mp.mpf(c_v), mp.mpf(h_dr), mp.mpf(tau)
    big_t = c * t / h**2
    du = _mode_sum(lambda _m, lam: 2 * mp.exp(-lam * big_t), big_t)
    return {
        "dU_dT": du,
        "dU_dc": du * t / h**2,
        "dU_dH": du * (-2 * c * t / h**3),
        "dU_dtau": du * c / h**2,
    }


def mp_u_second_derivative_t(t_v: Any) -> Any:
    """Return ``d2U/dT2 = -sum_m 2 M_m^2 exp(-M_m^2 T)`` at 50 digits."""
    t = mp.mpf(t_v)
    return _mode_sum(lambda _m, lam: -2 * lam * mp.exp(-lam * t), t)


def mp_half_time_factor() -> Any:
    """Return the root of ``U(T_v) = 1/2`` at 50 digits, found here (the stored registry number is not read)."""
    return mp.findroot(lambda t: mp_u(t) - mp.mpf(1) / 2, mp.mpf("0.2"))


def to_float(x: Any) -> float:
    """Convert an mpmath number to float."""
    return float(x)


def closed_form_finite_check(n_terms: int) -> float:
    """Return ``sum_{m<N} 2/M_m^2`` in float, which tends to 1 (``U(0) = 0``) as ``N`` grows; helper for limits."""
    return math.fsum(2.0 / ((math.pi * (2 * m + 1) / 2) ** 2) for m in range(n_terms))
