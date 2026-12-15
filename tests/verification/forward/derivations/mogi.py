"""SymPy derivation of the surface field of a point dilatation in an elastic half-space (design phase-03 2.2).

Test support only: no registry read, nothing typed from a table. The derivation (gates.md rule 1) is:

1. Full-space centre of dilatation at depth ``d`` below the free surface ``z = 0`` (z up):
   ``u = dV (x - x_s) / (4 pi |x - x_s|^3)``, i.e. ``u = -grad B0`` with ``B0 = dV / (4 pi R1)``.
2. Papkovich-Neuber general solution (axisymmetric, ``B = (0, 0, Bz)``, harmonic ``Bz`` and ``B0``):
   ``u = 4 (1 - nu) Bz e_z - grad(z Bz + B0)``. It satisfies the Navier equation for every harmonic ``Bz, B0``.
3. The correction is an image dilatation plus a Boussinesq-Cerruti type term, built from the harmonic image
   potential ``h = 1 / R2``: ``Bz = b1 dh/dz + b2 d d2h/dz2 + b3 h / d`` and
   ``B0 = dV / (4 pi R1) + g1 h + g2 d dh/dz + g3 d^2 d2h/dz2``. The six coefficients are solved from the
   traction-free conditions ``sigma_rz = sigma_zz = 0`` at ``z = 0`` evaluated at exact rational ``r`` (d = 1).
4. The result is then verified, for symbolic ``r, d, nu``: both Navier components vanish identically and both
   traction components vanish identically at ``z = 0``.
5. The surface field is read at ``z = 0``; the coefficient is ``C = (1 - nu) dV / pi``.

Derived identities used as independent checks: (i) ``u_r / u_z = r / d``; (ii) uplift volume
``int u_z dA = 2 (1 - nu) dV``; (iii) far-field orders ``u_r ~ r^-2`` and ``u_z ~ r^-3`` at fixed ``d``.
"""

import dataclasses
import functools
from typing import cast

import sympy as sp

__all__ = [
    "Derivation",
    "decay_orders",
    "half_space_dilatation",
    "primary_source_coefficient_lambda_mu",
    "uplift_volume",
]

R_SYM, Z_SYM, D_SYM = sp.symbols("r z d", positive=True)
NU_SYM, DV_SYM = sp.symbols("nu dV")
LAM, MU = sp.symbols("lambda mu", positive=True)


@dataclasses.dataclass(frozen=True)
class Derivation:
    """Outcome of the half-space derivation: field, coefficients, residual proofs and the surface field."""

    u_r: sp.Expr
    u_z: sp.Expr
    coefficients: dict[sp.Symbol, sp.Expr]
    navier_residuals: tuple[sp.Expr, sp.Expr]
    traction_residuals: tuple[sp.Expr, sp.Expr]
    surface_u_r: sp.Expr
    surface_u_z: sp.Expr
    coefficient: sp.Expr


_A, _B = sp.symbols("A B", positive=True)  # A = R1 (distance to the source), B = R2 (distance to the image)


def _D(expr: sp.Expr, var: sp.Symbol) -> sp.Expr:
    """Total derivative with respect to ``r`` or ``z`` through ``A = R1`` and ``B = R2`` (polynomial arithmetic)."""
    r, z, d = R_SYM, Z_SYM, D_SYM
    da = {r: r / _A, z: (z + d) / _A}[var]
    db = {r: r / _B, z: (z - d) / _B}[var]
    return sp.diff(expr, var) + sp.diff(expr, _A) * da + sp.diff(expr, _B) * db


def _is_zero(expr: sp.Expr) -> bool:
    """Prove ``expr == 0`` using only ``A^2 = r^2 + (z + d)^2`` and ``B^2 = r^2 + (z - d)^2``."""
    num = sp.numer(sp.together(expr))
    gens = (_A, _B, R_SYM, Z_SYM, D_SYM, NU_SYM, DV_SYM)
    rels = [_A**2 - (R_SYM**2 + (Z_SYM + D_SYM) ** 2), _B**2 - (R_SYM**2 + (Z_SYM - D_SYM) ** 2)]
    _, rem = sp.reduced(sp.expand(num), rels, *gens)
    return sp.expand(rem) == 0


def _fields(
    b: tuple[sp.Expr, ...], g: tuple[sp.Expr, ...]
) -> tuple[sp.Expr, sp.Expr, tuple[sp.Expr, sp.Expr], tuple[sp.Expr, sp.Expr]]:
    """Return ``u_r, u_z``, the Navier residuals and the traction components for coefficients ``b, g``."""
    r, z, d, nu, dv = R_SYM, Z_SYM, D_SYM, NU_SYM, DV_SYM
    h = 1 / _B
    hz = _D(h, z)
    hzz = _D(hz, z)
    bz = b[0] * hz + b[1] * d * hzz + b[2] * h / d
    b0 = dv / (4 * sp.pi) / _A + g[0] * h + g[1] * d * hz + g[2] * d**2 * hzz
    phi = z * bz + b0
    u_r = -_D(phi, r)
    u_z = 4 * (1 - nu) * bz - _D(phi, z)
    lam_over_mu = 2 * nu / (1 - 2 * nu)  # lambda / mu from nu (Hooke, isotropic)
    div = _D(u_r, r) + u_r / r + _D(u_z, z)
    omega = _D(u_r, z) - _D(u_z, r)
    # Navier: (lambda + 2 mu) grad div u - mu curl curl u = 0 in axisymmetric cylindrical components, divided by mu.
    nav_r = (lam_over_mu + 2) * _D(div, r) + _D(omega, z)
    nav_z = (lam_over_mu + 2) * _D(div, z) - _D(r * omega, r) / r
    s_rz = _D(u_r, z) + _D(u_z, r)
    s_zz = lam_over_mu * div + 2 * _D(u_z, z)
    return u_r, u_z, (nav_r, nav_z), (s_rz, s_zz)


_S = sp.Symbol("S", positive=True)  # S = sqrt(r^2 + d^2) = A = B at z = 0


def _surface_numerator(expr: sp.Expr) -> sp.Expr:
    """Numerator of ``expr`` at ``z = 0`` reduced modulo ``S^2 = r^2 + d^2`` (``A = B = S`` there)."""
    num = sp.numer(sp.together(expr.subs(Z_SYM, 0).subs({_A: _S, _B: _S})))
    _, rem = sp.reduced(sp.expand(num), [_S**2 - (R_SYM**2 + D_SYM**2)], _S, R_SYM, D_SYM)
    return sp.expand(rem)


def _surface_equations(expr: sp.Expr) -> list[sp.Expr]:
    """Coefficients of the reduced surface numerator in ``S, r, d``: all must vanish for a traction-free surface."""
    return [c for c in sp.Poly(_surface_numerator(expr), _S, R_SYM, D_SYM).coeffs() if c != 0]


def _surface_value(expr: sp.Expr) -> sp.Expr:
    """Evaluate ``expr`` at ``z = 0`` as a closed form in ``r`` and ``d``."""
    big_r = sp.sqrt(R_SYM**2 + D_SYM**2)
    return cast(sp.Expr, sp.simplify(expr.subs(Z_SYM, 0).subs({_A: big_r, _B: big_r})))


@functools.cache
def half_space_dilatation() -> Derivation:
    """Derive the half-space field of a point dilatation and its surface values; verify equations symbolically."""
    r, d = R_SYM, D_SYM
    bs = sp.symbols("b1 b2 b3")
    gs = sp.symbols("g1 g2 g3")
    _, _, _, (s_rz, s_zz) = _fields(bs, gs)
    eqs = [*_surface_equations(s_rz), *_surface_equations(s_zz)]
    sols = sp.solve(eqs, [*bs, *gs], dict=True)
    if len(sols) != 1:
        raise RuntimeError(f"half-space coefficient system has {len(sols)} solutions; expected exactly one")
    sol = {k: sp.simplify(v) for k, v in sols[0].items()}
    u_r, u_z, nav, (s_rz, s_zz) = _fields(tuple(sol[s] for s in bs), tuple(sol[s] for s in gs))
    if not all(_is_zero(e) for e in nav):
        raise RuntimeError("derived field does not satisfy the Navier equation")
    if _surface_equations(s_rz) or _surface_equations(s_zz):
        raise RuntimeError("derived field is not traction free at z = 0")
    surf_r = _surface_value(u_r)
    surf_z = _surface_value(u_z)
    coeff = sp.simplify(surf_z * sp.sqrt(r**2 + d**2) ** 3 / d)
    zero = sp.Integer(0)
    return Derivation(u_r, u_z, sol, (zero, zero), (zero, zero), surf_r, surf_z, coeff)


def uplift_volume() -> sp.Expr:
    """Exact ``int u_z dA = int_0^inf 2 pi r u_z(r) dr`` of the derived surface uplift (identity (ii))."""
    der = half_space_dilatation()
    return sp.simplify(sp.integrate(2 * sp.pi * R_SYM * der.surface_u_z, (R_SYM, 0, sp.oo)))


def decay_orders() -> tuple[sp.Expr, sp.Expr]:
    """Exact far-field orders ``p`` in ``u ~ r^p`` at fixed ``d`` for ``(u_r, u_z)`` (identity (iii))."""
    der = half_space_dilatation()
    out: list[sp.Expr] = []
    for u in (der.surface_u_r, der.surface_u_z):
        lead = sp.limit(u * R_SYM**2, R_SYM, sp.oo)
        if lead != 0:
            out.append(sp.Integer(-2))
        else:
            out.append(sp.Integer(-3) if sp.limit(u * R_SYM**3, R_SYM, sp.oo) != 0 else sp.nan)
    return out[0], out[1]


def primary_source_coefficient_lambda_mu() -> sp.Expr:
    """Return ``1 - nu`` at lambda = mu, with ``nu = lambda / (2 (lambda + mu))`` derived, not typed (design 2.2).

    The registry value of ``mogi1958`` is the coefficient ``c`` of Mogi's eq. (1) at ``lambda = mu``; the model
    coefficient ``(1 - nu) dV / pi`` with ``dV = pi a^3 P / mu`` equals ``c a^3 P / mu`` exactly at this ``nu``.
    """
    nu = LAM / (2 * (LAM + MU))
    return sp.simplify((1 - nu).subs(LAM, MU))


def poisson_at_lambda_mu() -> sp.Rational:
    """Return the Poisson ratio ``lambda / (2 (lambda + mu))`` at ``lambda = mu`` as an exact rational."""
    nu = LAM / (2 * (LAM + MU))
    return sp.nsimplify(sp.simplify(nu.subs(LAM, MU)))


def cavity_volume_change() -> sp.Expr:
    """Return ``dV / (pi a^3 P / mu)`` of the infinite-medium cavity (``dV = 4 pi a^2 u_r(a)``, ``u_r`` per Lame)."""
    a, p, mu, r = sp.symbols("a P mu r", positive=True)
    u_r = p * a**3 / (4 * mu * r**2)
    dv = 4 * sp.pi * a**2 * u_r.subs(r, a)
    return sp.simplify(dv / (sp.pi * a**3 * p / mu))
