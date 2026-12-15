"""SymPy derivations for the thermal deck model (design phase-03 2.5, D-Therm; test support only, no registry reads).

The linear thermal strain law ``eps = alpha (T - T_ref)`` is integrated along a deck held at a fixed bearing
(``u(0) = 0``) to give the displacement at signed along-axis distance ``x``; the horizontal field of a deck of azimuth
``psi`` follows by projecting on the axis direction ``(sin psi, cos psi)``. The oddness about the bearing, the
parameter Hessian (bilinear, hence nonzero) and the rotation covariance (D-Rot, azimuth ``psi - beta``) are derived
here too. The numeric evaluators are lambdified SymPy expressions, independent of the model code.
"""

import numpy as np
import sympy as sp

alpha, temp, t_ref, x, length = sp.symbols("alpha T t_ref x L", real=True)
e, n, e_fix, n_fix, psi, beta = sp.symbols("e n e_fix n_fix psi beta", real=True)

PARAMS = (alpha, e_fix, n_fix)


def strain_law_displacement() -> sp.Expr:
    """Return ``u(x)`` solving ``du/dx = alpha (T - t_ref)`` with the bearing fixed, ``u(0) = 0`` (SymPy ODE)."""
    u = sp.Function("u")
    sol = sp.dsolve(sp.Eq(u(x).diff(x), alpha * (temp - t_ref)), u(x), ics={u(0): 0})
    return sp.simplify(sol.rhs)


def length_change() -> sp.Expr:
    """Return the end displacement ``u(L)`` of a deck of length ``L``: derived, equals ``alpha (T - t_ref) L``."""
    return sp.simplify(strain_law_displacement().subs(x, length))


def along_axis_distance() -> sp.Expr:
    """Return the signed along-axis distance ``ell`` of a point from the bearing for axis azimuth ``psi``."""
    return (e - e_fix) * sp.sin(psi) + (n - n_fix) * sp.cos(psi)


def deck_field() -> sp.Matrix:
    """Return the ENU displacement: the strain-law displacement at ``x = ell`` along ``(sin psi, cos psi, 0)``."""
    u_axis = strain_law_displacement().subs(x, along_axis_distance())
    return sp.Matrix([u_axis * sp.sin(psi), u_axis * sp.cos(psi), 0])


def printed_components() -> sp.Matrix:
    """Return the components exactly as printed in design 2.5, for a symbolic equality check."""
    ell = (e - e_fix) * sp.sin(psi) + (n - n_fix) * sp.cos(psi)
    u_axis = alpha * (temp - t_ref) * ell
    return sp.Matrix([u_axis * sp.sin(psi), u_axis * sp.cos(psi), 0])


def oddness_residual() -> sp.Matrix:
    """Return ``u(reflection of the point through the bearing) + u(point)``; simplifies to zero (odd in ell)."""
    f = deck_field()
    reflected = f.subs({e: 2 * e_fix - e, n: 2 * n_fix - n}, simultaneous=True)
    return sp.simplify(reflected + f)


def hessian_wrt_params() -> sp.Matrix:
    """Return the Hessians of the three components with respect to ``(alpha, e_fix, n_fix)``, stacked (9 by 3)."""
    f = deck_field()
    return sp.Matrix.vstack(*[sp.hessian(f[i], PARAMS) for i in range(3)])


def rotation_covariance_residual() -> sp.Matrix:
    """Return ``u'(Rot(beta) r) - Rot(beta) u(r)`` with the azimuth changed to ``psi - beta`` (D-Rot); zero.

    ``Rot(beta)`` is the counter-clockwise rotation of (e, n) vectors; the points and the bearing rotate together.
    """
    rot = sp.Matrix([[sp.cos(beta), -sp.sin(beta)], [sp.sin(beta), sp.cos(beta)]])
    f = deck_field()
    base = sp.Matrix([f[0], f[1]])
    p, b = rot * sp.Matrix([e, n]), rot * sp.Matrix([e_fix, n_fix])
    moved = f.subs(psi, psi - beta).subs({e: p[0], n: p[1], e_fix: b[0], n_fix: b[1]}, simultaneous=True)
    return sp.simplify(sp.Matrix([moved[0], moved[1]]) - rot * base)


def numeric_field():
    """Return a numpy ``f(alpha, e_fix, n_fix, temp, t_ref, psi, points) -> (point, 3)`` from ``deck_field``."""
    fn = sp.lambdify((alpha, e_fix, n_fix, temp, t_ref, psi, e, n), list(deck_field()), modules="numpy")

    def evaluate(a, ef, nf, t, tr, az, points):
        cols = fn(a, ef, nf, t, tr, az, points[:, 0], points[:, 1])
        return np.stack([np.broadcast_to(c, points[:, 0].shape) for c in cols], axis=-1)

    return evaluate


def numeric_hessian():
    """Return a numpy ``h(alpha, e_fix, n_fix, temp, t_ref, psi, points) -> (point, 3, 3, 3)``: [point, comp, i, j]."""
    hess = [sp.hessian(c, PARAMS) for c in deck_field()]
    fns = [sp.lambdify((alpha, e_fix, n_fix, temp, t_ref, psi, e, n), h, modules="numpy") for h in hess]

    def evaluate(a, ef, nf, t, tr, az, points):
        out = np.zeros((points.shape[0], 3, 3, 3))
        for comp, fn in enumerate(fns):
            for p in range(points.shape[0]):
                out[p, comp] = np.asarray(fn(a, ef, nf, t, tr, az, points[p, 0], points[p, 1]), dtype=float)
        return out

    return evaluate
