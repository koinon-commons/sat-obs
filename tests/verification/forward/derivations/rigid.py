"""SymPy derivations for the rigid-footprint model (design phase-03 2.6, D-Rigid; test support only, no registry reads).

``u = t + om x (r - centre)`` is derived symbolically, the vertical-component plane is differentiated to read off
settlement and tilt slopes, and the covariance of the pure-``om_u`` field under a rotation about the vertical axis is
shown to vanish identically. The numeric evaluator is a lambdified SymPy expression, independent of the model code.
"""

import numpy as np
import sympy as sp

t_e, t_n, t_u, om_e, om_n, om_u = sp.symbols("t_e t_n t_u om_e om_n om_u", real=True)
e, n, h, e_c, n_c, h_c = sp.symbols("e n h e_c n_c h_c", real=True)
beta = sp.symbols("beta", real=True)

PARAMS = (t_e, t_n, t_u, om_e, om_n, om_u)
POINT = (e, n, h)
CENTRE = (e_c, n_c, h_c)


def rigid_field() -> sp.Matrix:
    """Return ``t + om x (r - centre)`` as a 3-vector expression (cross product, not the printed components)."""
    r = sp.Matrix(POINT) - sp.Matrix(CENTRE)
    return sp.Matrix([t_e, t_n, t_u]) + sp.Matrix([om_e, om_n, om_u]).cross(r)


def printed_components() -> sp.Matrix:
    """Return the three components exactly as printed in design 2.6, for a symbolic equality check."""
    return sp.Matrix(
        [
            t_e + om_n * (h - h_c) - om_u * (n - n_c),
            t_n + om_u * (e - e_c) - om_e * (h - h_c),
            t_u + om_e * (n - n_c) - om_n * (e - e_c),
        ]
    )


def vertical_plane() -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """Return ``(u_u at the centre, du_u/de, du_u/dn)`` of the vertical component, derived by differentiation."""
    uu = rigid_field()[2]
    at_centre = uu.subs({e: e_c, n: n_c})
    return sp.simplify(at_centre), sp.simplify(sp.diff(uu, e)), sp.simplify(sp.diff(uu, n))


def hessian_wrt_params() -> sp.Matrix:
    """Return the Hessian of every component of the field with respect to the six parameters, stacked (zero: linear)."""
    f = rigid_field()
    return sp.Matrix.vstack(*[sp.hessian(f[i], PARAMS) for i in range(3)])


def height_independence_of_vertical() -> sp.Expr:
    """Return ``d u_u / d h``, which is zero: the vertical component does not depend on the height coordinate."""
    return sp.simplify(sp.diff(rigid_field()[2], h))


def rotation_covariance_residual() -> sp.Matrix:
    """Return ``u'(Rot(beta) r) - Rot(beta) u(r)`` for pure om_u about a rotated centre; simplifies to zero.

    ``Rot(beta)`` is the counter-clockwise rotation of (e, n) vectors; points and centre rotate together about the
    origin, the translation is zero and ``om_u`` is unchanged (a rotation about the vertical axis).
    """
    rot = sp.Matrix([[sp.cos(beta), -sp.sin(beta)], [sp.sin(beta), sp.cos(beta)]])
    centre = sp.Matrix([e_c, n_c])
    point = sp.Matrix([e, n])
    zero = {t_e: 0, t_n: 0, t_u: 0, om_e: 0, om_n: 0}
    f = rigid_field().subs(zero)
    base = sp.Matrix([f[0], f[1]])
    new_point, new_centre = rot * point, rot * centre
    moved = (
        rigid_field()
        .subs(zero)
        .subs({e: new_point[0], n: new_point[1], e_c: new_centre[0], n_c: new_centre[1]}, simultaneous=True)
    )
    return sp.simplify(sp.Matrix([moved[0], moved[1]]) - rot * base)


def numeric_field():
    """Return a numpy-evaluating ``f(t, om, centre, points) -> (point, 3)`` lambdified from ``rigid_field``."""
    fn = sp.lambdify((*PARAMS, *CENTRE, *POINT), list(rigid_field()), modules="numpy")

    def evaluate(t, om, centre, points):
        cols = fn(*t, *om, *centre, points[:, 0], points[:, 1], points[:, 2])
        return np.stack([np.broadcast_to(c, points[:, 0].shape) for c in cols], axis=-1)

    return evaluate
