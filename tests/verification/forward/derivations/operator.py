"""SymPy derivations for the observation operator (design phase-03 section 8; test support only, no registry reads).

The LOS projection of an ENU displacement is re-derived from the Phase 01 D1 and D2 hand table:
``g = (-s sin(theta) cos(alpha), s sin(theta) sin(alpha), cos(theta))`` (ground to satellite, ``s = +1`` right looking)
and ``d_los = sigma (g . u)``. Special angles are evaluated exactly (``sp.pi / 6`` and ``sp.pi / 4`` give rational and
surd values), never from floating-point trigonometry. The uplift of a radially symmetric surface source (Mogi type) is
written with ``u_h = (r / d) u_u`` along the radial direction ``(cos(phi), sin(phi))``, so that
``d_los = sigma u_u (cos(theta) - s sin(theta) (r / d) cos(alpha + phi))``.
"""

import sympy as sp

theta, alpha, s, sigma = sp.symbols("theta alpha s sigma", real=True)
u_e, u_n, u_u = sp.symbols("u_e u_n u_u", real=True)
phi, ratio = sp.symbols("phi ratio", real=True)  # ratio = r / d, the horizontal-to-vertical ratio of the field

# Look-side and sign factors as exact integers, taken from the stated names (right: s = 1, toward: sigma = 1).
LOOK_SIDE_S = {"right": sp.Integer(1), "left": sp.Integer(-1)}
LOS_SIGN_SIGMA = {"toward_satellite": sp.Integer(1), "away_from_satellite": sp.Integer(-1)}


def g_vector() -> sp.Matrix:
    """Return the symbolic ground-to-satellite unit vector (D1)."""
    return sp.Matrix([-s * sp.sin(theta) * sp.cos(alpha), s * sp.sin(theta) * sp.sin(alpha), sp.cos(theta)])


def los_of(u: sp.Matrix) -> sp.Expr:
    """Return ``sigma g . u`` (D2) for an ENU vector expression."""
    return sigma * g_vector().dot(u)


def unit_norm() -> sp.Expr:
    """Return ``g . g`` simplified (equals 1 identically)."""
    g = g_vector()
    return sp.simplify(g.dot(g))


def exact_los(
    u: tuple[sp.Expr, sp.Expr, sp.Expr], inc: sp.Expr, head: sp.Expr, look_side: str, los_sign: str
) -> sp.Expr:
    """Return the exact LOS of ``u`` at special angles ``inc`` and ``head`` (sympy exact numbers)."""
    sub = {theta: inc, alpha: head, s: LOOK_SIDE_S[look_side], sigma: LOS_SIGN_SIGMA[los_sign]}
    return sp.simplify(los_of(sp.Matrix(u)).subs(sub))


def radial_field_los() -> sp.Expr:
    """Return ``d_los`` of ``u = u_u (ratio cos(phi), ratio sin(phi), 1)`` in closed form.

    The closed form ``sigma u_u (cos(theta) - s sin(theta) ratio cos(alpha + phi))`` is returned after the equality
    with the direct projection has been checked symbolically (``simplify`` of the difference is 0).
    """
    u = sp.Matrix([u_u * ratio * sp.cos(phi), u_u * ratio * sp.sin(phi), u_u])
    direct = los_of(u)
    closed = sigma * u_u * (sp.cos(theta) - s * sp.sin(theta) * ratio * sp.cos(alpha + phi))
    if sp.simplify(sp.expand_trig(direct - closed)) != 0:
        raise AssertionError("radial-field LOS closed form differs from the direct projection")
    return closed


def planar_tilt_los() -> sp.Expr:
    """Return the LOS of a vertical-only field ``u_u``: ``sigma cos(theta) u_u`` (the Phase 01 planar-tilt form)."""
    return sp.simplify(los_of(sp.Matrix([0, 0, u_u])))
