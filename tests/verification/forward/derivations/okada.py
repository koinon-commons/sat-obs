"""SymPy derivations for the Okada worker (design phase-03 sections 2.3, 5 and 8; test support, no registry reads).

Contents: the Poisson ratio from ``lambda = mu`` (never typed), the identity ``mu / (lambda + mu) = 1 - 2 nu`` used by
the model, the rotation convention D-Rot, and the sign tables D-Rev, D-Sym1 and D-Sym2 of design section 5, computed
from the source description ``b = U1 t + U2 a + U3 n`` and the reflected frames (never read from the model).

Notation. ``t`` strike unit vector, ``a`` down-dip unit vector, ``n`` unit normal toward the hanging wall, in the
paper frame ``(x, y, z)`` (x along strike, y left of strike, z up). For dip ``delta`` the fault rises toward ``+y``
from the reference edge, so ``t = (1, 0, 0)``, ``a = (0, -cos delta, -sin delta)`` and
``n = (0, -sin delta, cos delta)`` (the hanging wall lies on the side toward which the fault dips; Okada 1985 p. 1138).
"""

import sympy as sp

__all__ = ["frame_vectors", "poisson_from_lambda_mu", "rot", "rot_maps_azimuth", "sign_tables"]


def poisson_from_lambda_mu() -> tuple[sp.Rational, sp.Expr]:
    """Return ``(nu, residual)``: ``nu = lambda / (2 (lambda + mu))`` at ``lambda = mu`` and the identity residual.

    The residual is ``mu / (lambda + mu) - (1 - 2 nu)`` simplified for general ``lambda, mu`` (zero).
    """
    lam, mu = sp.symbols("lambda mu", positive=True)
    nu = lam / (2 * (lam + mu))
    residual = sp.simplify(mu / (lam + mu) - (1 - 2 * nu))
    return sp.nsimplify(nu.subs(lam, mu)), residual


def rot(beta: sp.Expr) -> sp.Matrix:
    """Return the counter-clockwise rotation by ``beta`` of (e, n) vectors."""
    return sp.Matrix([[sp.cos(beta), -sp.sin(beta)], [sp.sin(beta), sp.cos(beta)]])


def rot_maps_azimuth() -> sp.Expr:
    """Return the residual of D-Rot: ``Rot(beta) (sin psi, cos psi) = (sin(psi - beta), cos(psi - beta))`` (zero)."""
    psi, beta = sp.symbols("psi beta", real=True)
    lhs = rot(beta) * sp.Matrix([sp.sin(psi), sp.cos(psi)])
    rhs = sp.Matrix([sp.sin(psi - beta), sp.cos(psi - beta)])
    return sp.simplify(sp.expand_trig(lhs - rhs).applyfunc(sp.simplify))


def frame_vectors(dip: sp.Expr) -> tuple[sp.Matrix, sp.Matrix, sp.Matrix]:
    """Return ``(t, a, n)`` in the paper frame for ``dip`` (see module notes)."""
    t = sp.Matrix([1, 0, 0])
    a = sp.Matrix([0, -sp.cos(dip), -sp.sin(dip)])
    n = sp.Matrix([0, -sp.sin(dip), sp.cos(dip)])
    return t, a, n


def _coords(vec: sp.Matrix, basis: tuple[sp.Matrix, sp.Matrix, sp.Matrix]) -> tuple[int, int, int]:
    """Return the integer coordinates of ``vec`` in the orthonormal ``basis``."""
    return tuple(int(sp.simplify(vec.dot(b))) for b in basis)  # type: ignore[return-value]  # why: sympy Integer coerces to int


def sign_tables() -> dict[str, dict[str, tuple[int, ...]]]:
    """Return the derived sign tables for the vertical fault (``dip = pi/2``).

    Keys: ``"rev"`` (D-Rev): ``F(psi + pi; U1', U2', U3') = F(psi; U1, U2, U3)`` with ``U' = rev["U"] * U``;
    ``"sym1"`` (D-Sym1): ``u(M x; U) = M u(x; U')`` with ``M = diag(m)``, ``U' = U * sym1["U"]``, ``m = sym1["M"]`` in
    the paper frame; ``"sym2"`` (D-Sym2) likewise with the reflection through the plane ``x = L / 2``.
    The field depends on ``b = U1 t + U2 a + U3 n`` and the plane only: relabelling the hanging wall maps
    ``(b, n) -> (-b, -n)`` and leaves the field unchanged.
    """
    dip = sp.pi / 2
    t, a, n = frame_vectors(dip)
    basis = (t, a, n)
    out: dict[str, dict[str, tuple[int, ...]]] = {}

    # D-Rev: rotation by pi about z maps t -> -t, a -> a, n -> -n; the described plane is the same, the old
    # hanging wall is now the foot wall, so b' = -b.
    tr, ar, nr = -t, a, -n
    # U1' tr + U2' ar + U3' nr = -(U1 t + U2 a + U3 n): U'_k is coordinate k of -basis[k] in the reversed frame
    out["rev"] = {"U": tuple(_coords(-basis[k], (tr, ar, nr))[k] for k in range(3))}

    for name, m_diag in (("sym1", (1, -1, 1)), ("sym2", (-1, 1, 1))):
        m = sp.diag(*m_diag)
        # image of the plane: M n = +-n decides whether the image source needs the hanging-wall relabelling
        sgn = int(sp.simplify(n.dot(m * n)))
        if sgn not in (-1, 1) or sp.simplify(m * n - sgn * n) != sp.zeros(3, 1):
            raise ValueError(f"{name}: the reflection does not map the fault plane onto itself")
        table = tuple(sgn * _coords(m * basis[k], basis)[k] for k in range(3))
        out[name] = {"U": table, "M": m_diag}
    return out
