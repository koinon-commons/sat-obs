"""Okada (1985) surface displacement of a rectangular dislocation and of a point source (design phase-03 section 2.3).

Implemented from the paper only: Okada Y. (1985), Surface deformation due to shear and tensile faults in a half-space,
Bull. Seismol. Soc. Am. 75(4), 1135-1154. No other implementation was read.

Conventions (one documented place, ``_fault_frame``). The paper's frame is right handed with ``x`` along strike,
``y`` horizontal and perpendicular to strike (to the left of the strike direction), ``z`` up, medium in ``z <= 0``
(p. 1138, Fig. 1). Local ENU is ``(e, n, u)``, strike ``psi`` is the azimuth of ``x`` clockwise from north, so
``e_x = (sin psi, cos psi)`` and ``e_y = (-cos psi, sin psi)`` in ``(e, n)`` and ``u_enu = R u_paper``. The model
parameter ``d`` is the depth (positive down) of the fault edge at ``eta' = 0`` (p. 1143: the element at ``eta'``
lies at depth ``d - eta' sin(dip)``), the reference point ``(e_c, n_c)`` lies above the corner of that edge at
``xi' = 0``. ``U1, U2, U3`` are strike-slip, dip-slip and tensile components of the hanging-wall block relative to the
foot-wall block (p. 1138).

Notes
-----
Equation numbers are Okada (1985). Variable names follow the paper: ``xi, eta, q, R, X, ytilde, dtilde``, ``I1..I5``
(28)/(29), ``J1..J4`` (34)/(35), ``K1..K3`` (40)/(41), ``A_xi, A_eta`` (36). ``m_ = mu / (lambda + mu)`` and with the
Poisson ratio ``nu = lambda / (2 (lambda + mu))`` the identity ``mu / (lambda + mu) = 1 - lambda / (lambda + mu)`` gives
``m_ = 1 - 2 nu`` (SymPy check in ``tests/verification/forward/derivations/okada.py``).

- Point source: displacements (8)-(10) with ``I^0`` of (11), auxiliaries (12), strains and tilts (13)-(20).
- Finite source: Chinnery's substitution (24) of ``f(xi, eta)`` over the four corners
  ``(x, p), (x, p - W), (x - L, p), (x - L, p - W)`` with signs ``+ - - +`` (corner order of ``_CHINNERY_SIGNS``),
  ``p, q`` of (30), displacements (25)-(27), strains (31)-(33) with (34)-(36), tilts (37)-(39) with (40).
- ``cos(dip) = 0`` forms: I1, I3, I4, I5 of (29) (I2 keeps its (28) form), J1, J2 of (35), K1, K3 of (41), for
  ``sin(dip) = +1`` and ``-1`` alike. They are selected when ``|cos(dip)| < vertical_tol``; in that branch ``cos`` is
  replaced by an exact 0 and ``sin`` by its sign.
- Singularity rules (p. 1148): (i) ``q = 0``: the arctangent ``atan(xi eta / (q R))`` is set to 0 in (25)-(27);
  (ii) ``xi = 0``: ``I5 = 0`` in (28); (iii) ``R + eta = 0`` (occurs for ``sin(dip) < 0`` with ``xi = q = 0``): every
  term with ``R + eta`` in a denominator is set to 0 in (25)-(40) and ``ln(R + eta)`` becomes ``-ln(R - eta)`` in
  (28) and (29).
- NOT printed in the paper: any rule for ``R + xi = 0`` or ``R + dtilde = 0``, and for ``eta^2 + q^2 = 0`` in (31). The
  same "denominator exactly zero gives a zero term" substitution is applied there so that values and gradients stay
  finite (a finiteness convention, not a paper rule; no published cell involves it).

Gradients. ``okada_displacement_gradient`` and ``okada_point_displacement_gradient`` evaluate the paper's own strain
and tilt equations directly (route 1 of design 2.3), including (35) and (41). Differentiating the guarded value
branch is wrong at guarded points (the guards return constants), so the table gradients are never taken from
``jax.jacfwd`` of the guarded displacement.

All branches are ``jnp.where`` selections with finite unselected branches (double-where). No loops. Library code is
dtype-generic. No error terms included: deterministic prediction.
"""

# why: partially Unknown jax.numpy and equinox signatures (docs/decisions/tooling.md)
# pyright: reportUnknownMemberType=false
import math
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from satobs.core.interfaces import AbstractForwardModel, ModelMetadata
from satobs.forward.history import AbstractTimeHistory, ConstantHistory
from satobs.geometry import conventions

__all__ = [
    "OkadaRectangle",
    "fault_top_centre",
    "okada_displacement_gradient",
    "okada_point_displacement",
    "okada_point_displacement_gradient",
]

_TWO_PI = 2.0 * math.pi
_CHINNERY_SIGNS = (1.0, -1.0, -1.0, 1.0)

_PARAM_NAMES = ("e_c", "n_c", "d", "strike", "dip", "L", "W", "U1", "U2", "U3")

NON_SMOOTH_TRACE = "fault trace: top edge at the surface (d_top=0), displacement discontinuous across the trace"
NON_SMOOTH_EXTENSION = (
    "edge-extension lines: xi=0, eta=0 or q=0 with R+xi=0 or R+eta=0 (logarithm and arctangent guards)"
)
NON_SMOOTH_VERTICAL = "dip within vertical_tol of +-pi/2: cos(dip)=0 branch switch"
NON_SMOOTH_DOMAIN = (
    "d<=0, dip=0, |dip|>pi/2 or a rectangle edge at or above the free surface: outside the paper's domain"
)
NON_SMOOTH_CORNERS = "corners of the surface projection: logarithmic singularity of tensile and dip-slip terms"
NON_SMOOTH = (NON_SMOOTH_TRACE, NON_SMOOTH_EXTENSION, NON_SMOOTH_VERTICAL, NON_SMOOTH_DOMAIN, NON_SMOOTH_CORNERS)

_CONVENTIONS = {
    **conventions.standard_conventions(
        reference_point="n/a: ENU field, no LOS", reference_date="n/a: ENU field, no LOS"
    ),
    "frame": "east_north_up; components (e, n, u); metres; Okada paper frame (x strike, y left of strike, z up) "
    "mapped in okada._fault_frame",
    "los_vector": "n/a: ENU field, no LOS",
    "los_sign": "n/a: ENU field, no LOS",
    "look_side": "n/a: ENU field, no LOS",
    "incidence": "n/a: ENU field, no LOS",
    "heading": "n/a: ENU field, no LOS",
    "param_order": ", ".join(_PARAM_NAMES),
    "strength_params": "U1, U2, U3",
    "depth_sign": "positive down",
    "error_terms": "none: deterministic prediction",
}

_METADATA = ModelMetadata(
    key="forward.okada",
    name="Okada (1985) rectangular dislocation in an elastic half-space, surface displacement",
    references=("doi:10.1785/BSSA0750041135",),
    ad_modes=("jvp", "vjp", "hvp"),
    non_smooth=NON_SMOOTH,
    invariants=("forward_symmetry", "forward_superposition"),
    validity={"d": (0.0, float("inf")), "dip": (-math.pi / 2, math.pi / 2)},
    conventions=_CONVENTIONS,
)


# ----------------------------------------------------------------------------------------------- small helpers


def _inv(a: Any) -> Any:
    """Return ``1 / a``, exactly 0 where ``a == 0`` (the unselected branch divides by 1)."""
    zero = a == 0
    return jnp.where(zero, 0.0, 1.0 / jnp.where(zero, 1.0, a))


def _ln(a: Any) -> Any:
    """Return ``ln(a)`` for ``a > 0`` and 0 elsewhere (never evaluates the logarithm of a non-positive number)."""
    pos = a > 0
    return jnp.where(pos, jnp.log(jnp.where(pos, a, 1.0)), 0.0)


def _sqrt(a: Any) -> Any:
    """Return ``sqrt(a)`` for ``a > 0`` and 0 at ``a == 0`` with a finite derivative everywhere."""
    pos = a > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, a, 1.0)), 0.0)


def _m_of(poisson: Any) -> Any:
    """Return ``m_ = mu / (lambda + mu) = 1 - 2 nu`` (Lame constants eliminated through ``nu``)."""
    return 1.0 - 2.0 * poisson


def _fault_frame(strike: Any) -> tuple[Any, Any]:
    """Return ``(R, A)``: ``u_enu = R u_paper`` and ``(e, n) = A (x, y)`` (design section 1, the one conversion place).

    ``R`` is the 3x3 rotation, ``A = R[:2, :2]``. At strike 0 the paper's ``(x, y, z)`` is (north, west, up).
    """
    s, c = jnp.sin(strike), jnp.cos(strike)
    zero, one = jnp.zeros_like(s), jnp.ones_like(s)
    rot = jnp.stack([jnp.stack([s, -c, zero]), jnp.stack([c, s, zero]), jnp.stack([zero, zero, one])])
    return rot, rot[:2, :2]


def _trig(dip: Any, vertical_tol: float) -> tuple[Any, Any, Any]:
    """Return ``(sin, cos, vertical)``; in the vertical branch ``cos`` is an exact 0 and ``sin`` its exact sign."""
    c = jnp.cos(dip)
    s = jnp.sin(dip)
    vertical = jnp.abs(c) < vertical_tol
    sign = jnp.where(s < 0, -1.0, 1.0)
    return jnp.where(vertical, sign, s), jnp.where(vertical, 0.0, c), vertical


def _paper_coords(e_c: Any, n_c: Any, strike: Any, point_en: Any) -> tuple[Any, Any]:
    """Return the paper-frame horizontal coordinates ``(x, y)`` of ``point_en`` relative to the reference point."""
    _, a = _fault_frame(strike)
    xy = a.T @ (point_en - jnp.stack([e_c, n_c]))
    return xy[0], xy[1]


# ----------------------------------------------------------------------------------------------- finite source


def _corner_arguments(x: Any, y: Any, d: Any, s: Any, c: Any, length: Any, width: Any) -> tuple[Any, Any, Any, Any]:
    """Return ``(xi, eta, q, R)`` each of shape (4,) for the Chinnery corners (24) with ``p, q`` of (30)."""
    p = y * c + d * s
    q = y * s - d * c
    xi = jnp.stack([x, x, x - length, x - length])
    eta = jnp.stack([p, p - width, p, p - width])
    qq = jnp.broadcast_to(q, xi.shape)
    r = _sqrt(xi**2 + eta**2 + qq**2)
    return xi, eta, qq, r


def _aux(xi: Any, eta: Any, q: Any, r: Any, s: Any, c: Any, vertical: Any, m: Any) -> dict[str, Any]:
    """Return the shared auxiliaries and the I, J, K families of one corner, with all guards (see module notes)."""
    yt = eta * c + q * s  # (30)
    dt = eta * s - q * c
    x_ = _sqrt(xi**2 + q**2)  # X of (30)
    inv_r = _inv(r)
    inv_reta = _inv(r + eta)  # rule (iii): zero where R + eta = 0
    inv_rxi = _inv(r + xi)
    inv_rd = _inv(r + dt)
    z_eta = (r + eta) == 0
    r_minus = jnp.where(z_eta, r - eta, 1.0)
    ln_reta = jnp.where(z_eta, -_ln(r_minus), _ln(r + eta))  # rule (iii): ln(R+eta) -> -ln(R-eta)

    # cos != 0 forms (28) and (34), (40) evaluated on a safe dip so the unselected branch is finite.
    c_nv = jnp.where(vertical, 1.0, c)
    s_nv = jnp.where(vertical, 0.0, s)
    inv_c = 1.0 / c_nv
    yt_n = eta * c_nv + q * s_nv
    dt_n = eta * s_nv - q * c_nv
    inv_rd_n = _inv(r + dt_n)
    ln_rd_n = _ln(r + dt_n)
    xi_zero = xi == 0
    xi_safe = jnp.where(xi_zero, 1.0, xi)
    denom = xi_safe * (r + x_) * c_nv
    arg = (eta * (x_ + q * c_nv) + x_ * (r + x_) * s_nv) / jnp.where(denom == 0, 1.0, denom)
    i5_n = jnp.where(xi_zero, 0.0, 2.0 * m * inv_c * jnp.arctan(arg))  # rule (ii)
    i4_n = m * inv_c * (ln_rd_n - s_nv * ln_reta)
    i3_n = m * (inv_c * yt_n * inv_rd_n - ln_reta) + s_nv * inv_c * i4_n
    i2_n = m * (-ln_reta) - i3_n
    i1_n = m * (-inv_c * xi * inv_rd_n) - s_nv * inv_c * i5_n
    k3_n = m * inv_c * (q * inv_reta * inv_r - yt_n * inv_rd_n * inv_r)
    k1_n = m * xi * inv_c * (inv_rd_n * inv_r - s_nv * inv_reta * inv_r)
    j1_n = m * inv_c * (xi**2 * inv_rd_n**2 * inv_r - inv_rd_n) - s_nv * inv_c * k3_n
    j2_n = m * inv_c * (xi * yt_n * inv_rd_n**2 * inv_r) - s_nv * inv_c * k1_n

    # cos = 0 forms (29), (35), (41); here s = +-1 and c = 0 exactly.
    i1_v = -0.5 * m * xi * q * inv_rd**2
    i3_v = 0.5 * m * (eta * inv_rd + yt * q * inv_rd**2 - ln_reta)
    i4_v = -m * q * inv_rd
    i5_v = -m * xi * s * inv_rd
    i2_v = m * (-ln_reta) - i3_v
    j1_v = 0.5 * m * q * inv_rd**2 * (2.0 * xi**2 * inv_rd * inv_r - 1.0)
    j2_v = 0.5 * m * xi * s * inv_rd**2 * (2.0 * q**2 * inv_rd * inv_r - 1.0)
    k1_v = m * xi * q * inv_r * inv_rd**2
    k3_v = m * s * inv_rd * (xi**2 * inv_rd * inv_r - 1.0)

    def pick(v: Any, nv: Any) -> Any:
        return jnp.where(vertical, v, nv)

    i1, i2, i3, i4, i5 = pick(i1_v, i1_n), pick(i2_v, i2_n), pick(i3_v, i3_n), pick(i4_v, i4_n), pick(i5_v, i5_n)
    j1, j2 = pick(j1_v, j1_n), pick(j2_v, j2_n)
    k1, k3 = pick(k1_v, k1_n), pick(k3_v, k3_n)
    j3 = m * (-xi * inv_reta * inv_r) - j2  # (34)
    j4 = m * (-c * inv_r - q * s * inv_reta * inv_r) - j1
    k2 = m * (-s * inv_r + q * c * inv_reta * inv_r) - k3  # (40)
    return {
        "yt": yt, "dt": dt, "inv_r": inv_r, "inv_reta": inv_reta, "inv_rxi": inv_rxi, "inv_rd": inv_rd,
        "I1": i1, "I2": i2, "I3": i3, "I4": i4, "I5": i5,
        "J1": j1, "J2": j2, "J3": j3, "J4": j4, "K1": k1, "K2": k2, "K3": k3,
    }  # fmt: skip


def _atan_term(xi: Any, eta: Any, q: Any, r: Any) -> Any:
    """Return ``atan(xi eta / (q R))`` with rule (i): exactly 0 where ``q = 0``."""
    q_zero = q == 0
    den = jnp.where(q_zero, 1.0, q) * jnp.where(r == 0, 1.0, r)
    return jnp.where(q_zero, 0.0, jnp.arctan(xi * eta / den))


def _brackets(xi: Any, eta: Any, q: Any, r: Any, s: Any, c: Any, vertical: Any, m: Any) -> Any:
    """Return the per-corner displacement brackets of (25)-(27), shape (3 slip, 3 component) for scalar corners."""
    a = _aux(xi, eta, q, r, s, c, vertical, m)
    yt, dt, inv_r, inv_reta, inv_rxi = a["yt"], a["dt"], a["inv_r"], a["inv_reta"], a["inv_rxi"]
    at = _atan_term(xi, eta, q, r)
    xq = xi * q * inv_reta * inv_r
    strike = jnp.stack(
        [
            xq + at + a["I1"] * s,
            yt * q * inv_reta * inv_r + q * c * inv_reta + a["I2"] * s,
            dt * q * inv_reta * inv_r + q * s * inv_reta + a["I4"] * s,
        ]
    )
    dip = jnp.stack(
        [
            q * inv_r - a["I3"] * s * c,
            yt * q * inv_rxi * inv_r + c * at - a["I1"] * s * c,
            dt * q * inv_rxi * inv_r + s * at - a["I5"] * s * c,
        ]
    )
    tens = jnp.stack(
        [
            q**2 * inv_reta * inv_r - a["I3"] * s**2,
            -dt * q * inv_rxi * inv_r - s * (xq - at) - a["I1"] * s**2,
            yt * q * inv_rxi * inv_r + c * (xq - at) - a["I5"] * s**2,
        ]
    )
    return jnp.stack([strike, dip, tens])


def _grad_brackets(xi: Any, eta: Any, q: Any, r: Any, s: Any, c: Any, vertical: Any, m: Any) -> Any:
    """Return the per-corner strain and tilt brackets (31)-(33), (37)-(39): shape (3 slip, 3 component, 2 (x, y))."""
    a = _aux(xi, eta, q, r, s, c, vertical, m)
    yt, dt, inv_r, inv_reta, inv_rxi = a["yt"], a["dt"], a["inv_r"], a["inv_reta"], a["inv_rxi"]
    j1, j2, j3, j4, k1, k2, k3 = a["J1"], a["J2"], a["J3"], a["J4"], a["K1"], a["K2"], a["K3"]
    r3 = inv_r**3
    a_xi = (2.0 * r + xi) * r3 * inv_rxi**2  # (36)
    a_eta = (2.0 * r + eta) * r3 * inv_reta**2
    s2c = 2.0 * s * c  # sin(2 dip)
    ecq = eta**2 + q**2
    xi3 = xi**3 * dt * r3 * _inv(ecq)
    # strike-slip (31), (37)
    st = jnp.stack(
        [
            jnp.stack(
                [
                    xi**2 * q * a_eta - j1 * s,
                    xi3 - (xi**3 * a_eta + j2) * s,
                ]
            ),
            jnp.stack(
                [
                    xi * q * r3 * c + (xi * q**2 * a_eta - j2) * s,
                    yt * q * r3 * c
                    + (q**3 * a_eta * s - 2.0 * q * s * inv_reta * inv_r - (xi**2 + eta**2) * r3 * c - j4) * s,
                ]
            ),
            jnp.stack(
                [
                    -xi * q**2 * a_eta * c + (xi * q * r3 - k1) * s,
                    dt * q * r3 * c + (xi**2 * q * a_eta * c - s * inv_r + yt * q * r3 - k2) * s,
                ]
            ),
        ]
    )
    # dip-slip (32), (38)
    dp = jnp.stack(
        [
            jnp.stack(
                [
                    xi * q * r3 + j3 * s * c,
                    yt * q * r3 - s * inv_r + j1 * s * c,
                ]
            ),
            jnp.stack(
                [
                    yt * q * r3 + q * c * inv_reta * inv_r + j1 * s * c,
                    yt**2 * q * a_xi - (2.0 * yt * inv_rxi * inv_r + xi * c * inv_reta * inv_r) * s + j2 * s * c,
                ]
            ),
            jnp.stack(
                [
                    dt * q * r3 + q * s * inv_reta * inv_r + k3 * s * c,
                    yt * dt * q * a_xi - (2.0 * dt * inv_rxi * inv_r + xi * s * inv_reta * inv_r) * s + k1 * s * c,
                ]
            ),
        ]
    )
    # tensile (33), (39); the printed prefactor is -U3/(2 pi), kept here as an overall minus sign
    tn = -jnp.stack(
        [
            jnp.stack(
                [
                    xi * q**2 * a_eta + j3 * s**2,
                    -dt * q * r3 - xi**2 * q * a_eta * s + j1 * s**2,
                ]
            ),
            jnp.stack(
                [
                    q**2 * r3 * c + q**3 * a_eta * s + j1 * s**2,
                    (yt * c - dt * s) * q**2 * a_xi - q * s2c * inv_rxi * inv_r - (xi * q**2 * a_eta - j2) * s**2,
                ]
            ),
            jnp.stack(
                [
                    q**2 * r3 * s - q**3 * a_eta * c + k3 * s**2,
                    (yt * s + dt * c) * q**2 * a_xi
                    + xi * q**2 * a_eta * s * c
                    - (2.0 * q * inv_rxi * inv_r - k1) * s**2,
                ]
            ),
        ]
    )
    return jnp.stack([st, dp, tn])


_SLIP_SIGN = (-1.0, -1.0, 1.0)  # prefactors of (25)-(27), (8)-(10), (13)-(19) point: -U1, -U2, +U3 over 2 pi


def _chinnery_arguments(
    params: Float[Array, " param"], point_en: Float[Array, " 2"], vertical_tol: float
) -> tuple[Any, Any, Any, Any]:
    """Return ``(xi, eta, q, R)``, each of shape (4,), at the four Chinnery corners for one point.

    ``params = (e_c, n_c, d, strike, dip, L, W, U1, U2, U3)``; ``point_en`` is the (east, north) point.
    """
    e_c, n_c, d, strike, dip, length, width = (params[i] for i in range(7))
    s, c, _ = _trig(dip, vertical_tol)
    x, y = _paper_coords(e_c, n_c, strike, point_en)
    return _corner_arguments(x, y, d, s, c, length, width)


def _chinnery_terms(
    params: Float[Array, " param"], point_en: Float[Array, " 2"], *, poisson: Any, vertical_tol: float
) -> Float[Array, "corner 3"]:
    """Return the four signed corner contributions to the paper-frame displacement ``(u_x, u_y, u_z)``.

    Their sum over axis 0 is the finite-source displacement of (24)-(27). Row ``k`` carries ``+-1`` from (24) and the
    prefactors ``-U1, -U2, +U3`` over ``2 pi``.
    """
    dip = params[4]
    u = params[7:10]
    s, c, vertical = _trig(dip, vertical_tol)
    xi, eta, q, r = _chinnery_arguments(params, point_en, vertical_tol)
    m = _m_of(poisson)
    rows = []
    for k in range(4):
        br = _brackets(xi[k], eta[k], q[k], r[k], s, c, vertical, m)  # (slip, component)
        rows.append(
            _CHINNERY_SIGNS[k] * jnp.einsum("k,kc->c", jnp.asarray(_SLIP_SIGN, dtype=u.dtype) * u / _TWO_PI, br)
        )
    return jnp.stack(rows)


def _chinnery_gradient_terms(
    params: Float[Array, " param"], point_en: Float[Array, " 2"], *, poisson: Any, vertical_tol: float
) -> Float[Array, "corner 3 2"]:
    """Return the four signed corner contributions to the paper-frame gradient ``du_i / dx_j`` ((31)-(41))."""
    dip = params[4]
    u = params[7:10]
    s, c, vertical = _trig(dip, vertical_tol)
    xi, eta, q, r = _chinnery_arguments(params, point_en, vertical_tol)
    m = _m_of(poisson)
    rows = []
    for k in range(4):
        br = _grad_brackets(xi[k], eta[k], q[k], r[k], s, c, vertical, m)  # (slip, component, 2)
        rows.append(_CHINNERY_SIGNS[k] * jnp.einsum("k,kcj->cj", u / _TWO_PI, br))
    return jnp.stack(rows)


def _okada_paper_displacement(
    params: Float[Array, " param"], point_en: Float[Array, " 2"], *, poisson: Any, vertical_tol: float
) -> Float[Array, " 3"]:
    return jnp.sum(_chinnery_terms(params, point_en, poisson=poisson, vertical_tol=vertical_tol), axis=0)


def okada_displacement_gradient(
    params: Float[Array, " param"],
    points: Float[Array, "point 3"],
    *,
    poisson: Float[Array, ""],
    vertical_tol: float,
) -> Float[Array, "point 3 2"]:
    """Return the paper-frame gradient ``du_i / dx_j`` (i in x, y, z; j in x, y) of the finite source, per point.

    Direct evaluation of Okada's strain and tilt equations (31)-(41) with the Chinnery sum (24), the ``cos(dip) = 0``
    forms (35) and (41) and the singularity rules of p. 1148. Units: displacement per length (per unit slip times
    the slip of ``params``). No finite differences and no automatic differentiation of the guarded value branch.
    """

    def one(pt: Any) -> Any:
        return jnp.sum(_chinnery_gradient_terms(params, pt[:2], poisson=poisson, vertical_tol=vertical_tol), axis=0)

    return jax.vmap(one)(points)


def okada_paper_displacement(
    params: Float[Array, " param"],
    points: Float[Array, "point 3"],
    *,
    poisson: Float[Array, ""],
    vertical_tol: float,
) -> Float[Array, "point 3"]:
    """Return the finite-source displacement in the paper frame ``(u_x, u_y, u_z)`` (strike 0: north, west, up)."""
    return jax.vmap(lambda pt: _okada_paper_displacement(params, pt[:2], poisson=poisson, vertical_tol=vertical_tol))(
        points
    )


# ----------------------------------------------------------------------------------------------- point source


def _point_terms(x: Any, y: Any, d: Any, s: Any, c: Any, m: Any) -> tuple[Any, Any]:
    """Return per-slip point-source brackets: displacements (8)-(10) of shape (3, 3) and gradients (13)-(19)."""
    p = y * c + d * s  # (12)
    q = y * s - d * c
    r = _sqrt(x**2 + y**2 + d**2)
    inv_r = _inv(r)
    r2, r3, r5, r7 = inv_r**2, inv_r**3, inv_r**5, inv_r**7
    inv_rd = _inv(r + d)
    # (11)
    i1 = m * y * (inv_r * inv_rd**2 - x**2 * (3.0 * r + d) * r3 * inv_rd**3)
    i2 = m * x * (inv_r * inv_rd**2 - y**2 * (3.0 * r + d) * r3 * inv_rd**3)
    i3 = m * x * r3 - i2
    i4 = m * (-x * y * (2.0 * r + d) * r3 * inv_rd**2)
    i5 = m * (inv_r * inv_rd - x**2 * (2.0 * r + d) * r3 * inv_rd**2)
    sc = s * c
    disp = jnp.stack(
        [
            jnp.stack(
                [
                    3.0 * x**2 * q * r5 + i1 * s,
                    3.0 * x * y * q * r5 + i2 * s,
                    3.0 * x * d * q * r5 + i4 * s,
                ]
            ),
            jnp.stack(
                [
                    3.0 * x * p * q * r5 - i3 * sc,
                    3.0 * y * p * q * r5 - i1 * sc,
                    3.0 * d * p * q * r5 - i5 * sc,
                ]
            ),
            jnp.stack(
                [
                    3.0 * x * q**2 * r5 - i3 * s**2,
                    3.0 * y * q**2 * r5 - i1 * s**2,
                    3.0 * d * q**2 * r5 - i5 * s**2,
                ]
            ),
        ]
    )
    # (16), (20)
    rd2 = inv_rd**2
    big = 5.0 * r**2 + 4.0 * r * d + d**2
    j1 = m * (-3.0 * x * y * (3.0 * r + d) * r3 * inv_rd**3 + 3.0 * x**3 * y * big * r5 * inv_rd**4)
    j2 = m * (r3 - 3.0 * inv_r * rd2 + 3.0 * x**2 * y**2 * big * r5 * inv_rd**4)
    j3 = m * (r3 - 3.0 * x**2 * r5) - j2
    j4 = m * (-3.0 * x * y * r5) - j1
    bk = 8.0 * r**2 + 9.0 * r * d + 3.0 * d**2
    k1 = -m * y * ((2.0 * r + d) * r3 * rd2 - x**2 * bk * r5 * inv_rd**3)
    k2 = -m * x * ((2.0 * r + d) * r3 * rd2 - y**2 * bk * r5 * inv_rd**3)
    k3 = -m * (3.0 * x * d * r5) - k2
    sv = p * s + q * c
    grad = jnp.stack(
        [
            jnp.stack(  # (13), (17): strike
                [
                    jnp.stack(
                        [
                            3.0 * x * q * r5 * (2.0 - 5.0 * x**2 * r2) + j1 * s,
                            -15.0 * x**2 * y * q * r7 + (3.0 * x**2 * r5 + j2) * s,
                        ]
                    ),
                    jnp.stack(
                        [
                            3.0 * y * q * r5 * (1.0 - 5.0 * x**2 * r2) + j2 * s,
                            3.0 * x * q * r5 * (1.0 - 5.0 * y**2 * r2) + (3.0 * x * y * r5 + j4) * s,
                        ]
                    ),
                    jnp.stack(
                        [
                            3.0 * d * q * r5 * (1.0 - 5.0 * x**2 * r2) + k1 * s,
                            -15.0 * x * y * d * q * r7 + (3.0 * x * d * r5 + k2) * s,
                        ]
                    ),
                ]
            ),
            jnp.stack(  # (14), (18): dip
                [
                    jnp.stack(
                        [
                            3.0 * p * q * r5 * (1.0 - 5.0 * x**2 * r2) - j3 * sc,
                            3.0 * x * r5 * (sv - 5.0 * y * p * q * r2) - j1 * sc,
                        ]
                    ),
                    jnp.stack(
                        [
                            -15.0 * x * y * p * q * r7 - j1 * sc,
                            3.0 * p * q * r5 * (1.0 - 5.0 * y**2 * r2) + 3.0 * y * sv * r5 - j2 * sc,
                        ]
                    ),
                    jnp.stack(
                        [
                            -15.0 * x * d * p * q * r7 - k3 * sc,
                            3.0 * d * r5 * (sv - 5.0 * y * p * q * r2) - k1 * sc,
                        ]
                    ),
                ]
            ),
            jnp.stack(  # (15), (19): tensile
                [
                    jnp.stack(
                        [
                            3.0 * q**2 * r5 * (1.0 - 5.0 * x**2 * r2) - j3 * s**2,
                            3.0 * x * q * r5 * (2.0 * s - 5.0 * y * q * r2) - j1 * s**2,
                        ]
                    ),
                    jnp.stack(
                        [
                            -15.0 * x * y * q**2 * r7 - j1 * s**2,
                            3.0 * q * r5 * (q + 2.0 * y * s - 5.0 * y**2 * q * r2) - j2 * s**2,
                        ]
                    ),
                    jnp.stack(
                        [
                            -15.0 * x * d * q**2 * r7 - k3 * s**2,
                            3.0 * d * q * r5 * (2.0 * s - 5.0 * y * q * r2) - k1 * s**2,
                        ]
                    ),
                ]
            ),
        ]
    )
    return disp, grad


def _point_one(params: Any, point_en: Any, poisson: Any, vertical_tol: float) -> tuple[Any, Any]:
    e_c, n_c, d, strike, dip = (params[i] for i in range(5))
    u = params[5:8]
    s, c, _ = _trig(dip, vertical_tol)
    x, y = _paper_coords(e_c, n_c, strike, point_en)
    disp, grad = _point_terms(x, y, d, s, c, _m_of(poisson))
    w = jnp.asarray(_SLIP_SIGN, dtype=u.dtype) * u / _TWO_PI
    return jnp.einsum("k,kc->c", w, disp), jnp.einsum("k,kcj->cj", w, grad)


def okada_point_displacement(
    params: Float[Array, " param"],
    points: Float[Array, "point 3"],
    *,
    poisson: Float[Array, ""],
    vertical_tol: float,
) -> Float[Array, "point 3"]:
    """Return the point-source surface displacement in ENU, equations (8)-(12).

    ``params = (e_c, n_c, d, strike, dip, U1, U2, U3)``; the strengths are potencies per unit stress drop
    (``U * DeltaSigma``), so no ``L`` and ``W`` enter. The output is ENU through ``_fault_frame``.
    """
    rot, _ = _fault_frame(params[3])
    paper = jax.vmap(lambda pt: _point_one(params, pt[:2], poisson, vertical_tol)[0])(points)
    return paper @ rot.T


def okada_point_displacement_gradient(
    params: Float[Array, " param"],
    points: Float[Array, "point 3"],
    *,
    poisson: Float[Array, ""],
    vertical_tol: float,
) -> Float[Array, "point 3 2"]:
    """Return the paper-frame gradient ``du_i / dx_j`` of the point source from equations (13)-(20)."""
    return jax.vmap(lambda pt: _point_one(params, pt[:2], poisson, vertical_tol)[1])(points)


# ----------------------------------------------------------------------------------------------- helpers, model


def fault_top_centre(e: Any, n: Any, d_top: Any, strike: Any, dip: Any, length: Any, width: Any) -> Float[Array, " 7"]:
    """Convert a top-centre description to ``(e_c, n_c, d, strike, dip, L, W)`` of the paper's reference corner.

    The top edge (``eta' = W``) lies at depth ``d_top = d - W sin(dip)`` and its midpoint is at paper coordinates
    ``(L / 2, W cos(dip))`` from the reference corner (p. 1143 substitution), mapped to ENU by ``_fault_frame``.
    """
    d = d_top + width * jnp.sin(dip)
    _, a = _fault_frame(strike)
    off = a @ jnp.stack([length / 2.0, width * jnp.cos(dip)])
    return jnp.stack([e - off[0], n - off[1], d, strike, dip, length, width])


class OkadaRectangle(AbstractForwardModel):
    """Rectangular dislocation in a uniform elastic half-space (Okada 1985); surface ENU displacement in metres.

    ``params = (e_c, n_c, d, strike, dip, L, W, U1, U2, U3)``; see the module notes for conventions. The Poisson
    ratio is an explicit argument. ``vertical_tol`` is a measured design parameter: ``|cos(dip)|`` below it selects the
    ``cos(dip) = 0`` forms. No error terms included: deterministic prediction.
    """

    poisson: Float[Array, ""]
    vertical_tol: float = eqx.field(static=True)
    history: AbstractTimeHistory = ConstantHistory()
    param_names: tuple[str, ...] = eqx.field(static=True, default=_PARAM_NAMES)

    metadata: ClassVar[ModelMetadata] = _METADATA  # pyright: ignore[reportIncompatibleVariableOverride]

    def displacement(
        self, params: Float[Array, " param"], points: Float[Array, "point 3"], times: Float[Array, " time"]
    ) -> Float[Array, "time point 3"]:
        """Return ``history(t) * u_static`` in ENU, shape (time, point, 3); the free surface is ``h = 0``."""
        paper = okada_paper_displacement(params, points, poisson=self.poisson, vertical_tol=self.vertical_tol)
        rot, _ = _fault_frame(params[3])
        static = paper @ rot.T
        factor = self.history(times)
        return factor[:, None, None] * static[None, :, :]
