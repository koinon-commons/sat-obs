"""One-dimensional Terzaghi consolidation settlement under a footprint (design phase-03 section 2.4).

Frame: local east-north-up (ENU), metres. The vertical component is ``u_u = -s(t)`` on the footprint (settlement is
downward, negative up) and 0 elsewhere; the horizontal components are exactly 0. Times are float days since
1970-01-01T00:00:00Z. ``params = (s_inf, c_v, H_dr)``: final settlement of the compressible layer (m), coefficient of
consolidation (m^2/day) and drainage path length (m: thickness for single drainage, half thickness for double
drainage). No material parameter is typed here; all three are arguments.

Equations (derived with SymPy in ``tests/verification/forward/derivations/settlement.py``; source Terzaghi,
Theoretical Soil Mechanics, 1943, Art. 99 eq 99(8), Art. 101 eqs 101(2a-d), 101(3a,b), Art. 102 eq 102(7)):
the excess pore pressure ``p_w(z, t)`` solves ``dp_w/dt = c_v d2p_w/dz2`` with ``z`` measured from the drained
surface, ``p_w(0, t) = 0``, ``dp_w/dz(H_dr, t) = 0``, ``p_w(z, 0) = p_0``. Separation of variables gives
``sin(M_m z / H_dr)`` with ``M_m = pi (2m + 1) / 2``, Fourier coefficient ``2 p_0 / M_m`` and depth average
``2 p_0 / M_m^2`` per mode, so the average degree of consolidation is

    U(T_v) = 1 - sum_{m=0}^{N-1} (2 / M_m^2) exp(-M_m^2 T_v),   T_v = c_v (t - t0) / H_dr^2,   s(t) = s_inf U(T_v).

Truncation and validity (no hidden tolerances). For ``T_v > 0`` the terms decrease in ``m`` and the ratio of
consecutive terms for ``m >= N`` is bounded by ``exp(-(M_{N+1}^2 - M_N^2) T_v)``, so

    tail(N, T_v) <= (2 / M_N^2) exp(-M_N^2 T_v) / (1 - exp(-(M_{N+1}^2 - M_N^2) T_v)).

``n_terms = N`` is the INPUT (a declared design choice, ``N_TERMS``) and ``EPS_TRUNC`` is a declared design choice
(the double-precision scale); ``T_V_MIN`` is DERIVED: the root in ``T_v`` of ``bound(N, T_v) = EPS_TRUNC``
(``t_v_min``, bisection on the logarithm of the bound). The validity domain is ``T_v >= T_V_MIN``; a short-time
closed form for smaller ``T_v`` is not implemented (``# PHASE2:``). ``T_V_AD`` is the measured time factor from which
the derivative series of orders 0, 1 and 2 are accurate (logged in ``docs/design/phase-03-measurements/settlement.md``);
AD inputs keep ``t - t0 >= T_V_AD H_dr^2 / c_v``. It is a design parameter, never a test tolerance.

Differentiation: ``t = t0`` is the load onset, a one-sided kink; the selection ``jnp.where(t > t0, ...)`` uses a safe
argument so the unselected branch is finite and gradients are never NaN. The footprint (vertices, mask) is plain
data and never differentiated. There is no ``while`` loop: the series has a static term count and is summed with
``jnp.sum`` over a static index vector.

No error terms included: deterministic prediction of a stated model at stated parameters (no likelihood, no
interval). Output is an array; its provenance is ``ConsolidatingFootprint.provenance()`` (SYNTHETIC,
``forward:forward.settlement``).
"""

import math
from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from satobs.core.interfaces import AbstractForwardModel, ModelMetadata, Provenance
from satobs.forward.footprint import Footprint
from satobs.geometry import conventions

__all__ = [
    "EPS_TRUNC",
    "N_TERMS",
    "T_V_AD",
    "T_V_MIN",
    "ConsolidatingFootprint",
    "degree_of_consolidation",
    "t_v_min",
    "tail_bound",
]

N_TERMS: int = 8
"""Declared design choice: series length N (smallest N whose order-2 derivative validity time factor lies below
the smallest time factor the structures strategies draw; reason and numbers in the measurements file)."""

EPS_TRUNC: float = 1e-12
"""Declared design choice: truncation bound of the series (double-precision scale; not measured, not a tolerance)."""

_BISECT_STEPS = 200  # far more than the 53 bits of a float64 bracket; the loop ends when the bracket collapses
_BRACKET_HI = 1.0e3  # time factor at which every bound with N >= 1 is far below any eps of interest


def _m_squared(m: int) -> float:
    """Return ``M_m^2 = (pi (2m + 1) / 2)^2``."""
    return (math.pi * (2 * m + 1) / 2.0) ** 2


def tail_bound(n_terms: int, t_v: float) -> float:
    """Return the closed bound on the series tail ``sum_{m >= N} (2/M_m^2) exp(-M_m^2 T_v)`` (``T_v > 0``)."""
    a, b = _m_squared(n_terms), _m_squared(n_terms + 1)
    return 2.0 / a * math.exp(-a * t_v) / (-math.expm1(-(b - a) * t_v))


def t_v_min(n_terms: int, eps_trunc: float) -> float:
    """Return the ``T_v`` at which ``tail_bound(n_terms, T_v) = eps_trunc`` (the derived lower validity bound).

    The bound is strictly decreasing in ``T_v``; bisection on its logarithm brackets the root.
    """
    a, b = _m_squared(n_terms), _m_squared(n_terms + 1)
    target = math.log(eps_trunc)

    def log_bound(t: float) -> float:
        return math.log(2.0 / a) - a * t - math.log(-math.expm1(-(b - a) * t))

    lo, hi = 0.0, _BRACKET_HI
    for _ in range(_BISECT_STEPS):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if log_bound(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


T_V_MIN: float = t_v_min(N_TERMS, EPS_TRUNC)
"""Derived: the validity bound in ``T_v`` for ``N_TERMS`` and ``EPS_TRUNC``."""

T_V_AD: float = 0.042037  # measured: 50-digit root of the order-2 derivative tail = eps_trunc, rounded up to 6 decimals
"""Measured design parameter: smallest time factor from which jvp, vjp and hvp are accurate (measurements file)."""


def degree_of_consolidation(t_v: Float[Array, "*s"], n_terms: int) -> Float[Array, "*s"]:
    """Return ``U(T_v) = 1 - sum_{m<N} (2/M_m^2) exp(-M_m^2 T_v)`` for ``T_v >= 0`` (static ``n_terms``)."""
    m = jnp.arange(n_terms, dtype=jnp.asarray(t_v).dtype)
    m2 = (jnp.pi * (2.0 * m + 1.0) / 2.0) ** 2
    return 1.0 - jnp.sum(2.0 / m2 * jnp.exp(-m2 * jnp.asarray(t_v)[..., None]), axis=-1)


_SETTLEMENT_METADATA = ModelMetadata(
    key="forward.settlement",
    name="One-dimensional Terzaghi consolidation settlement under a footprint (D-Terz)",
    references=("terzaghi_consolidation",),
    ad_modes=("jvp", "vjp", "hvp"),
    non_smooth=(
        "t=t0: load onset, one-sided derivative in time",
        "footprint boundary: indicator, not differentiable with respect to vertices",
    ),
    invariants=("forward_superposition", "forward_symmetry"),
    validity={"T_v": (T_V_MIN, math.inf)},
    conventions={
        **conventions.standard_conventions(
            reference_point="n/a: ENU field, no LOS", reference_date="n/a: ENU field, no LOS"
        ),
        "frame": "local ENU, metres, components (e, n, u); settlement is negative up",
        "los_vector": "n/a: ENU field, no LOS",
        "los_sign": "n/a: ENU field, no LOS",
        "look_side": "n/a: ENU field, no LOS",
        "incidence": "n/a: ENU field, no LOS",
        "heading": "n/a: ENU field, no LOS",
        "param_order": "s_inf,c_v,H_dr",
        "strength_params": "s_inf",
        "depth_sign": "positive down",
        "error_terms": "none: deterministic prediction",
        "trunc_bound": repr(EPS_TRUNC),
    },
)


class ConsolidatingFootprint(AbstractForwardModel):
    """Terzaghi 1D consolidation settlement of a compressible layer under a footprint (final).

    Parameters
    ----------
    footprint : Footprint
        Plan footprint (east, north metres); points inside settle, points outside do not move.
    n_terms : int
        Series length N (static); at least ``N_TERMS`` so the stated validity bound holds.
    t0 : array, scalar
        Load application day.
    """

    metadata: ClassVar[ModelMetadata] = _SETTLEMENT_METADATA  # pyright: ignore[reportIncompatibleVariableOverride]  # CP2 fallback
    footprint: Footprint
    n_terms: int = eqx.field(static=True)
    t0: Float[Array, ""]
    param_names: tuple[str, ...] = eqx.field(static=True, default=("s_inf", "c_v", "H_dr"))

    def __check_init__(self) -> None:
        """Reject a series shorter than the declared design length."""
        if self.n_terms < N_TERMS:
            raise ValueError(f"n_terms={self.n_terms} is below the declared design value N_TERMS={N_TERMS}")

    @staticmethod
    def provenance() -> Provenance:
        """Return SYNTHETIC provenance for a prediction of this model (source ``forward:forward.settlement``)."""
        return Provenance.synthetic(f"forward:{_SETTLEMENT_METADATA.key}")

    def displacement(
        self, params: Float[Array, " param"], points: Float[Array, "point 3"], times: Float[Array, " time"]
    ) -> Float[Array, "time point 3"]:
        """Return ENU displacement ``(time, point, 3)``: ``u_u = -s_inf U(T_v) 1[point in footprint]``, else 0."""
        s_inf, c_v, h_dr = params[0], params[1], params[2]
        tau = times - self.t0
        loaded = tau > 0.0
        safe_tau = jnp.where(loaded, tau, jnp.ones_like(tau))  # double-where: finite value and gradient when unused
        t_v = c_v * safe_tau / h_dr**2
        settle = s_inf * jnp.where(loaded, degree_of_consolidation(t_v, self.n_terms), jnp.zeros_like(t_v))
        inside = self.footprint.contains(points[:, :2])
        up = -settle[:, None] * inside[None, :].astype(settle.dtype)
        zeros = jnp.zeros_like(up)
        return jnp.stack([zeros, zeros, up], axis=-1)
