"""Mogi point source: surface displacement of a point dilatation in a homogeneous elastic half-space.

Discretization: none; closed form. Design order: exact (round-off only). AD modes: jvp, vjp, hvp (smooth for
depth ``d > 0``). Claimed invariants: forward_symmetry (axisymmetry, ``u_h / u_u = r / d``, far-field decay),
forward_superposition (linear in the volume change ``dV``). Known limitations: point source (no finite cavity
size), homogeneous isotropic half-space, flat free surface, the field is the one at height 0 (``points[:, 2]`` is
not used); ``d <= 0`` is outside the validity domain and returns NaN, it is never clamped or reflected.

Notes
-----
(D-Mogi) With ``R^2 = (e - e_s)^2 + (n - n_s)^2 + d^2`` and ``C = (1 - nu) dV / pi``:
``u_e = C (e - e_s) / R^3``, ``u_n = C (n - n_s) / R^3``, ``u_u = C d / R^3``. Derived in SymPy (full-space centre of
dilatation, image and Boussinesq-Cerruti correction, Navier equation and traction-free surface verified) in
``tests/verification/forward/derivations/mogi.py``; at ``nu = 1/4`` it is the coefficient form of Mogi 1958 eqs (1)
and (2) (registry key ``mogi1958``) with ``dV = pi a^3 P / mu``. Time: ``u(t) = history(t) u_static``.
Sign conventions: ENU metres, components ``(e, n, u)``, depth positive down, ``dV > 0`` is inflation (uplift).
No LOS, reference point or reference date enter (arrays in ENU only).

No error terms included: deterministic prediction, arrays only, no provenance.

References
----------
Mogi 1958, Bull. Earthq. Res. Inst. Univ. Tokyo 36, 99-134, doi:10.15083/0000033924; Mindlin 1936, Physics 7,
195-202, doi:10.1063/1.1745385 (half-space Green's function, secondary route).
"""

import math
from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from satobs.core.interfaces import AbstractForwardModel, ModelMetadata
from satobs.forward.history import AbstractTimeHistory, ConstantHistory
from satobs.geometry import conventions

__all__ = ["MOGI_NON_SMOOTH", "MogiSource"]

_NA = "n/a: ENU field, no LOS"
_S_SINGULAR = "d=0 with r=0: source reaches the surface, field singular"
_S_ABOVE = "d<0: source above the free surface, invalid"
MOGI_NON_SMOOTH: tuple[str, ...] = (_S_SINGULAR, _S_ABOVE)
_PARAM_NAMES: tuple[str, ...] = ("e_s", "n_s", "d", "dV")


def _conventions() -> dict[str, str]:
    out = conventions.standard_conventions(reference_point=_NA, reference_date=_NA)
    for key in ("los_vector", "los_sign", "look_side", "incidence", "heading"):
        out[key] = _NA
    out["param_order"] = ",".join(_PARAM_NAMES)
    out["strength_params"] = "dV"
    out["depth_sign"] = "positive down"
    out["error_terms"] = "none: deterministic prediction"
    return out


_META = ModelMetadata(
    key="forward.mogi",
    name="Mogi point source in an elastic half-space",
    references=("doi:10.15083/0000033924", "doi:10.1063/1.1745385"),
    ad_modes=("jvp", "vjp", "hvp"),
    non_smooth=MOGI_NON_SMOOTH,
    invariants=("forward_symmetry", "forward_superposition"),
    validity={"d": (0.0, math.inf), "poisson": (0.0, 0.5)},
    conventions=_conventions(),
)


class MogiSource(AbstractForwardModel):
    """Point dilatation (``e_s, n_s``, depth ``d``, volume change ``dV``) in a half-space of Poisson ratio ``nu``.

    ``params = (e_s, n_s, d, dV)``: source east and north (m, same CRS as the points), depth ``d > 0`` (m, positive
    down), volume change ``dV`` (m^3, positive for inflation). ``poisson`` is explicit and has no default.
    """

    poisson: Float[Array, ""]
    history: AbstractTimeHistory = ConstantHistory()
    param_names: tuple[str, ...] = eqx.field(static=True, default=_PARAM_NAMES)
    metadata: ClassVar[ModelMetadata] = _META  # pyright: ignore[reportIncompatibleVariableOverride]

    def displacement(
        self, params: Float[Array, " param"], points: Float[Array, "point 3"], times: Float[Array, " time"]
    ) -> Float[Array, "time point 3"]:
        """East-north-up displacement (m) of the free surface, shape ``(time, point, 3)``.

        Depth ``d <= 0`` returns NaN (outside validity); the unselected branch uses a safe depth of 1 so that no
        branch produces a non-finite intermediate or gradient (double ``jnp.where``).
        """
        e_s, n_s, d, d_v = params[0], params[1], params[2], params[3]
        valid = d > 0.0
        d_safe = jnp.where(valid, d, jnp.ones_like(d))
        de, dn = points[:, 0] - e_s, points[:, 1] - n_s
        r3 = (de**2 + dn**2 + d_safe**2) ** 1.5
        coeff = (1.0 - self.poisson) * d_v / jnp.pi / r3
        static = jnp.stack([coeff * de, coeff * dn, coeff * d_safe], axis=-1)
        static = jnp.where(valid, static, jnp.full_like(static, jnp.nan))
        return self.history(times)[:, None, None] * static[None, :, :]
