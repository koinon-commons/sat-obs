"""Rigid-body settlement and tilt of a structure footprint (design phase-03 section 2.6, key ``forward.rigid_body``).

Discretization: none; closed form. Design order: exact for the first-order small-rotation field (linear in all six
parameters). AD modes: jvp, vjp, hvp (the parameter Hessian is exactly zero). Claimed invariants: forward_symmetry,
forward_superposition. Known limitations: ``|om| <= OM_MAX`` (the second-order rotation term is dropped); plane
recovery from pixels is Phase 09; frame is ENU metres in one projected CRS.

Notes
-----
(D-Rigid, derived in ``tests/verification/forward/derivations/rigid.py``) With ``r = (e, n, h)`` and rotation centre
``c = (e_c, n_c, h_c)``: ``u = t + om x (r - c)``, i.e.
``u_e = t_e + om_n (h - h_c) - om_u (n - n_c)``, ``u_n = t_n + om_u (e - e_c) - om_e (h - h_c)``,
``u_u = t_u + om_e (n - n_c) - om_n (e - e_c)``.
Settlement is ``-t_u`` and the tilt slopes of the vertical component are ``(du_u/de, du_u/dn) = (-om_n, om_e)``.
The output is ``history(t) * 1[(e, n) in footprint] * u``; the indicator depends on the points and the footprint only,
so derivatives with respect to ``params`` never see it. Masked (off-footprint) points are selected with ``jnp.where``
over a finite field, so both branches are finite and gradients are exactly 0 there.

Sign convention: forward models are LOS-agnostic; positive ``u_u`` is up. Reference point and date: n/a (ENU field).

No error terms included: deterministic prediction, no noise.

References
----------
Derived in this repository (D-Rigid); a rigid-body displacement field of small rotation (first-order Taylor term of a
rotation about ``c``).
"""

from typing import ClassVar, final

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from satobs.core.interfaces import AbstractForwardModel, ModelMetadata, Provenance
from satobs.forward.footprint import Footprint
from satobs.forward.history import AbstractTimeHistory, ConstantHistory

__all__ = ["OM_MAX", "RigidFootprint", "validate_params"]

OM_MAX: float = 1e-2  # radians; validity of the first-order rotation (relative second-order error ~ om^2 / 2 = 5e-5)
_KEY = "forward.rigid_body"
_PARAM_NAMES: tuple[str, ...] = ("t_e", "t_n", "t_u", "om_e", "om_n", "om_u")
_NA = "n/a: ENU field, no LOS"
_CONVENTIONS: dict[str, str] = {
    "frame": "east_north_up; components (e, n, u); metres",
    "los_vector": _NA,
    "los_sign": _NA,
    "look_side": _NA,
    "incidence": _NA,
    "heading": _NA,
    "angle_units": "radians",
    "reference_point": _NA,
    "reference_date": _NA,
    "param_order": ", ".join(_PARAM_NAMES),
    "strength_params": ", ".join(_PARAM_NAMES),
    "depth_sign": "positive down",
    "error_terms": "none: deterministic prediction",
}
_META = ModelMetadata(
    key=_KEY,
    name="Rigid-body settlement and tilt of a footprint",
    references=("derived:D-Rigid",),
    ad_modes=("jvp", "vjp", "hvp"),
    non_smooth=("footprint boundary: indicator, not differentiable with respect to vertices",),
    invariants=("forward_symmetry", "forward_superposition"),
    validity={"om": (-OM_MAX, OM_MAX)},
    conventions=_CONVENTIONS,
)


def validate_params(params: Float[Array, " param"]) -> None:
    """Raise ValueError unless ``params`` has six finite entries with ``|om| <= OM_MAX`` (eager, concrete values)."""
    if jnp.shape(params) != (len(_PARAM_NAMES),):
        raise ValueError(f"{_KEY}: params shape {jnp.shape(params)}; expected six entries {_PARAM_NAMES}")
    if not bool(jnp.all(jnp.isfinite(params))):
        raise ValueError(f"{_KEY}: params must be finite")
    if float(jnp.max(jnp.abs(params[3:]))) > OM_MAX:
        raise ValueError(f"{_KEY}: |om| exceeds the small-rotation validity limit {OM_MAX} rad")


@final
class RigidFootprint(AbstractForwardModel):
    """Rigid translation and small rotation about ``centre``, applied on the structure footprint only."""

    centre: Float[Array, " 3"]
    footprint: Footprint
    history: AbstractTimeHistory = ConstantHistory()
    param_names: tuple[str, ...] = eqx.field(static=True, default=_PARAM_NAMES)
    metadata: ClassVar[ModelMetadata] = _META  # pyright: ignore[reportIncompatibleVariableOverride]

    def displacement(
        self, params: Float[Array, " param"], points: Float[Array, "point 3"], times: Float[Array, " time"]
    ) -> Float[Array, "time point 3"]:
        """Return ``history(t) * 1[(e, n) in footprint] * (t + om x (r - centre))`` in ENU metres."""
        t_e, t_n, t_u, om_e, om_n, om_u = (params[i] for i in range(6))
        de = points[:, 0] - self.centre[0]
        dn = points[:, 1] - self.centre[1]
        dh = points[:, 2] - self.centre[2]
        u = jnp.stack([t_e + om_n * dh - om_u * dn, t_n + om_u * de - om_e * dh, t_u + om_e * dn - om_n * de], axis=-1)
        inside = self.footprint.contains(points[:, :2])
        static = jnp.where(inside[:, None], u, jnp.zeros_like(u))
        return self.history(times)[:, None, None] * static[None, :, :]

    def provenance(self) -> Provenance:
        """Return SYNTHETIC provenance of this model's output, source ``forward:forward.rigid_body``."""
        return Provenance.synthetic(f"forward:{_KEY}")
