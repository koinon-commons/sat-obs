"""Linear thermal expansion of a straight deck about a fixed bearing (design phase-03 2.5, ``forward.thermal_deck``).

Discretization: none; closed form with a piecewise-linear temperature table. Design order: exact for the stated law
(bilinear in ``(alpha, e_fix, n_fix)``, so the parameter Hessian is nonzero and exact). AD modes: jvp, vjp, hvp, with
respect to ``params`` only. Claimed invariants: forward_symmetry, forward_superposition. Known limitations: an
unrestrained straight deck at a uniform temperature; vertical bowing from a temperature gradient is not modelled
(``# PHASE2:``); the temperature table is clamped outside its first and last knot; frame is ENU metres in one
projected CRS.

Notes
-----
(D-Therm, derived in ``tests/verification/forward/derivations/thermal.py``: the linear strain law
``du/dx = alpha (T - T_ref)`` integrated from the fixed bearing, ``u(0) = 0``.) With the axis azimuth ``psi``
(clockwise from north, radians) and the bearing at ``(e_fix, n_fix)``:
``ell = (e - e_fix) sin(psi) + (n - n_fix) cos(psi)`` (signed along-axis distance),
``T(t) = interp(t; temp_times, temp_values)``, ``u_axis = alpha (T(t) - t_ref) ell``,
``u_e = u_axis sin(psi)``, ``u_n = u_axis cos(psi)``, ``u_u = 0``. The temperature unit is kelvin or degrees Celsius
(only the difference ``T - t_ref`` enters). The map is odd under reflection of the point through the bearing and zero
at it. The knots of the table are kinks in time, never in ``params``; time is not differentiated in this phase.
The temperature interpolation is ``jnp.interp``, which clamps outside the table and selects segments with
``jnp.where`` over finite operands, so every unselected branch is finite and gradients are never NaN.

Sign convention: forward models are LOS-agnostic; positive ``u_u`` is up (here 0). Reference point and date: n/a
(ENU field). The expansion coefficient ``alpha`` is an explicit parameter with no default (realistic values are
registry leaves ``thermal_expansion_steel_concrete.*``, read in tests only).

No error terms included: deterministic prediction, no noise.

References
----------
Linear thermal strain ``eps = alpha dT``: EN 1991-1-5 (thermal actions) and EN 1993-1-1 clause 3.2.6 (the
coefficient); the law itself is derived in this repository (D-Therm).
"""

from typing import ClassVar, final

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from satobs.core.interfaces import AbstractForwardModel, ModelMetadata, Provenance

__all__ = ["ThermalDeck", "validate_table"]

_KEY = "forward.thermal_deck"
_PARAM_NAMES: tuple[str, ...] = ("alpha", "e_fix", "n_fix")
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
    "strength_params": "alpha",
    "depth_sign": "positive down",
    "error_terms": "none: deterministic prediction",
}
_META = ModelMetadata(
    key=_KEY,
    name="Linear thermal expansion of a deck",
    references=("derived:D-Therm", "EN 1991-1-5", "EN 1993-1-1 clause 3.2.6"),
    ad_modes=("jvp", "vjp", "hvp"),
    non_smooth=("temperature table knots: piecewise-linear interpolation, kink in time",),
    invariants=("forward_symmetry", "forward_superposition"),
    validity={"alpha": (0.0, float("inf"))},
    conventions=_CONVENTIONS,
)


def validate_table(model: "ThermalDeck") -> None:
    """Raise ValueError unless the temperature table has at least two finite, strictly increasing knots (eager)."""
    t, v = model.temp_times, model.temp_values
    if jnp.ndim(t) != 1 or jnp.shape(t) != jnp.shape(v) or jnp.shape(t)[0] < 2:
        raise ValueError(
            f"{_KEY}: need a matching 1-D table with at least two knots; got {jnp.shape(t)} and {jnp.shape(v)}"
        )
    if not (bool(jnp.all(jnp.isfinite(t))) and bool(jnp.all(jnp.isfinite(v)))):
        raise ValueError(f"{_KEY}: temperature table must be finite")
    if not bool(jnp.all(jnp.diff(t) > 0)):
        raise ValueError(f"{_KEY}: temp_times must be strictly increasing")


@final
class ThermalDeck(AbstractForwardModel):
    """Unrestrained uniform-temperature expansion of a straight deck about a fixed bearing."""

    temp_times: Float[Array, " knot"]
    temp_values: Float[Array, " knot"]
    t_ref: Float[Array, ""]
    axis_azimuth: Float[Array, ""]
    param_names: tuple[str, ...] = eqx.field(static=True, default=_PARAM_NAMES)
    metadata: ClassVar[ModelMetadata] = _META  # pyright: ignore[reportIncompatibleVariableOverride]

    def displacement(
        self, params: Float[Array, " param"], points: Float[Array, "point 3"], times: Float[Array, " time"]
    ) -> Float[Array, "time point 3"]:
        """Return ``alpha (T(t) - t_ref) ell (sin psi, cos psi, 0)`` in ENU metres, shape (time, point, 3)."""
        alpha, e_fix, n_fix = params[0], params[1], params[2]
        sin_psi, cos_psi = jnp.sin(self.axis_azimuth), jnp.cos(self.axis_azimuth)
        ell = (points[:, 0] - e_fix) * sin_psi + (points[:, 1] - n_fix) * cos_psi
        d_temp = jnp.interp(times, self.temp_times, self.temp_values) - self.t_ref
        u_axis = alpha * d_temp[:, None] * ell[None, :]
        return jnp.stack([u_axis * sin_psi, u_axis * cos_psi, jnp.zeros_like(u_axis)], axis=-1)

    def provenance(self) -> Provenance:
        """Return SYNTHETIC provenance of this model's output, source ``forward:forward.thermal_deck``."""
        return Provenance.synthetic(f"forward:{_KEY}")
