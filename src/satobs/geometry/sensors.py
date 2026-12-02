"""Sensor specifications loaded lazily from the reference registry (design phase-01 section 2.7).

Every value comes from ``reference(key)``; nothing is read at import time. Plain static data; no AD.
Known limitations: only frequency, look side and (when present) incidence range are modelled.
"""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from satobs.core import units
from satobs.geometry import conventions
from satobs.geometry.los import ConstantGeometry
from satobs.testing.provenance import UnverifiedReference, reference

__all__ = ["SensorSpec"]


class SensorSpec(eqx.Module):
    """Sensor name, look side, carrier frequency (Hz) and optional incidence range (radians)."""

    name: str = eqx.field(static=True)
    look_side: str = eqx.field(static=True)
    frequency_hz: float = eqx.field(static=True)
    incidence_range: tuple[float, float] | None = eqx.field(static=True)

    @staticmethod
    def from_reference(key: str) -> "SensorSpec":
        """Read ``{key}.frequency_hz``, ``.look_side_sign`` and, when present, ``.incidence_{min,max}_deg``."""
        frequency = float(reference(f"{key}.frequency_hz").value)
        look_side = conventions.look_side_from_sign(float(reference(f"{key}.look_side_sign").value))
        try:
            lo = float(reference(f"{key}.incidence_min_deg").value)
            hi = float(reference(f"{key}.incidence_max_deg").value)
            rng: tuple[float, float] | None = (
                float(units.deg_to_rad(jnp.asarray(lo))),  # pyright: ignore[reportUnknownMemberType]
                float(units.deg_to_rad(jnp.asarray(hi))),  # pyright: ignore[reportUnknownMemberType]
            )
        except UnverifiedReference as exc:
            if "not in registry" not in str(exc):
                raise
            rng = None
        return SensorSpec(name=key, look_side=look_side, frequency_hz=frequency, incidence_range=rng)

    def wavelength(self, speed_of_light: float | None = None) -> float:
        """Wavelength c / f in metres; ``None`` reads the registry speed of light."""
        return units.wavelength_from_frequency(self.frequency_hz, speed_of_light)

    def geometry(self, incidence: Float[Array, ""], heading: Float[Array, ""]) -> ConstantGeometry:
        """Constant geometry for this sensor; ValueError if ``incidence`` is outside ``incidence_range``."""
        if self.incidence_range is not None:
            inc = float(incidence)
            lo, hi = self.incidence_range
            if not lo <= inc <= hi:
                raise ValueError(f"incidence {inc} rad outside {self.name} range [{lo}, {hi}] rad")
        return ConstantGeometry(incidence, heading, self.look_side)
