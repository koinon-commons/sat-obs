"""Registry entries of ``satobs.noise.ramp`` (phase-04 section 10; assembled by the conductor into NOISE_ALL)."""

from satobs.noise.ramp import OrbitalRamp
from satobs.registry.entry import ModelEntry

__all__ = ["ENTRIES"]

ENTRIES: tuple[ModelEntry, ...] = (ModelEntry(OrbitalRamp.metadata, "nuisance_basis", OrbitalRamp),)
