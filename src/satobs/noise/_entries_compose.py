"""Registry entries of ``satobs.noise.compose`` (phase-04 section 10; assembled by the conductor into NOISE_ALL)."""

from satobs.noise.compose import ComposedNoise
from satobs.registry.entry import ModelEntry

__all__ = ["ENTRIES"]

ENTRIES: tuple[ModelEntry, ...] = (ModelEntry(ComposedNoise.metadata, "composition", ComposedNoise),)
