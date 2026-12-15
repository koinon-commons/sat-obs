"""Registry fragment of ``noise.decorrelation`` (phase-04 design section 10; assembled by the conductor)."""

from satobs.noise.decorrelation import DecorrelationNoise
from satobs.registry.entry import ModelEntry

__all__ = ["ENTRIES"]

ENTRIES: tuple[ModelEntry, ...] = (ModelEntry(DecorrelationNoise.metadata, "covariance", DecorrelationNoise),)
