"""Registry entries of ``satobs.noise.dense`` (phase-04 section 10; assembled by the conductor into NOISE_ALL)."""

from satobs.noise.dense import DenseCovariance, IndependentPixelNoise
from satobs.registry.entry import ModelEntry

__all__ = ["ENTRIES"]

ENTRIES: tuple[ModelEntry, ...] = (
    ModelEntry(DenseCovariance.metadata, "covariance", DenseCovariance),
    ModelEntry(IndependentPixelNoise.metadata, "covariance", IndependentPixelNoise),
)
