"""Registry entries of ``satobs.noise.temporal`` (phase-04 section 10; assembled by the conductor into NOISE_ALL)."""

from satobs.noise.temporal import IndependentEpochs, TemporalCovariance
from satobs.registry.entry import ModelEntry

__all__ = ["ENTRIES"]

ENTRIES: tuple[ModelEntry, ...] = (
    ModelEntry(TemporalCovariance.metadata, "covariance", TemporalCovariance),
    ModelEntry(IndependentEpochs.metadata, "covariance", IndependentEpochs),
)
