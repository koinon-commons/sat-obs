"""Registry entries of ``satobs.noise.sumcov`` (phase-04 section 10; assembled by the conductor into NOISE_ALL)."""

from satobs.noise.sumcov import SumCovariance
from satobs.registry.entry import ModelEntry

__all__ = ["ENTRIES"]

ENTRIES: tuple[ModelEntry, ...] = (ModelEntry(SumCovariance.metadata, "covariance", SumCovariance),)
