"""Registry entries of ``satobs.noise.kronecker`` (phase-04 section 10; assembled by the conductor into NOISE_ALL)."""

from satobs.noise.kronecker import KroneckerCovariance
from satobs.registry.entry import ModelEntry

__all__ = ["ENTRIES"]

ENTRIES: tuple[ModelEntry, ...] = (ModelEntry(KroneckerCovariance.metadata, "covariance", KroneckerCovariance),)
