"""Registry entries of ``satobs.noise.pushforward`` (phase-04 section 10; assembled by the conductor into NOISE_ALL)."""

from satobs.noise.pushforward import PushforwardCovariance
from satobs.registry.entry import ModelEntry

__all__ = ["ENTRIES"]

ENTRIES: tuple[ModelEntry, ...] = (ModelEntry(PushforwardCovariance.metadata, "covariance", PushforwardCovariance),)
