"""Registry entries of ``satobs.noise.lowrank`` (phase-04 section 10; assembled by the conductor into NOISE_ALL)."""

from satobs.noise.lowrank import LowRankPlusBase
from satobs.registry.entry import ModelEntry

__all__ = ["ENTRIES"]

ENTRIES: tuple[ModelEntry, ...] = (ModelEntry(LowRankPlusBase.metadata, "covariance", LowRankPlusBase),)
