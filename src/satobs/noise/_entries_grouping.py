"""Registry entries of ``satobs.noise.grouping`` (design phase-04 section 10; assembled by the conductor)."""

from satobs.noise.grouping import GroupMean
from satobs.registry.entry import ModelEntry

__all__ = ["ENTRIES"]

ENTRIES: tuple[ModelEntry, ...] = (ModelEntry(metadata=GroupMean.metadata, kind="stack_transform", target=GroupMean),)
