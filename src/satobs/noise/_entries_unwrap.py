"""Registry entries of ``satobs.noise.unwrap`` (phase-04 section 10; assembled by the conductor into NOISE_ALL)."""

from satobs.noise.unwrap import UnwrapErrorMixture
from satobs.registry.entry import ModelEntry

__all__ = ["ENTRIES"]

ENTRIES: tuple[ModelEntry, ...] = (ModelEntry(UnwrapErrorMixture.metadata, "mixture", UnwrapErrorMixture),)
