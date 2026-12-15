"""Registry entries of ``satobs.noise.stratified`` (phase-04 section 10; assembled by the conductor into NOISE_ALL)."""

from satobs.noise.stratified import StratifiedDelay
from satobs.registry.entry import ModelEntry

__all__ = ["ENTRIES"]

ENTRIES: tuple[ModelEntry, ...] = (ModelEntry(StratifiedDelay.metadata, "nuisance_basis", StratifiedDelay),)
