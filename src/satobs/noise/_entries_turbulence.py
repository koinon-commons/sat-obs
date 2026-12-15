"""Registry entries of the turbulence module (phase-04 design 10; assembled into ``NOISE_ALL`` by the conductor)."""

from satobs.noise.turbulence import TurbulenceOnGrid, TurbulenceOnPoints
from satobs.registry.entry import ModelEntry

__all__ = ["ENTRIES"]

ENTRIES: tuple[ModelEntry, ...] = (
    ModelEntry(metadata=TurbulenceOnGrid.metadata, kind="covariance", target=TurbulenceOnGrid),
    ModelEntry(metadata=TurbulenceOnPoints.metadata, kind="covariance", target=TurbulenceOnPoints),
)
