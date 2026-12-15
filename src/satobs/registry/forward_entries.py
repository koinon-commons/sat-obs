"""Phase 03 registry entries (design phase-03 sections 4 and 10), a parallel tuple to ``entries.ALL``.

``entries.ALL`` is pinned at the 18 Phase 01 entries by ``tests/unit/registry/test_registry.py``, so the forward models
register here and are found through ``select(entries=FORWARD_ALL, ...)`` and ``registry.parallel.all_entries()``.
The observation operator has ONE entry with generic metadata (its metadata is derived from the wrapped model per
instance), because the class is a single final class that the hierarchy test requires to be registered exactly once.
"""

from satobs.forward.mogi import MogiSource
from satobs.forward.observation import OPERATOR_METADATA, SurfaceObservationOperator
from satobs.forward.okada import OkadaRectangle
from satobs.forward.rigid_body import RigidFootprint
from satobs.forward.settlement import ConsolidatingFootprint
from satobs.forward.thermal import ThermalDeck
from satobs.registry.entry import ModelEntry

__all__ = ["FORWARD_ALL"]

FORWARD_ALL: tuple[ModelEntry, ...] = (
    ModelEntry(MogiSource.metadata, "forward_model", MogiSource),
    ModelEntry(OkadaRectangle.metadata, "forward_model", OkadaRectangle),
    ModelEntry(ConsolidatingFootprint.metadata, "forward_model", ConsolidatingFootprint),
    ModelEntry(ThermalDeck.metadata, "forward_model", ThermalDeck),
    ModelEntry(RigidFootprint.metadata, "forward_model", RigidFootprint),
    ModelEntry(OPERATOR_METADATA, "observation_operator", SurfaceObservationOperator),
)
