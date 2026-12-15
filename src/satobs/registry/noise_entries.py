"""Phase 04 registry entries (design phase-04 sections 10 and 11), a parallel tuple to ``entries.ALL``.

``entries.ALL`` is pinned at the 18 Phase 01 entries by ``tests/unit/registry/test_registry.py``, so the noise models
register here and are found through ``select(entries=NOISE_ALL, ...)`` and ``registry.parallel.all_entries()``.
Each module owns a fragment ``satobs.noise._entries_<module>.ENTRIES``; this module is the single assembly point.
"""

from satobs.noise import (
    _entries_compose,
    _entries_decorrelation,
    _entries_dense,
    _entries_grouping,
    _entries_kronecker,
    _entries_lowrank,
    _entries_pushforward,
    _entries_ramp,
    _entries_stratified,
    _entries_sumcov,
    _entries_temporal,
    _entries_turbulence,
    _entries_unwrap,
)
from satobs.registry.entry import ModelEntry

__all__ = ["NOISE_ALL"]

NOISE_ALL: tuple[ModelEntry, ...] = (
    *_entries_dense.ENTRIES,
    *_entries_temporal.ENTRIES,
    *_entries_kronecker.ENTRIES,
    *_entries_lowrank.ENTRIES,
    *_entries_sumcov.ENTRIES,
    *_entries_pushforward.ENTRIES,
    *_entries_turbulence.ENTRIES,
    *_entries_decorrelation.ENTRIES,
    *_entries_ramp.ENTRIES,
    *_entries_stratified.ENTRIES,
    *_entries_unwrap.ENTRIES,
    *_entries_compose.ENTRIES,
    *_entries_grouping.ENTRIES,
)
