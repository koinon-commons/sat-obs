"""Discovery of the parallel registries (one tuple of ``ModelEntry`` per phase) next to ``entries.ALL``.

``entries.ALL`` holds the 18 Phase 01 entries and is pinned by Phase 01 tests, so each later phase registers its
entries in its own module. A phase adds its module here (already listed for the planned phases); a module that does
not exist yet is skipped, and a module that exists but fails to import is an error. ``all_entries()`` is the union
used by the hierarchy test: every final model class must be registered exactly once across it.
"""

import importlib
from typing import Any

from satobs.registry.entries import ALL

__all__ = ["PARALLEL", "all_entries", "parallel_entries"]

PARALLEL: tuple[tuple[str, str], ...] = (
    ("satobs.registry.forward_entries", "FORWARD_ALL"),
    ("satobs.registry.noise_entries", "NOISE_ALL"),
    ("satobs.registry.timeseries_entries", "TS_ALL"),
    ("satobs.registry.inverse_entries", "ENTRIES"),
    ("satobs.registry.change_entries", "CHANGE_ALL"),
)


def parallel_entries() -> tuple[Any, ...]:
    """Return the entries of every parallel module that exists, in ``PARALLEL`` order."""
    out: list[Any] = []
    for module, attr in PARALLEL:
        try:
            mod = importlib.import_module(module)
        except ModuleNotFoundError as err:
            if err.name is None or not (module == err.name or module.startswith(err.name + ".")):
                raise
            continue
        out.extend(getattr(mod, attr))
    return tuple(out)


def all_entries() -> tuple[Any, ...]:
    """Return ``entries.ALL`` followed by every parallel registry."""
    return (*ALL, *parallel_entries())
