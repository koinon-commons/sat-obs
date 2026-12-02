"""Explicit, immutable model registry and selection helpers."""

from collections.abc import Iterable
from typing import Any

from satobs.registry.entries import ALL

__all__ = ["ALL", "keys", "select"]


def keys(entries: Iterable[Any] = ALL) -> tuple[str, ...]:
    """Return the registry keys in registration order."""
    return tuple(e.metadata.key for e in entries)


def select(
    *, ad_mode: str | None = None, invariant: str | None = None, entries: Iterable[Any] = ALL
) -> tuple[Any, ...]:
    """Return the entries declaring ``ad_mode`` and claiming ``invariant`` (each filter optional)."""
    out = []
    for e in entries:
        m = e.metadata
        if ad_mode is not None and ad_mode not in m.ad_modes:
            continue
        if invariant is not None and invariant not in m.invariants:
            continue
        out.append(e)
    return tuple(out)
