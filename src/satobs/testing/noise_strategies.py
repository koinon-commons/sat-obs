"""Phase 04 strategy assembly (design phase-04 sections 5.2 and 10): the ``noise_strategies_<module>`` fragments merged.

Parallel to ``strategies`` (Phase 01 pins that module's tables; the Phase 03 pattern of ``forward_strategies``).
Each fragment exports ``SUBJECTS`` (entry key to builder ``ad -> strategy``), ``SUBJECTS_AD`` (entry key to the
function table of 5.1), ``NON_SMOOTH`` (declared ``non_smooth`` string to predicate ``(inputs, d) -> bool``) and, where
a module has AD cases, ``NON_SMOOTH_ON_SET`` and ``NON_SMOOTH_AT_MARGIN`` (entry key to hand-placed inputs).

Several entries share the declared strings ``SINGULAR`` ("singular input matrix: Cholesky fails") and "prior_variance=0:
rank drop" but their inputs differ, so the merged predicate dispatches on the input names the drawn subject carries
(first matching row of ``_SHARED_ROWS``). Every other string is unique to one fragment; a repeated key raises at import.

Known limitations: the dispatch is by input names, so a new entry whose inputs match an earlier row needs a row of
its own placed before it.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

import numpy as np
from hypothesis.strategies import SearchStrategy

from satobs.noise.dense import SINGULAR

__all__ = [
    "FRAGMENTS",
    "NOISE_NON_SMOOTH",
    "NON_SMOOTH",
    "NON_SMOOTH_AT_MARGIN",
    "NON_SMOOTH_ON_SET",
    "SUBJECTS",
    "SUBJECTS_AD",
    "noise_subjects",
]

FRAGMENTS: tuple[str, ...] = (
    "dense",
    "temporal",
    "kronecker",
    "lowrank",
    "sumcov",
    "pushforward",
    "turbulence",
    "decorrelation",
    "ramp",
    "stratified",
    "unwrap",
    "compose",
    "grouping",
)
"""Fragment module suffixes of ``satobs.testing.noise_strategies_<name>``, in registry order."""

_MODS = {name: importlib.import_module(f"satobs.testing.noise_strategies_{name}") for name in FRAGMENTS}

_Predicate = Callable[[dict[str, Any], float], bool]


def _merge(attr: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, mod in _MODS.items():
        for key, value in getattr(mod, attr, {}).items():
            if key in out:
                raise RuntimeError(f"{attr}: key {key!r} defined by more than one fragment (second: {name})")
            out[key] = value
    return out


SUBJECTS: dict[str, Callable[..., SearchStrategy[Any]]] = _merge("SUBJECTS")
"""Entry key to builder ``builder(ad) -> strategy``; ``obs.group_mean`` is included for the stack-transform tests."""
SUBJECTS_AD: dict[str, dict[str, tuple[str, ...]]] = _merge("SUBJECTS_AD")
"""Entry key to ``{function: modes}`` (design 5.1)."""
NON_SMOOTH_ON_SET: dict[str, Callable[[], dict[str, Any]]] = _merge("NON_SMOOTH_ON_SET")
NON_SMOOTH_AT_MARGIN: dict[str, Callable[[float], dict[str, Any]]] = _merge("NON_SMOOTH_AT_MARGIN")

_RANK_DROP = "prior_variance=0: rank drop"
_SHARED_ROWS: dict[str, tuple[tuple[frozenset[str], str], ...]] = {
    SINGULAR: (
        (frozenset({"nugget", "sill"}), "sumcov"),
        (frozenset({"temporal", "spatial"}), "kronecker"),
        (frozenset({"T0", "S0"}), "compose"),
        (frozenset({"base"}), "lowrank"),
        (frozenset({"matrix"}), "dense"),
        (frozenset({"variance"}), "dense"),
    ),
    _RANK_DROP: (
        (frozenset({"scale", "prior_variance"}), "stratified"),
        (frozenset({"prior_variance"}), "ramp"),
    ),
}
"""Shared declared string to rows (input names, fragment whose predicate applies); the first row whose names all
occur in the drawn inputs wins. Pushforward and temporal reuse the dense predicate (same eigenvalue ratio)."""


def _dispatch(key: str) -> _Predicate:
    rows = _SHARED_ROWS[key]

    def predicate(inputs: dict[str, Any], d: float) -> bool:
        for names, frag in rows:
            if names <= inputs.keys():
                return bool(_MODS[frag].NON_SMOOTH[key](inputs, d))
        raise ValueError(f"no predicate for {key!r} with inputs named {sorted(inputs)}")

    return predicate


def _merge_non_smooth() -> dict[str, _Predicate]:
    out: dict[str, _Predicate] = {}
    for name, mod in _MODS.items():
        for key, pred in getattr(mod, "NON_SMOOTH", {}).items():
            if key in _SHARED_ROWS:
                out[key] = _dispatch(key)
            elif key in out:
                raise RuntimeError(f"NON_SMOOTH: key {key!r} defined by more than one fragment (second: {name})")
            else:
                out[key] = pred
    return out


def _coherence(inputs: dict[str, Any]) -> Any:
    return np.asarray(inputs["coherence"] if "coherence" in inputs else inputs["c"], dtype=float)


_COHERENCE_SETS: dict[str, _Predicate] = {
    "coherence=1: phase variance 0, logdet=-inf": lambda i, d: bool(np.max(_coherence(i)) > 1.0 - d),
    "coherence=0: phase variance diverges": lambda i, d: bool(np.min(_coherence(i)) < d),
}
"""Decorrelation sets (its fragment declares AD modes only): strictly inside absolute distance ``d`` of 1 or of 0."""

NON_SMOOTH: dict[str, _Predicate] = {**_merge_non_smooth(), **_COHERENCE_SETS}
"""Declared ``non_smooth`` string to predicate; the two shared strings dispatch on input names (module notes)."""
NOISE_NON_SMOOTH = NON_SMOOTH


def noise_subjects(entry: Any, ad: bool = False) -> SearchStrategy[Any]:
    """Strategy of noise subjects (``operator``, ``inputs``, ``cond``) for ``entry``; ``ad=True`` avoids the sets.

    Raises ``ValueError`` for a key with no builder.
    """
    key = entry.metadata.key
    if key not in SUBJECTS:
        raise ValueError(f"no noise subject strategy for registry key {key!r}")
    return SUBJECTS[key](ad)
