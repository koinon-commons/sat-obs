"""Provenance propagation helpers for observation transforms (design phase-01 2.12 and section 6).

Discretization: none. AD modes: n/a (static metadata only). Claimed invariants: provenance_propagation.
This module never constructs ``Provenance``; combination goes through ``Provenance.combine`` in core.
Known limitations: ``check_not_relabelled`` compares tag sets only, not products or dates.
"""

from satobs.core.interfaces import Provenance

__all__ = ["check_not_relabelled", "describe", "propagate"]


def propagate(*items: Provenance) -> Provenance:
    """Return the provenance of an output built from ``items``.

    Parameters
    ----------
    *items : Provenance
        Provenance of every input, in input order.

    Returns
    -------
    Provenance
        ``items[0]`` itself for one input, else ``Provenance.combine(*items)`` (a mix stays visible).

    Raises
    ------
    ValueError
        If no input is given.
    """
    if not items:
        raise ValueError("propagate needs at least one Provenance")
    if len(items) == 1:
        return items[0]
    return Provenance.combine(*items)


def describe(p: Provenance) -> str:
    """Return ``"SYNTHETIC"`` for one tag or ``"MIXED[MEASURED, SYNTHETIC]"`` (first-seen order) for a mix."""
    names = list(dict.fromkeys(t.value for t in p.tags))
    if len(names) == 1:
        return names[0]
    return "MIXED[" + ", ".join(names) + "]"


def check_not_relabelled(before: Provenance, after: Provenance) -> None:
    """Raise ValueError if the set of provenance tags changed (synthetic must never become measured, or vice versa)."""
    if set(before.tags) != set(after.tags):
        raise ValueError(f"provenance relabelled: {describe(before)} became {describe(after)}")
