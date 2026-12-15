"""Phase 03 invariant checkers, a parallel catalog to ``invariants.CATALOG`` (design phase-03 section 5).

``invariants.CATALOG`` keeps ``forward_symmetry`` and ``forward_superposition`` as ``NotImplementedError``
placeholders because ``tests/unit/testing/test_invariants.py`` pins that. ``FORWARD_CATALOG`` carries the five names of
this phase. Each entry dispatches on ``subject.metadata.key`` to the ``invariant_checks`` of the model's fixture; the
three Phase 01 names fall through to ``CATALOG`` for any key without a forward checker, and the two forward names
raise ``ValueError`` for an unknown key. Checkers return absolute magnitudes and assert through
``satobs.testing.tolerances``.
"""

import inspect
from collections.abc import Callable
from typing import Any

from satobs.testing.forward_strategies import FIXTURES
from satobs.testing.invariants import CATALOG

__all__ = ["FORWARD_CATALOG", "FORWARD_NAMES"]

FORWARD_NAMES: tuple[str, ...] = (
    "forward_symmetry",
    "forward_superposition",
    "projection_linearity",
    "reference_invariance",
    "provenance_propagation",
)
_PHASE01 = ("projection_linearity", "reference_invariance", "provenance_propagation")


def _dispatch(name: str) -> Callable[[Any], dict[str, float]]:
    def check(subject: Any) -> dict[str, float]:
        fixture = FIXTURES.get(subject.metadata.key)
        if fixture is not None and name in fixture.invariant_checks:
            checker = fixture.invariant_checks[name]
            if next(iter(inspect.signature(checker).parameters)) == "model":  # settlement: asserts, returns nothing
                inp = subject.inputs
                checker(subject.instance_or_fn, inp["params"], inp["points"], inp["times"])
                return {"checked": 1.0}
            return checker(subject)
        if name in _PHASE01:
            return CATALOG[name](subject)
        raise ValueError(f"invariant {name!r} has no checker for registry key {subject.metadata.key!r}")

    check.__name__ = f"check_{name}"
    return check


FORWARD_CATALOG: dict[str, Callable[[Any], dict[str, float]]] = {n: _dispatch(n) for n in FORWARD_NAMES}
