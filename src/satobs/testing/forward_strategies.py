"""Phase 03 strategies, scenes and non-smooth sets assembled from the per-model fixtures (design phase-03 section 10).

``strategies.py`` keeps the 18 Phase 01 builders (``tests/unit/registry`` pins them), so the forward subjects live in
this parallel module, the same shape as ``strategies.subjects``: ``forward_subjects(entry, ad)`` returns a strategy of
``Subject`` for an entry of ``registry.forward_entries.FORWARD_ALL``. Nothing here is model specific: every function
iterates over the ``FIXTURE`` exports of ``testing/forward_fixtures/<model>.py``.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy and hypothesis signatures (docs/decisions/tooling.md)
import dataclasses
import importlib
import inspect
from collections.abc import Callable
from typing import Any

from hypothesis.strategies import SearchStrategy

from satobs.testing.forward_fixtures.spec import ForwardFixture
from satobs.testing.strategies import Subject

__all__ = [
    "FIXTURES",
    "FIXTURE_MODULES",
    "FORWARD_AD_MARGIN",
    "FORWARD_NON_SMOOTH",
    "FORWARD_SCENES",
    "forward_subjects",
    "on_set",
]

FIXTURE_MODULES: tuple[str, ...] = ("mogi", "okada", "settlement", "thermal", "rigid", "operator")


def _load(name: str) -> ForwardFixture:
    fixture = importlib.import_module(f"satobs.testing.forward_fixtures.{name}").FIXTURE
    if not isinstance(fixture, ForwardFixture):
        raise TypeError(f"forward_fixtures.{name}.FIXTURE is not a ForwardFixture")
    return fixture


FIXTURES: dict[str, ForwardFixture] = {}
for _name in FIXTURE_MODULES:
    _fx = _load(_name)
    FIXTURES[_fx.entry_factory().metadata.key] = _fx

FORWARD_NON_SMOOTH: dict[str, dict[str, Callable[..., Any]]] = {
    k: dict(f.non_smooth_predicates) for k, f in FIXTURES.items()
}
"""Registry key to ``{declared non-smooth string: predicate}`` (True on the set, or within a margin of it)."""

FORWARD_AD_MARGIN: dict[str, Callable[[str, int], float]] = {k: f.ad_margin for k, f in FIXTURES.items()}
"""Registry key to ``ad_margin(non_smooth_string, k)`` of the measured design numbers (never a test tolerance)."""

FORWARD_SCENES: dict[str, Callable[..., Any]] = {k: f.scene_builder for k, f in FIXTURES.items()}
"""Registry key to the analytic scene builder of the model (exact LOS for stated geometry, SYNTHETIC)."""


def forward_subjects(entry: Any, ad: bool = False) -> SearchStrategy[Subject]:
    """Strategy of ``Subject(entry, instance, inputs, ad_pair)`` for a forward or operator entry.

    With ``ad=True`` the draws stay away from every declared non-smooth set by the measured margin and ``Subject.ad``
    carries ``(fn, (params,))``. Raises ``ValueError`` for a key with no fixture.
    """
    key = entry.metadata.key
    if key not in FIXTURES:
        raise ValueError(f"no forward subject strategy for registry key {key!r}")
    builder = FIXTURES[key].subject_builder
    if next(iter(inspect.signature(builder).parameters)) == "entry":  # the Okada fixture yields ``Subject`` directly
        return builder(entry, ad)

    def build(t: Any) -> Subject:
        if isinstance(t, Subject):  # the settlement and thermal fixtures yield ``Subject`` with their own entry
            return dataclasses.replace(t, entry=entry)
        return Subject(entry, t[0], t[1], t[2])

    return builder(ad).map(build)


def on_set(key: str, non_smooth: str, inputs: dict[str, Any], margin: float) -> bool:
    """Evaluate the predicate of a declared set of ``key`` at drawn ``inputs`` and a ``margin``.

    Fixture predicates take ``(inputs, margin)``; the rigid-body one takes ``(points, ..., margin)``, so a first
    parameter named ``points`` is called with ``inputs["points"]``.
    """
    pred = FORWARD_NON_SMOOTH[key][non_smooth]
    first = next(iter(inspect.signature(pred).parameters))
    if first == "points":
        return bool(pred(inputs["points"], margin=margin))
    return bool(pred(inputs, margin))
