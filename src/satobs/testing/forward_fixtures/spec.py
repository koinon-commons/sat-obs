"""Contract of a per-model fixture module (design phase-03 section 10).

Every ``testing/forward_fixtures/<model>.py`` exports ``FIXTURE: ForwardFixture``. The conductor wires shared files
(registry entries, strategies, scenes, invariant checkers, gate test files) by iterating over these exports only.
"""

import dataclasses
import math
from collections.abc import Callable
from typing import Any

from hypothesis.strategies import SearchStrategy

from satobs.registry.entry import ModelEntry

__all__ = ["ForwardFixture"]


@dataclasses.dataclass(frozen=True)
class ForwardFixture:
    """Everything a model worker hands to the conductor for one forward model.

    Attributes
    ----------
    entry_factory : callable
        Builds the ``ModelEntry`` (kind ``"forward_model"``).
    params_strategy : SearchStrategy
        Draws parameter vectors inside the validity domain and away from every declared non-smooth set.
    points_strategy : SearchStrategy
        Draws observation points ``(point, 3)`` in the model's frame.
    non_smooth_predicates : dict
        Declared non-smooth string to a predicate that is True at points on that set.
    ad_margin : callable
        ``ad_margin(non_smooth_string, k)`` returns the margin from the set at derivative order ``k``.
    subject_builder : callable
        Builds the registry ``subjects`` for the entry.
    scene_builder : callable
        Builds the analytic scene for the model.
    invariant_checks : dict
        Invariant name to checker callable.
    test_modules : tuple of str
        Repository-relative paths of the test modules or functions the worker added.
    design : dict
        Measured or declared design parameters (for example ``vertical_tol``, ``n_terms``, ``eps_trunc``), as
        floats; each is logged with its reason in ``docs/design/phase-03-measurements/<model>.md``. Never a test
        tolerance.
    """

    entry_factory: Callable[[], ModelEntry]
    params_strategy: SearchStrategy[Any]
    points_strategy: SearchStrategy[Any]
    non_smooth_predicates: dict[str, Callable[..., Any]]
    ad_margin: Callable[..., float]
    subject_builder: Callable[..., Any]
    scene_builder: Callable[..., Any]
    invariant_checks: dict[str, Callable[..., Any]]
    test_modules: tuple[str, ...]
    design: dict[str, float] = dataclasses.field(default_factory=dict[str, float])

    def __post_init__(self) -> None:
        """Validate that ``design`` maps names to finite floats."""
        bad = {k: v for k, v in self.design.items() if not math.isfinite(v)}
        if bad:
            raise ValueError(f"ForwardFixture.design must map str to finite numbers; got {bad}")
