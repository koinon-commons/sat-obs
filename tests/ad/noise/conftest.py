import pathlib
from typing import Any

import pytest
from sibling import load_sibling

HERE = pathlib.Path(__file__).resolve().parent
FORBIDDEN_MARKERS = ("skip", "skipif", "xfail", "reference_blocked")  # design 5.4: no skipped item, no reference key
TIER_MARKER = "ad"


_COMMON = load_sibling(HERE / "_ad_common.py")


@pytest.fixture
def ad_base_key() -> Any:
    """Return the fixed base key of the AD draws here (replicate keys are ``jax.random.fold_in(base, i)``)."""
    return _COMMON.base_key()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Fail collection when a test here lacks the ``ad`` tier marker or carries skip, xfail or a reference block."""
    problems: list[str] = []
    for item in items:
        if HERE not in pathlib.Path(str(item.path)).resolve().parents:
            continue
        names = {m.name for m in item.iter_markers()}
        if TIER_MARKER not in names:
            problems.append(f"{item.nodeid}: missing marker {TIER_MARKER!r}")
        problems.extend(f"{item.nodeid}: forbidden marker {n!r}" for n in FORBIDDEN_MARKERS if n in names)
    if problems:
        raise pytest.UsageError("tests/ad/noise collection rules violated:\n" + "\n".join(problems))
