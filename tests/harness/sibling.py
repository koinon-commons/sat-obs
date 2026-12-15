"""Load a non-collected sibling test module by path (design phase-03 section 11, import mechanism M6).

The repository runs pytest with ``--import-mode=importlib`` and has no ``__init__.py`` under ``tests/``, so sibling
imports between test files do not work. ``load_sibling`` loads a file by path under a unique module name. A gate-path
file re-exports the sibling's test functions so that pytest collects them under the gate file::

    from sibling import load_sibling

    mod = load_sibling("tests/verification/forward/structures_x.py")
    globals().update({k: v for k, v in vars(mod).items() if k.startswith("test_")})

Sibling modules must not define a module-level ``pytestmark`` and must not define fixtures: neither is carried by the
re-export, which copies only ``test_*`` functions. Apply every marker with a decorator on the function.
"""

import importlib.util
import pathlib
import sys
from types import ModuleType

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
NAME_PREFIX = "_satobs_sib_"


def _is_fixture(obj: object) -> bool:
    """Return whether ``obj`` is a pytest fixture definition (pytest 8.4+ wrapper or the legacy marker)."""
    if hasattr(obj, "_pytestfixturefunction"):
        return True
    try:
        from _pytest.fixtures import FixtureFunctionDefinition  # pyright: ignore[reportAttributeAccessIssue]
    except ImportError:
        return False
    return isinstance(obj, FixtureFunctionDefinition)


def _module_name(path: pathlib.Path) -> str:
    try:
        rel = path.relative_to(REPO_ROOT)
    except ValueError:
        rel = path
    text = rel.with_suffix("").as_posix()
    return NAME_PREFIX + "".join(c if c.isalnum() else "_" for c in text)


def load_sibling(path: str | pathlib.Path) -> ModuleType:
    """Load the Python file at ``path`` (repository-root relative, or absolute) and return the module.

    The module is registered in ``sys.modules`` under a unique name before its body executes (equinox and
    ``dataclasses`` resolve a class's module through ``sys.modules`` while the class body runs). A second call
    returns the same module. If execution raises, or the module defines ``pytestmark`` or a fixture, the entry is
    removed again and the error propagates (``ValueError`` for the two rejections).
    """
    p = pathlib.Path(path)
    p = (p if p.is_absolute() else REPO_ROOT / p).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"load_sibling: {p} is not a file")
    name = _module_name(p)
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, p)
    if spec is None or spec.loader is None:
        raise ImportError(f"load_sibling: cannot build an import spec for {p}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        if hasattr(module, "pytestmark"):
            raise ValueError(f"{p}: sibling modules must not define a module-level pytestmark (use decorators)")
        fixtures = sorted(k for k, v in vars(module).items() if _is_fixture(v))
        if fixtures:
            raise ValueError(f"{p}: sibling modules must not define fixtures; found {fixtures}")
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module
