"""AST import-graph check of satobs.io against the module import table of design phase-02 section 11. No reference key.

Reads every ``src/satobs/io/*.py``, builds the module-level import graph and asserts that each module imports only what
its table row allows, that the graph is acyclic and that no module imports one of a later or equal wave level. Imports
inside function bodies (lazy imports) are exempt. The table below is the design's data; a row for a module that does not
exist yet is skipped until it appears, but an unlisted module fails.
"""

import ast
import pathlib

import pytest

import satobs.io

pytestmark = pytest.mark.unit

SRC = pathlib.Path(satobs.io.__file__).resolve().parents[2]
IO_DIR = SRC / "satobs" / "io"
IO = "satobs.io."

# module -> (level, allowed import prefixes). A prefix allows itself and every submodule below it.
TABLE: dict[str, tuple[int, tuple[str, ...]]] = {
    "errors": (0, ()),
    "_lazy": (1, (IO + "errors",)),
    "_prov": (1, ("satobs.core", IO + "errors")),
    "products": (1, ("satobs.core", "satobs.geometry.grid", "satobs.geometry.los", "satobs.geometry.conventions")),
    "hdf5": (2, ("satobs.core", "satobs.geometry", IO + "errors", IO + "_lazy", IO + "_prov")),
    "gnss": (2, ("satobs.core", IO + "errors", IO + "_lazy", IO + "_prov")),
    "raster": (2, (IO + "products", "satobs.geometry.grid", IO + "errors", IO + "_lazy", IO + "_prov")),
    "fetch": (2, (IO + "errors", IO + "_lazy")),
    "spec": (2, (IO + "errors", "satobs.references")),
    "opera_disp": (
        3,
        (
            IO + "spec",
            IO + "products",
            IO + "errors",
            IO + "_lazy",
            IO + "_prov",
            "satobs.core.units",
            "satobs.geometry.conventions",
        ),
    ),
    "opera_static": (
        3,
        (IO + "spec", IO + "products", IO + "errors", IO + "_lazy", IO + "_prov", "satobs.geometry"),
    ),
}

# Modules outside satobs.io with a stated rule: path -> satobs modules they must NOT import at module level.
OUTSIDE_FORBIDDEN: dict[str, tuple[str, ...]] = {
    "satobs/testing/product_fixtures_basic.py": (IO + "spec", IO + "opera_disp", IO + "opera_static", IO + "fetch"),
    "satobs/registry/io_entries.py": (IO + "fetch",),
}


def _is_module(dotted: str) -> bool:
    p = SRC.joinpath(*dotted.split("."))
    return p.with_suffix(".py").is_file() or (p / "__init__.py").is_file()


def _module_level_nodes(body: list[ast.stmt]):
    for node in body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        yield node
        for field in ("body", "orelse", "finalbody", "handlers"):
            sub = getattr(node, field, None)
            if isinstance(sub, list):
                yield from _module_level_nodes([s for s in sub if isinstance(s, ast.stmt | ast.ExceptHandler)])  # pyright: ignore[reportArgumentType]


def imported_modules(source: str) -> set[str]:
    """Dotted names of the satobs modules imported at module level in ``source``."""
    out: set[str] = set()
    for node in _module_level_nodes(ast.parse(source).body):
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names if a.name.split(".")[0] == "satobs")
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "satobs":
            for a in node.names:
                sub = f"{node.module}.{a.name}"
                out.add(sub if _is_module(sub) else node.module)
    return out


def _allowed(target: str, prefixes: tuple[str, ...]) -> bool:
    return any(target == p or target.startswith(p + ".") for p in prefixes)


def violations(module: str, source: str) -> list[str]:
    """Rule breaks of io module ``module`` (a TABLE key) with the given source."""
    level, prefixes = TABLE[module]
    found: list[str] = []
    for target in sorted(imported_modules(source)):
        if not _allowed(target, prefixes):
            found.append(f"{module} imports {target}, not in its table row")
        short = target.removeprefix(IO).split(".")[0]
        if target.startswith(IO) and short in TABLE and TABLE[short][0] >= level:
            found.append(f"{module} (level {level}) imports {short} (level {TABLE[short][0]})")
    return found


def find_cycle(graph: dict[str, set[str]]) -> list[str] | None:
    """Return one cycle of ``graph`` as a node list, or None if it is acyclic."""
    state: dict[str, int] = {}
    stack: list[str] = []

    def visit(n: str) -> list[str] | None:
        state[n] = 1
        stack.append(n)
        for m in sorted(graph.get(n, ())):
            if state.get(m, 0) == 1:
                return [*stack[stack.index(m) :], m]
            if state.get(m, 0) == 0 and (c := visit(m)):
                return c
        stack.pop()
        state[n] = 2
        return None

    for n in sorted(graph):
        if state.get(n, 0) == 0 and (c := visit(n)):
            return c
    return None


def _existing() -> dict[str, pathlib.Path]:
    return {p.stem: p for p in sorted(IO_DIR.glob("*.py")) if p.stem != "__init__"}


def test_every_io_module_is_in_the_table():
    """An io module absent from the design's import table fails (add its row in the design first)."""
    assert set(_existing()) <= set(TABLE)


def test_wave_one_modules_exist():
    """The four wave-1 modules are present."""
    assert {"errors", "_lazy", "_prov", "products"} <= set(_existing())


def test_each_module_imports_only_its_row_and_no_later_wave():
    """Module-level satobs imports of every existing io module match its table row and respect wave levels."""
    bad: list[str] = []
    for name, path in _existing().items():
        bad += violations(name, path.read_text(encoding="utf-8"))
    assert not bad, bad


def test_io_graph_is_acyclic():
    """The module-level import graph among satobs.io modules has no cycle."""
    graph = {
        name: {
            t.removeprefix(IO).split(".")[0]
            for t in imported_modules(p.read_text(encoding="utf-8"))
            if t.startswith(IO)
        }
        for name, p in _existing().items()
    }
    assert find_cycle(graph) is None


def test_checker_flags_out_of_order_import():
    """The checker itself fails on an import from a later wave, a foreign row and a same-level module."""
    assert violations("errors", "from satobs.io import _lazy\n")
    assert violations("_lazy", "from satobs.io._prov import measured\n")
    assert violations("products", "from satobs.io.hdf5 import write_stack\n")
    assert violations("_prov", "import satobs.io.products\n")
    assert violations("raster", "from satobs.io import opera_disp\n")
    assert violations("fetch", "from satobs.io import spec\n")
    assert violations("_lazy", "import satobs.geometry.grid\n")


def test_checker_accepts_row_imports_and_exempts_function_bodies():
    """Allowed imports pass; imports inside function bodies are exempt; third-party imports are ignored."""
    assert violations("_prov", "from satobs.core import units\nfrom satobs.core.interfaces import Provenance\n") == []
    assert violations("_lazy", "import h5py\nfrom satobs.io.errors import MissingOptionalDependency\n") == []
    assert violations("errors", "def f():\n    from satobs.io import hdf5\n") == []
    assert (
        violations("raster", "from satobs.io import products, errors\nfrom satobs.geometry.grid import RegularGrid\n")
        == []
    )


def test_checker_resolves_from_import_of_a_submodule():
    """``from satobs.io import errors`` is the module satobs.io.errors (allowed for _lazy, not for errors itself)."""
    assert imported_modules("from satobs.io import errors\n") == {"satobs.io.errors"}
    assert violations("_lazy", "from satobs.io import errors\n") == []
    assert violations("errors", "from satobs.io import errors\n")


def test_cycle_finder():
    """find_cycle returns a cycle for a cyclic graph and None for a DAG."""
    assert find_cycle({"a": {"b"}, "b": {"c"}, "c": {"a"}}) == ["a", "b", "c", "a"]
    assert find_cycle({"a": {"b"}, "b": {"c"}, "c": set()}) is None


@pytest.mark.parametrize("rel", sorted(OUTSIDE_FORBIDDEN))
def test_outside_modules_respect_their_rule(rel):
    """product_fixtures_basic has no spec dependency; io_entries never imports fetch (design 11)."""
    path = SRC / rel
    if not path.is_file():
        assert not path.exists()  # not built yet: the row applies once the file exists
        return
    got = imported_modules(path.read_text(encoding="utf-8"))
    assert not {g for g in got if _allowed(g, OUTSIDE_FORBIDDEN[rel])}
