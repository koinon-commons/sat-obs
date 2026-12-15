"""Acyclic import graph of satobs.noise (phase-04 design section 10, module import table). Synthetic data only.

Parses every ``satobs/noise/*.py`` with ``ast``, builds the MODULE-LEVEL import graph (function-local imports create no
edge) and asserts it is acyclic, that no module imports a module of a later or equal sub-wave, and that each module's
module-level noise imports are a subset of the table of the design. ``noise/__init__.py`` is the conductor's integration
file (re-exports) and is not a node.
"""

import ast
import pathlib

import pytest

import satobs.noise

pytestmark = pytest.mark.unit

NOISE_DIR = pathlib.Path(satobs.noise.__file__).parent

# Sub-wave of each module (design section 10 table), in dependency order.
ORDER = ("0a", "0b", "1a", "1b", "1c", "2a", "2b", "3a", "3b")
SUBWAVE = {
    "operator": "0a",
    "linear_map": "0b",
    "solvers": "0b",
    "dense": "1a",
    "grouping": "1a",
    "turbulence": "1a",
    "decorrelation": "1a",
    "kronecker": "1b",
    "lowrank": "1b",
    "unwrap": "1b",
    "ramp": "1c",
    "stratified": "1c",
    "temporal": "1c",
    "sumcov": "2a",
    "arraymap": "2a",
    "pushforward": "2b",
    "compose": "3a",
    "estimate": "3a",
}
# Declared module-level imports within satobs.noise (the table is the test's data).
DECLARED = {
    "operator": set(),
    "linear_map": set(),
    "solvers": {"operator"},
    "dense": {"operator"},
    "grouping": set(),
    "turbulence": {"operator", "solvers"},
    "decorrelation": {"operator"},
    "kronecker": {"operator"},
    "lowrank": {"operator", "linear_map"},
    "unwrap": {"operator"},
    "ramp": {"lowrank"},
    "stratified": {"lowrank"},
    "temporal": {"operator", "kronecker"},
    "sumcov": {"operator", "solvers"},
    "arraymap": {"linear_map", "grouping"},
    "pushforward": {"operator", "linear_map", "solvers", "arraymap"},
    "compose": {"operator", "kronecker", "lowrank", "sumcov", "decorrelation"},
    "estimate": {"turbulence", "dense", "lowrank", "pushforward"},
}


def _rank(module: str) -> int | None:
    """Rank of a module; ``_entries_<m>`` shares the sub-wave of ``<m>``; unknown names give None."""
    base = module[len("_entries_") :] if module.startswith("_entries_") else module
    sw = SUBWAVE.get(base)
    return None if sw is None else ORDER.index(sw)


def _module_level_stmts(tree: ast.Module) -> list[ast.stmt]:
    out: list[ast.stmt] = []
    stack: list[ast.stmt] = list(tree.body)
    while stack:
        n = stack.pop()
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        out.append(n)
        for field in ("body", "orelse", "finalbody"):
            stack.extend(getattr(n, field, []) or [])
        for h in getattr(n, "handlers", []) or []:
            stack.extend(h.body)
    return out


def noise_imports(source: str, noise_modules: set[str]) -> set[str]:
    """Return the set of satobs.noise modules imported at module level in ``source``."""
    found: set[str] = set()
    for n in _module_level_stmts(ast.parse(source)):
        if isinstance(n, ast.Import):
            for a in n.names:
                parts = a.name.split(".")
                if a.name.startswith("satobs.noise.") and parts[2] in noise_modules:
                    found.add(parts[2])
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module is not None:
            if n.module == "satobs.noise":
                found.update(a.name for a in n.names if a.name in noise_modules)
            elif n.module.startswith("satobs.noise."):
                m = n.module.split(".")[2]
                if m in noise_modules:
                    found.add(m)
    return found


def find_cycle(graph: dict[str, set[str]]) -> list[str] | None:
    """Return a cycle as a node list, or None when the graph is acyclic (iterative DFS, white/grey/black)."""
    state: dict[str, int] = {}
    for root in graph:
        if state.get(root, 0):
            continue
        path: list[str] = []
        stack: list[tuple[str, list[str]]] = [(root, sorted(graph.get(root, ())))]
        state[root] = 1
        path.append(root)
        while stack:
            node, todo = stack[-1]
            if not todo:
                state[node] = 2
                path.pop()
                stack.pop()
                continue
            nxt = todo.pop()
            s = state.get(nxt, 0)
            if s == 1:
                return [*path[path.index(nxt) :], nxt]
            if s == 0:
                state[nxt] = 1
                path.append(nxt)
                stack.append((nxt, sorted(graph.get(nxt, ()))))
    return None


def _module_names() -> set[str]:
    return {p.stem for p in NOISE_DIR.glob("*.py") if p.stem != "__init__"}


def _graph() -> dict[str, set[str]]:
    names = _module_names()
    return {
        p.stem: noise_imports(p.read_text(encoding="utf-8"), names)
        for p in sorted(NOISE_DIR.glob("*.py"))
        if p.stem != "__init__"
    }


def test_operator_module_is_present():
    """Wave 0a: operator.py exists, so the graph below is not empty."""
    assert "operator" in _graph()


def test_graph_is_acyclic():
    """The module-level import graph of satobs.noise has no cycle (design section 10)."""
    graph = _graph()
    assert find_cycle(graph) is None, f"import cycle: {find_cycle(graph)}"


def test_no_import_of_a_later_or_equal_subwave():
    """A module imports only modules of a strictly earlier sub-wave (design section 10 rule inside a wave)."""
    bad: list[str] = []
    for mod, imported in _graph().items():
        r = _rank(mod)
        if r is None:
            continue
        for dep in imported:
            if mod.startswith("_entries_") and dep == mod[len("_entries_") :]:
                continue  # an entries fragment must import the very module whose entries it declares
            rd = _rank(dep)
            if rd is not None and rd >= r:
                bad.append(f"{mod} ({ORDER[r]}) imports {dep} ({ORDER[rd]})")
    assert bad == []


def test_imports_are_a_subset_of_the_design_table():
    """Each table module's module-level noise imports are within the declared set of the design table."""
    bad = {m: sorted(i - DECLARED[m]) for m, i in _graph().items() if m in DECLARED and i - DECLARED[m]}
    assert bad == {}


def test_every_module_on_disk_is_in_the_table():
    """A new noise module must be added to the design table and this data; _entries_* follow their module."""
    unknown = sorted(m for m in _module_names() if _rank(m) is None)
    assert unknown == []


def test_table_declared_imports_respect_subwave_order():
    """The table data is consistent: declared imports are of strictly earlier sub-waves and acyclic."""
    for mod, deps in DECLARED.items():
        for d in deps:
            assert SUBWAVE[d] != SUBWAVE[mod] and ORDER.index(SUBWAVE[d]) < ORDER.index(SUBWAVE[mod]), (mod, d)
    assert find_cycle({m: set(d) for m, d in DECLARED.items()}) is None
    assert set(DECLARED) == set(SUBWAVE)


# ---- self-tests of the machinery ----------------------------------------------------------------------------
def test_find_cycle_detects_a_cycle_and_accepts_a_dag():
    """Self-test: a three-node cycle is reported, a diamond DAG is not."""
    assert find_cycle({"a": {"b"}, "b": {"c"}, "c": {"a"}}) is not None
    assert find_cycle({"a": {"b", "c"}, "b": {"d"}, "c": {"d"}, "d": set()}) is None
    assert find_cycle({"a": {"a"}}) is not None


def test_noise_imports_ignores_function_local_and_finds_module_level():
    """Self-test: function-local imports make no edge; module-level (incl. inside if/try) and from-package forms do."""
    names = {"dense", "solvers", "pushforward", "operator"}
    src = (
        "from satobs.noise.operator import X\n"
        "from satobs.noise import solvers\n"
        "try:\n    import satobs.noise.dense\nexcept ImportError:\n    pass\n"
        "def f():\n    from satobs.noise.pushforward import g\n"
    )
    assert noise_imports(src, names) == {"operator", "solvers", "dense"}
