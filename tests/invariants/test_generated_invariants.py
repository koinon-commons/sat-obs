"""Generated invariant tests (P01-C02, C04, C05): registry-driven checkers, provenance label and construction scans.

Design phase-01 sections 5 and 7. Each claimed invariant is parametrized over
``satobs.registry.select(invariant=name)``; a name claimed by no entry fails at collection.
"""

import ast
import pathlib
from typing import Any

import jax.numpy as jnp
import pytest
from hypothesis import given
from hypothesis import strategies as st

from satobs.core.interfaces import DisplacementStack, Provenance, ProvenanceTag
from satobs.obs.provenance import describe
from satobs.obs.stack import ConcatEpochs, make_stack_spec
from satobs.registry import select
from satobs.testing import scenes
from satobs.testing.invariants import CATALOG
from satobs.testing.strategies import subjects

# The five invariants implemented in Phase 01 (design section 5); the other catalog names stay pending.
CLAIMED = (
    "los_unit_norm",
    "los_sign_roundtrip",
    "projection_linearity",
    "provenance_propagation",
    "reference_invariance",
)
_UNCLAIMED = [n for n in CLAIMED if not select(invariant=n)]
if _UNCLAIMED:  # collection-time failure: a claimed invariant must be declared by at least one registry entry
    raise RuntimeError(f"invariants claimed by no registry entry: {_UNCLAIMED}")

CASES = [(n, e) for n in CLAIMED for e in select(invariant=n)]
_IDS = [f"{n}-{e.metadata.key}" for n, e in CASES]


@pytest.mark.invariants
@pytest.mark.parametrize(("name", "entry"), CASES, ids=_IDS)
@given(data=st.data())
def test_invariant(name: str, entry: Any, data: st.DataObject) -> None:
    """Catalog checker for ``name`` holds for drawn subjects of every registry entry that declares it (design 5)."""
    CATALOG[name](data.draw(subjects(entry)))


@pytest.mark.invariants
def test_claimed_names_are_catalog_names() -> None:
    """Every claimed name is a catalog name and at least one registry entry claims it (design 5)."""
    for n in CLAIMED:
        assert n in CATALOG
    assert {n for n, _ in CASES} == set(CLAIMED)


# ---------------------------------------------------------------------------------------------- C04 provenance


@pytest.mark.invariants
@given(
    tag=st.sampled_from(list(ProvenanceTag)),
    products=st.lists(st.text(max_size=8), max_size=4).map(tuple),
    versions=st.lists(st.text(max_size=8), max_size=4).map(tuple),
    dates=st.lists(st.dates().map(lambda d: d.isoformat()), max_size=4).map(tuple),
)
def test_tagged_provenance_source_prefix(tag, products, versions, dates):
    """Non-negotiable 5: a test-label provenance is never confusable with a product source (section 6)."""
    p = scenes.tagged_provenance(tag, products, versions, dates)
    assert p.source.startswith("test-label:")
    assert p.tags == (tag,)


@pytest.mark.invariants
@given(config=st.text(min_size=1, max_size=12), kind=st.sampled_from(scenes.SOURCE_KINDS))
def test_synthetic_provenance_tag(config, kind):
    """synthetic_provenance always carries exactly the SYNTHETIC tag and a kind-prefixed source (section 6)."""
    p = scenes.synthetic_provenance(config, kind)
    assert p.tags == (ProvenanceTag.SYNTHETIC,)
    assert p.source == f"{kind}:{config}"
    assert not p.is_mixed


def _stack(epochs: tuple[float, ...], prov: Provenance) -> DisplacementStack:
    n = len(epochs)
    pixels = jnp.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    spec = make_stack_spec(pixels, jnp.asarray(epochs), jnp.ones((n, 3), dtype=bool), los_sign="toward_satellite")
    return DisplacementStack(values=jnp.zeros((n, 3)), spec=spec, provenance=prov)


@pytest.mark.invariants
def test_mixed_stack_provenance_reported():
    """Concatenating SYNTHETIC and MEASURED-tagged stacks is visibly MIXED, in either order (design 5, 6)."""
    syn = scenes.tagged_provenance(ProvenanceTag.SYNTHETIC, ("a",), ("1",), ("2020-01-01",))
    mea = scenes.tagged_provenance(ProvenanceTag.MEASURED, ("b",), ("2",), ("2020-01-13",))
    a, b = _stack((0.0, 1.0), syn), _stack((2.0, 3.0), mea)
    out = ConcatEpochs()(a, b)
    assert out.provenance.is_mixed
    assert describe(out.provenance) == "MIXED[SYNTHETIC, MEASURED]"
    assert out.provenance.tags == (ProvenanceTag.SYNTHETIC, ProvenanceTag.MEASURED)
    back = ConcatEpochs()(_stack((0.0, 1.0), mea), _stack((2.0, 3.0), syn))
    assert describe(back.provenance) == "MIXED[MEASURED, SYNTHETIC]"
    assert not ConcatEpochs()(a, _stack((2.0, 3.0), syn)).provenance.is_mixed


# ------------------------------------------------------------------------ C04 construction-site AST scan

ROOT = pathlib.Path(__file__).resolve().parents[2]
_PROV_FIELDS = frozenset({"tags", "products", "versions", "dates", "source"})  # Provenance fields
ALLOWED = ("src/satobs/core/interfaces.py", "src/satobs/testing/scenes.py", "src/satobs/io/")


def _is_prov(node: ast.AST) -> bool:
    return (isinstance(node, ast.Name) and node.id == "Provenance") or (
        isinstance(node, ast.Attribute) and node.attr == "Provenance"
    )


def _mentions_prov(node: ast.AST) -> bool:
    for n in ast.walk(node):
        ident = n.id if isinstance(n, ast.Name) else n.attr if isinstance(n, ast.Attribute) else ""
        if "provenance" in ident.lower():
            return True
    return False


def _touches_provenance(where: ast.AST) -> bool:
    return any(isinstance(n, ast.Attribute) and n.attr == "provenance" for n in ast.walk(where))


def _is_replace(f: ast.AST, replace_names: set[str]) -> bool:
    if isinstance(f, ast.Attribute):
        return f.attr == "replace" and isinstance(f.value, ast.Name) and f.value.id in ("dataclasses", "copy")
    return isinstance(f, ast.Name) and f.id in replace_names


def _find_violations(source: str) -> list[tuple[int, str]]:
    """Return (line, pattern) for every way of constructing or rewriting a Provenance in ``source``."""
    tree = ast.parse(source)
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    replace_names = {
        a.asname or a.name
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.module in ("dataclasses", "copy")
        for a in n.names
        if a.name == "replace"
    }
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "__new__" and _is_prov(node.value):
            found.append((node.lineno, "Provenance.__new__"))
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if _is_prov(f):
            found.append((node.lineno, "Provenance(...)"))
        elif (
            isinstance(f, ast.Attribute)
            and f.attr == "__new__"
            and not _is_prov(f.value)
            and any(_is_prov(a) for a in node.args)
        ):
            found.append((node.lineno, "object.__new__(Provenance)"))
        elif isinstance(f, ast.Call) and isinstance(f.func, ast.Name) and f.func.id == "type":
            if any(_mentions_prov(a) for a in f.args):
                found.append((node.lineno, "type(<provenance>)(...)"))
        elif isinstance(f, ast.Attribute) and f.attr == "__class__" and _mentions_prov(f.value):
            found.append((node.lineno, "<provenance>.__class__"))
        elif _is_replace(f, replace_names) and (
            any(k.arg == "provenance" or k.arg in _PROV_FIELDS for k in node.keywords)
            or any(_mentions_prov(a) for a in node.args[:1])
        ):
            found.append((node.lineno, "dataclasses.replace / copy.replace on provenance"))
        elif (isinstance(f, ast.Attribute) and f.attr == "tree_at") or (isinstance(f, ast.Name) and f.id == "tree_at"):
            where = node.args[0] if node.args else None
            if isinstance(where, ast.Name) and where.id in funcs:
                where = funcs[where.id]
            if where is not None and _touches_provenance(where):
                found.append((node.lineno, "eqx.tree_at on .provenance"))
    return found


SNIPPETS = {
    "Provenance(...)": "p = Provenance(tags=(), products=(), versions=(), dates=(), source='x')\n",
    "Provenance(...) via attribute": "p = interfaces.Provenance(source='x')\n",
    "Provenance.__new__": "p = Provenance.__new__(Provenance)\n",
    "object.__new__(Provenance)": "p = object.__new__(Provenance)\n",
    "type(<provenance>)(...)": "p = type(x.provenance)(tags=())\n",
    "<provenance>.__class__": "p = x.provenance.__class__(tags=())\n",
    "dataclasses.replace / copy.replace": "p = dataclasses.replace(x, source='y')\n",
    "from-imported replace": "from copy import replace\np = replace(x, source='y')\n",
    "eqx.tree_at on .provenance": "y = eqx.tree_at(lambda s: s.provenance, x, other)\n",
    "eqx.tree_at via named where": "def w(s):\n    return s.provenance\ny = eqx.tree_at(w, x, other)\n",
}


@pytest.mark.invariants
@pytest.mark.parametrize("label", list(SNIPPETS))
def test_provenance_scan_self_test(label):
    """Each pattern snippet (design section 7, extended forms) yields exactly one finding."""
    got = _find_violations(SNIPPETS[label])
    assert len(got) == 1, (label, got)


@pytest.mark.invariants
def test_provenance_scan_clean_code_not_flagged():
    """Reading provenance, tree_at on values, replace of other fields, type(x)(...) and the bare class are fine."""
    clean = (
        "z = dataclasses.replace(sub, instance_or_fn=f)\n"
        "y = eqx.tree_at(lambda s: s.values, x, v)\n"
        "p = x.provenance\nq = type(x)(1)\nr = Provenance\n"
    )
    assert _find_violations(clean) == []


@pytest.mark.invariants
def test_provenance_constructed_only_in_readers_and_generators():
    """Non-negotiable 5: Provenance is built only in core/interfaces.py, io/** and testing/scenes.py (src and tests)."""
    bad: list[str] = []
    files = [*(ROOT / "src" / "satobs").rglob("*.py"), *(ROOT / "tests").rglob("*.py")]
    assert files
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith(ALLOWED):
            continue
        bad += [f"{rel}:{line} {pat}" for line, pat in _find_violations(path.read_text(encoding="utf-8"))]
    assert not bad, bad


# ================================================================================ Phase 03 (appended, design 11 step 4)
# The forward models register in the parallel tuple FORWARD_ALL, their checkers in FORWARD_CATALOG: the Phase 01
# tests pin ``ALL`` at 18 entries and ``CATALOG`` placeholders (docs/decisions/gates.md, 2026-12-10).
import sys  # noqa: E402  # why: appended block follows existing executable statements (design phase-03 M7)

from satobs.registry.forward_entries import FORWARD_ALL  # noqa: E402  # why: appended block (M7)
from satobs.testing.forward_checks import FORWARD_CATALOG  # noqa: E402  # why: appended block (M7)
from satobs.testing.forward_strategies import forward_subjects  # noqa: E402  # why: appended block (M7)

FORWARD_CLAIMED = (
    "forward_symmetry",
    "forward_superposition",
    "projection_linearity",
    "reference_invariance",
    "provenance_propagation",
)
FORWARD_MIN_CASES = {
    "forward_symmetry": 5,
    "forward_superposition": 5,
    "projection_linearity": 1,
    "reference_invariance": 1,
    "provenance_propagation": 1,
}
FORWARD_CASES = [(n, e) for n in FORWARD_CLAIMED for e in select(entries=FORWARD_ALL, invariant=n)]
_FORWARD_SHORT = {
    n: sum(1 for m, _ in FORWARD_CASES if m == n)
    for n in FORWARD_CLAIMED
    if sum(1 for m, _ in FORWARD_CASES if m == n) < FORWARD_MIN_CASES[n]
}
if _FORWARD_SHORT:  # collection-time failure: fewer entries claim an invariant than the design lists
    raise RuntimeError(f"forward invariant cases below the designed minimum (found): {_FORWARD_SHORT}")


@pytest.mark.invariants
@pytest.mark.parametrize(("name", "entry"), FORWARD_CASES, ids=[f"{n}-{e.metadata.key}" for n, e in FORWARD_CASES])
@given(data=st.data())
def test_forward_invariant(name: str, entry: Any, data: st.DataObject) -> None:
    """Forward checker for ``name`` holds for drawn subjects of every forward entry that declares it (design 5)."""
    FORWARD_CATALOG[name](data.draw(forward_subjects(entry)))


@pytest.mark.invariants
def test_forward_claimed_names_are_catalog_names() -> None:
    """Every forward claimed name is a Phase 01 catalog name, has a forward checker and a declaring entry."""
    for n in FORWARD_CLAIMED:
        assert n in CATALOG and n in FORWARD_CATALOG
    assert {n for n, _ in FORWARD_CASES} == set(FORWARD_CLAIMED)


# Okada extras for P03-C03: re-exported so that ``-k "forward_symmetry or forward_superposition"`` selects them.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "harness"))
from sibling import load_sibling  # noqa: E402  # why: documented import route for sibling test modules (M6)

_OKADA_FORWARD = load_sibling("tests/invariants/okada_forward_cases.py")
_OKADA_TESTS = {k: v for k, v in vars(_OKADA_FORWARD).items() if k.startswith("test_")}
if len(_OKADA_TESTS) < 4:  # collection-time failure: the four functions of design section 7 (P03-C03)
    raise RuntimeError(f"okada_forward_cases.py defines {len(_OKADA_TESTS)} test functions; expected at least 4")
globals().update(_OKADA_TESTS)


# ================================================================== Phase 04 (appended, design 7 C01 and 10)
# The noise operators register in the parallel tuple NOISE_ALL, their checkers in NOISE_CATALOG: the Phase 01 tests pin
# ``ALL`` at 18 entries and ``CATALOG`` placeholders (docs/decisions/gates.md, 2026-12-10).
from satobs.registry.noise_entries import NOISE_ALL  # noqa: E402  # why: appended block (design phase-04 section 10)
from satobs.testing.noise_checks import NOISE_CATALOG  # noqa: E402  # why: appended block (design phase-04 section 10)
from satobs.testing.noise_strategies import noise_subjects  # noqa: E402  # why: appended block (design phase-04 section 10)

NOISE_CLAIMED = ("covariance_spd", "operator_consistency", "covariance_transform")
NOISE_MIN_CASES = 10  # ten covariance entries declare the invariants; noise.decorrelation has invariants=() (addendum)
NOISE_CASES = [(n, e) for n in NOISE_CLAIMED for e in select(entries=NOISE_ALL, invariant=n)]
_NOISE_BAD = {
    n: sum(1 for m, _ in NOISE_CASES if m == n)
    for n in NOISE_CLAIMED
    if sum(1 for m, _ in NOISE_CASES if m == n) != len(select(entries=NOISE_ALL, invariant=n))
    or sum(1 for m, _ in NOISE_CASES if m == n) < NOISE_MIN_CASES
}
if _NOISE_BAD:  # collection-time failure: an equality alone would pass vacuously when both sides are short
    raise RuntimeError(f"noise invariant cases below the designed minimum {NOISE_MIN_CASES} (found): {_NOISE_BAD}")


@pytest.mark.invariants
@pytest.mark.parametrize(("name", "entry"), NOISE_CASES, ids=[f"{n}-{e.metadata.key}" for n, e in NOISE_CASES])
@given(data=st.data())
def test_noise_invariant(name: str, entry: Any, data: st.DataObject) -> None:
    """Noise checker for ``name`` holds for drawn subjects of every noise entry that declares it (design 7, C01)."""
    NOISE_CATALOG[name](data.draw(noise_subjects(entry)))


@pytest.mark.invariants
def test_noise_claimed_names_are_catalog_names() -> None:
    """Every claimed noise name is a Phase 01 catalog name with a noise checker and a declaring entry."""
    for n in NOISE_CLAIMED:
        assert n in CATALOG and n in NOISE_CATALOG
    assert {n for n, _ in NOISE_CASES} == set(NOISE_CLAIMED)
