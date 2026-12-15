"""AST scan: no inline noise model outside ``satobs/noise/`` (phase-04 design section 6, KICKOFF non-negotiable 6).

Over ``src/satobs/**`` excluding the allowlist, flag (a) construction of ``IndependentPixelNoise`` or
``IndependentEpochs``, (b) ``DenseCovariance`` built from ``diag``, ``eye``, ``identity`` or a scalar ``sigma``, and
(c) a parameter annotated ``Optional[AbstractNoiseOperator]`` (or ``X | None``) that has a default. The allowlist is
``satobs/noise/**`` plus the test-support modules ``satobs/testing/noise_*.py`` (strategies and checkers build named
diagonals as subjects; tests may construct the named classes). A self-test expects exactly one finding per pattern
snippet and none for the clean snippets. Synthetic snippets only.
"""

import ast
import pathlib

import pytest

pytestmark = pytest.mark.unit

SRC = pathlib.Path(__file__).resolve().parents[3] / "src" / "satobs"
NAMED_DIAGONALS = ("IndependentPixelNoise", "IndependentEpochs")
OPERATOR_TYPES = ("AbstractNoiseOperator", "ComposedNoise")
DIAGONAL_BUILDERS = ("diag", "eye", "identity", "full", "ones", "diagflat")
SIGMA_NAMES = ("sigma", "sigma2", "sigma_sq", "variance_scalar")


def _name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _calls(node: ast.AST) -> list[str]:
    return [n for c in ast.walk(node) if isinstance(c, ast.Call) and (n := _name(c.func)) is not None]


def _is_dense_construction(call: ast.Call) -> bool:
    f = call.func
    if isinstance(f, ast.Name) and f.id == "DenseCovariance":
        return True
    return isinstance(f, ast.Attribute) and f.attr == "from_matrix" and _name(f.value) == "DenseCovariance"


def _dense_from_diagonal(call: ast.Call) -> bool:
    parts: list[ast.AST] = [*call.args, *(k.value for k in call.keywords)]
    for part in parts:
        if any(c in DIAGONAL_BUILDERS for c in _calls(part)):
            return True
        if any(isinstance(n, ast.Name) and n.id in SIGMA_NAMES for n in ast.walk(part)):
            return True
    return any(k.arg in SIGMA_NAMES for k in call.keywords)


def _mentions_operator(ann: ast.AST) -> bool:
    return any(_name(n) in OPERATOR_TYPES for n in ast.walk(ann) if isinstance(n, ast.Name | ast.Attribute))


def _is_optional(ann: ast.AST) -> bool:
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        ann = ast.parse(ann.value, mode="eval").body
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        sides = (ann.left, ann.right)
        return any(isinstance(s, ast.Constant) and s.value is None for s in sides) and any(
            _mentions_operator(s) for s in sides
        )
    if isinstance(ann, ast.Subscript) and _name(ann.value) == "Optional":
        return _mentions_operator(ann.slice)
    return False


def _optional_with_default(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    a = fn.args
    positional = [*a.posonlyargs, *a.args]
    pairs = list(zip(positional[len(positional) - len(a.defaults) :], a.defaults, strict=True))
    pairs += [(arg, d) for arg, d in zip(a.kwonlyargs, a.kw_defaults, strict=True) if d is not None]
    return [arg.arg for arg, _ in pairs if arg.annotation is not None and _is_optional(arg.annotation)]


def findings(source: str) -> list[str]:
    """Return one line per flagged construct in ``source``."""
    out: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            name = _name(node.func)
            if name in NAMED_DIAGONALS:
                out.append(f"line {node.lineno}: constructs {name}")
            elif _is_dense_construction(node) and _dense_from_diagonal(node):
                out.append(f"line {node.lineno}: DenseCovariance from a diagonal, identity or scalar sigma")
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            out += [
                f"line {node.lineno}: Optional operator parameter {p!r} has a default"
                for p in _optional_with_default(node)
            ]
    return out


def _allowed(path: pathlib.Path) -> bool:
    rel = path.relative_to(SRC)
    return rel.parts[0] == "noise" or (rel.parts[0] == "testing" and rel.name.startswith("noise_"))


def scan_tree(root: pathlib.Path = SRC) -> dict[str, list[str]]:
    """Return ``{relative path: findings}`` over ``root`` outside the allowlist."""
    out: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*.py")):
        if root == SRC and _allowed(path):
            continue
        found = findings(path.read_text(encoding="utf-8"))
        if found:
            out[str(path.relative_to(root))] = found
    return out


PATTERNS = {
    "pixel": "x = IndependentPixelNoise(variance=v, justification='j')",
    "epochs": "x = noise.IndependentEpochs(variance=v, justification='j')",
    "dense_diag": "x = DenseCovariance.from_matrix(jnp.diag(v), terms=())",
    "dense_eye": "x = DenseCovariance(matrix=sigma * jnp.eye(3), chol=c, terms=())",
    "dense_sigma": "x = DenseCovariance.from_matrix(m, terms=(), sigma=0.1)",
    "optional_default": "def f(noise: Optional[AbstractNoiseOperator] = None): ...",
    "union_default": "def f(*, noise: 'AbstractNoiseOperator | None' = None): ...",
    "pipe_default": "def f(noise: ComposedNoise | None = None): ...",
}
CLEAN = {
    "required_operator": "def f(noise: AbstractNoiseOperator): ...",
    "optional_other": "def f(x: int | None = None): ...",
    "optional_operator_no_default": "def f(noise: AbstractNoiseOperator | None): ...",
    "dense_from_data": "x = DenseCovariance.from_matrix(estimated, terms=('turbulent_atmosphere',))",
    "other_diag": "y = jnp.diag(v)",
}


@pytest.mark.parametrize("name", sorted(PATTERNS))
def test_self_test_one_finding_per_pattern(name: str):
    """Each pattern snippet yields exactly one finding."""
    assert len(findings(PATTERNS[name])) == 1, findings(PATTERNS[name])


@pytest.mark.parametrize("name", sorted(CLEAN))
def test_self_test_clean_snippets_have_no_finding(name: str):
    """Clean snippets (required operator, unrelated optional, data-built dense) yield nothing."""
    assert findings(CLEAN[name]) == []


def test_scan_tree_reports_a_planted_violation(tmp_path: pathlib.Path):
    """A file outside the allowlist that constructs a named diagonal is reported by the tree scan."""
    (tmp_path / "bad.py").write_text(PATTERNS["pixel"], encoding="utf-8")
    (tmp_path / "good.py").write_text(CLEAN["required_operator"], encoding="utf-8")
    assert list(scan_tree(tmp_path)) == ["bad.py"]


def test_allowlist_is_noise_and_noise_test_support():
    """The allowlist covers ``noise/`` and ``testing/noise_*.py`` only."""
    assert _allowed(SRC / "noise" / "dense.py")
    assert _allowed(SRC / "testing" / "noise_strategies_sumcov.py")
    assert not _allowed(SRC / "testing" / "scenes.py")
    assert not _allowed(SRC / "obs" / "stack.py")


def test_no_inline_noise_in_the_source_tree():
    """No module outside the allowlist builds an inline noise model."""
    assert scan_tree() == {}
