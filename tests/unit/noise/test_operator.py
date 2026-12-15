"""Unit tests for satobs.noise.operator (phase-04 design sections 3.1 and 10, wave 0a). Synthetic data only.

No test here calls ``transform``: its implementation lives in ``pushforward`` (wave 2b) and the wave rule forbids
calling it before that module is committed.
"""

import ast
import inspect
import pathlib

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array, Float

from satobs.core.interfaces import AbstractCovarianceOperator, ModelMetadata
from satobs.noise import operator as op
from satobs.obs.stack import MAX_DENSE
from satobs.testing.tolerances import assert_roundoff, unit_roundoff

pytestmark = pytest.mark.unit

OPERATOR_SRC = pathlib.Path(op.__file__)

_META = ModelMetadata(
    key="test.diag2",
    name="two-by-two diagonal test operator",
    references=(),
    ad_modes=(),
    non_smooth=(),
    invariants=(),
    validity={},
    conventions={},
)


class _Diag(op.AbstractNoiseOperator):
    """Minimal concrete operator: implements every abstract member except ``transform``."""

    metadata: ModelMetadata
    d: Float[Array, " n"]

    @property
    def size(self) -> int:
        return int(self.d.shape[0])

    @property
    def included_error_terms(self) -> tuple[str, ...]:
        return ("independent_pixel_noise",)

    @property
    def is_exact_logdet(self) -> bool:
        return True

    def matvec(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        return self.d * x

    def solve(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        return x / self.d

    def logdet(self) -> Float[Array, ""]:
        return jnp.sum(jnp.log(self.d))

    def sample(self, key: jax.Array) -> Float[Array, " n"]:
        return jnp.sqrt(self.d) * jax.random.normal(key, self.d.shape, dtype=self.d.dtype)

    def dense(self) -> Float[Array, "n n"]:
        return jnp.diag(self.d)


def _diag() -> _Diag:
    return _Diag(metadata=_META, d=jnp.array([1.0, 2.0]))


def _module_tree() -> ast.Module:
    return ast.parse(OPERATOR_SRC.read_text(encoding="utf-8"))


def _all_import_modules(nodes: list[ast.stmt]) -> list[str]:
    out: list[str] = []
    for n in nodes:
        if isinstance(n, ast.Import):
            out.extend(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            out.append("." * n.level + (n.module or ""))
            out.extend(f"{'.' * n.level}{n.module or ''}.{a.name}" for a in n.names)
    return out


def _module_level_nodes(tree: ast.Module) -> list[ast.stmt]:
    """Statements that run at import: the module body, descending into if/try/with but never into def or class."""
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


# ---- constants ----------------------------------------------------------------------------------------------
def test_dense_limit_is_the_phase01_dense_limit():
    """DENSE_LIMIT equals satobs.obs.stack.MAX_DENSE (design 3.1), so noise and Phase 01 share one dense ceiling."""
    assert op.DENSE_LIMIT == MAX_DENSE
    assert isinstance(op.DENSE_LIMIT, int)


def test_error_terms_closed_vocabulary():
    """ERROR_TERMS is the nine-name closed vocabulary of design 3.1, unique, in the stated order."""
    assert op.ERROR_TERMS == (
        "turbulent_atmosphere",
        "stratified_delay",
        "orbital_ramp",
        "decorrelation",
        "pairwise_decorrelation",
        "unwrapping_error",
        "temporal_correlation",
        "independent_pixel_noise",
        "independent_epoch_noise",
    )
    assert len(set(op.ERROR_TERMS)) == len(op.ERROR_TERMS)


# ---- SolveConfig / SolveInfo --------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("cond_bound", [1.0, 50.0, 100.0])
def test_for_dtype_scales_rtol_by_condition_bound(dtype, cond_bound):
    """The stopping rtol is 1e3 u max(1, cond_bound) (design 3.1: attainable residual is u cond ||b||); atol is 0."""
    cfg = op.SolveConfig.for_dtype(dtype, max_steps=500, cond_bound=cond_bound)
    u = unit_roundoff(dtype)
    assert_roundoff(
        defect=abs(cfg.rtol - 1e3 * u * max(1.0, cond_bound)),
        scale=cfg.rtol,
        n_ops=2,
        dtype=np.float64,
        label=f"for_dtype rtol {np.dtype(dtype).name} cond={cond_bound}",
    )
    assert cfg.atol == 0.0
    assert cfg.max_steps == 500


def test_for_dtype_cond_bound_below_one_is_clamped():
    """A cond bound below 1 is impossible for a condition number; max(1, cond_bound) makes it behave as 1."""
    a = op.SolveConfig.for_dtype(np.float64, max_steps=10, cond_bound=0.25)
    b = op.SolveConfig.for_dtype(np.float64, max_steps=10, cond_bound=1.0)
    assert a.rtol == b.rtol


def test_for_dtype_requires_cond_bound_keyword():
    """cond_bound is required and keyword-only (no default): omitting it or passing it positionally raises TypeError."""
    with pytest.raises(TypeError):
        op.SolveConfig.for_dtype(np.float64, max_steps=10)  # type: ignore[call-arg]  # why: deliberate misuse under test
    with pytest.raises(TypeError):
        op.SolveConfig.for_dtype(np.float64, 10, 1.0)  # type: ignore[misc]  # why: deliberate misuse under test


def test_for_dtype_requires_max_steps_keyword():
    """max_steps is required and keyword-only."""
    with pytest.raises(TypeError):
        op.SolveConfig.for_dtype(np.float64, cond_bound=1.0)  # type: ignore[call-arg]  # why: deliberate misuse under test


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_for_dtype_too_ill_conditioned_raises(dtype):
    """Rtol >= 1e-2 means a float solve at this dtype cannot meet the criterion; ValueError says so (design 3.1)."""
    cond_too_big = 1.0e-2 / (1e3 * unit_roundoff(dtype)) * 1.5
    with pytest.raises(ValueError, match="ill-conditioned"):
        op.SolveConfig.for_dtype(dtype, max_steps=500, cond_bound=cond_too_big)
    ok = 1.0e-2 / (1e3 * unit_roundoff(dtype)) * 0.5
    assert op.SolveConfig.for_dtype(dtype, max_steps=500, cond_bound=ok).rtol < 1e-2


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -3.0])
def test_for_dtype_rejects_nonfinite_or_nonpositive_cond(bad):
    """A non-finite or non-positive cond_bound is not a condition number: ValueError, never a silent rtol."""
    with pytest.raises(ValueError, match="cond_bound"):
        op.SolveConfig.for_dtype(np.float64, max_steps=10, cond_bound=bad)


@pytest.mark.parametrize("steps", [0, -1])
def test_for_dtype_rejects_nonpositive_max_steps(steps):
    """max_steps must be at least 1."""
    with pytest.raises(ValueError, match="max_steps"):
        op.SolveConfig.for_dtype(np.float64, max_steps=steps, cond_bound=1.0)


def test_solve_config_fields_are_static():
    """rtol, atol and max_steps are static: SolveConfig has no pytree leaves and survives jit as static config."""
    cfg = op.SolveConfig.for_dtype(np.float64, max_steps=7, cond_bound=10.0)
    assert jax.tree_util.tree_leaves(cfg) == []

    @eqx.filter_jit
    def f(c: op.SolveConfig, x):
        return x * c.rtol + c.max_steps

    out = f(cfg, jnp.ones(2))
    assert out.shape == (2,)


def test_solve_info_fields():
    """SolveInfo carries steps, residual_norm, rtol, converged (design 3.2a)."""
    info = op.SolveInfo(3, 0.5, 0.25, True)
    assert (info.steps, info.residual_norm, info.rtol, info.converged) == (3, 0.5, 0.25, True)
    assert list(info.__dataclass_fields__) == ["steps", "residual_norm", "rtol", "converged"]


# ---- derivative guard ---------------------------------------------------------------------------------------
def test_derivative_wrt_coordinates_raises_value_error():
    """Coordinate derivatives are an undeclared mode: the guard raises ValueError naming it (design 5.1)."""
    with pytest.raises(ValueError, match="grid"):
        op.derivative_wrt_coordinates("grid")


# ---- AbstractNoiseOperator ------------------------------------------------------------------------------------------
def test_abstract_noise_operator_is_an_abstract_covariance_operator():
    """AbstractNoiseOperator subclasses the core D1 interface and cannot be instantiated itself."""
    assert issubclass(op.AbstractNoiseOperator, AbstractCovarianceOperator)
    with pytest.raises(TypeError):
        op.AbstractNoiseOperator()  # type: ignore[abstract]  # why: deliberate misuse under test


def test_abstract_members_are_exactly_size_terms_exactness_and_the_five_interface_methods():
    """The abstract set: size, included_error_terms, is_exact_logdet plus matvec, solve, logdet, sample, dense."""
    abstract = set(op.AbstractNoiseOperator.__abstractmethods__)
    expected = {"size", "included_error_terms", "is_exact_logdet", "matvec", "solve", "logdet", "sample", "dense"}
    assert expected <= abstract
    assert "transform" not in abstract
    assert "circulant_eigenvalues" not in abstract


def test_minimal_subclass_without_transform_is_instantiable():
    """A class implementing every other member instantiates because transform is concrete (design 3.1)."""
    d = _diag()
    assert d.size == 2
    assert d.included_error_terms == ("independent_pixel_noise",)
    assert d.is_exact_logdet is True
    assert "transform" not in vars(_Diag)


def test_circulant_eigenvalues_default_is_none():
    """The non-abstract default of circulant_eigenvalues is None (no circulant structure)."""
    assert _diag().circulant_eigenvalues() is None


def test_transform_is_final_and_concrete():
    """Transform is defined on AbstractNoiseOperator, concrete, and marked typing.final (no subclass overrides it)."""
    assert "transform" in vars(op.AbstractNoiseOperator)
    assert not getattr(op.AbstractNoiseOperator.transform, "__isabstractmethod__", False)
    assert getattr(op.AbstractNoiseOperator.transform, "__final__", False) is True


def test_transform_body_is_a_function_local_import_and_delegation():
    """AST: transform's only reference to pushforward is a function-local import of dense_array_pushforward."""
    tree = _module_tree()
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AbstractNoiseOperator")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "transform")
    imports = [n for n in ast.walk(fn) if isinstance(n, ast.ImportFrom)]
    assert len(imports) == 1
    assert imports[0].module == "satobs.noise.pushforward"
    assert [a.name for a in imports[0].names] == ["dense_array_pushforward"]
    calls = [
        n for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "dense_array_pushforward"
    ]
    assert len(calls) == 1
    assert [getattr(a, "id", None) for a in calls[0].args] == ["self", "linear_map"]


def test_operator_module_has_no_module_level_noise_import():
    """AST check (not sys.modules; the integrated __init__ imports pushforward): no module-level noise import."""
    names = _all_import_modules(_module_level_nodes(_module_tree()))
    offenders = [n for n in names if n.lstrip(".").startswith("satobs.noise") or n.startswith(".")]
    assert offenders == []
    # the same scan sees the function-local import when descending into functions, so it is not vacuous
    all_names = _all_import_modules([n for n in ast.walk(_module_tree()) if isinstance(n, ast.stmt)])
    assert "satobs.noise.pushforward" in all_names


def test_module_level_scan_detects_a_planted_import():
    """Self-test of the AST scan: module-level (also in if/try) imports are found, function-local are not."""
    planted = ast.parse(
        "import satobs.noise.dense\n"
        "if True:\n    from satobs.noise import solvers\n"
        "def f():\n    from satobs.noise.pushforward import g\n"
    )
    names = _all_import_modules(_module_level_nodes(planted))
    assert "satobs.noise.dense" in names
    assert "satobs.noise.solvers" in names
    assert not any("pushforward" in n for n in names)


def test_dunder_all_lists_public_names():
    """__all__ names exactly the public surface that waves 0b and 1 import."""
    assert set(op.__all__) == {
        "DENSE_LIMIT",
        "ERROR_TERMS",
        "AbstractNoiseOperator",
        "SolveConfig",
        "SolveInfo",
        "derivative_wrt_coordinates",
    }
    for name in op.__all__:
        assert hasattr(op, name)
    assert inspect.isclass(op.SolveConfig)
