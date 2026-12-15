"""Unit tests of the Phase 04 invariant checkers (``testing.noise_checks``): each fails on a broken subject.

Laws: design phase-04 section 5.3. ``_Fake`` is a test-local operator whose matrix, inverse, log-determinant shift and
sampler can each be broken separately; the healthy fake passes every checker (so a failure of a broken one is the
planted fault, not a defect of the harness), and each planted fault must be rejected by the checker that claims it.
Synthetic data only, fixed keys.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy, hypothesis and equinox signatures (docs/decisions/tooling.md)
from __future__ import annotations

from typing import Any, ClassVar, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from satobs.core.interfaces import ModelMetadata
from satobs.noise.dense import noise_conventions
from satobs.noise.operator import AbstractNoiseOperator
from satobs.testing import noise_checks
from satobs.testing.noise_checks import NOISE_CATALOG, NOISE_NAMES
from satobs.testing.tolerances import N_SIGMA, ToleranceError

pytestmark = pytest.mark.unit

_REJECT = (AssertionError, ToleranceError)
_N = 6
_KEY = jax.random.key(20260401)


class _Subject(NamedTuple):
    operator: Any
    inputs: dict[str, Any]
    cond: float


class _Fake(AbstractNoiseOperator):
    """Operator with independently breakable pieces; healthy when ``inverse = C^-1``, ``chol chol^T = C``."""

    matrix: Any
    inverse: Any
    chol: Any
    logdet_shift: float = eqx.field(static=True, default=0.0)
    solve_flaw: str = eqx.field(static=True, default="none")  # none | unit_vector | sparse
    sample_flaw: str = eqx.field(static=True, default="none")  # none | shape | ignores_key
    metadata: ClassVar[ModelMetadata] = ModelMetadata(  # pyright: ignore[reportIncompatibleVariableOverride]
        key="test.fake",
        name="Breakable test operator",
        references=(),
        ad_modes=(),
        non_smooth=(),
        invariants=("covariance_spd", "operator_consistency", "covariance_transform"),
        validity={},
        conventions=noise_conventions(),
    )

    @property
    def size(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def included_error_terms(self) -> tuple[str, ...]:
        return ()

    @property
    def is_exact_logdet(self) -> bool:
        return True

    def matvec(self, x: Any) -> Any:
        return self.matrix @ x

    def solve(self, x: Any) -> Any:
        y = self.inverse @ x
        nnz = jnp.count_nonzero(x)
        if self.solve_flaw == "unit_vector":
            return jnp.where(nnz == 1, 0.5 * y, y)
        if self.solve_flaw == "sparse":
            return jnp.where(nnz <= 2, 0.9 * y, y)
        return y

    def logdet(self) -> Any:
        return jnp.linalg.slogdet(self.matrix)[1] + self.logdet_shift

    def sample(self, key: Any) -> Any:
        if self.sample_flaw == "ignores_key":
            key = jax.random.key(0)
        z = jax.random.normal(key, (self.size,), dtype=self.matrix.dtype)
        out = self.chol @ z
        return jnp.concatenate([out, out[:1]]) if self.sample_flaw == "shape" else out

    def dense(self) -> Any:
        return self.matrix


def _spd(seed: int = 0, n: int = _N, lo: float = 0.5, hi: float = 8.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    w = np.linspace(lo, hi, n)
    a = (q * w) @ q.T
    return 0.5 * (a + a.T)


def _fake(c: np.ndarray, **kw: Any) -> _Fake:
    inv = kw.pop("inverse", np.linalg.inv(c))
    chol = kw.pop("chol", np.linalg.cholesky(0.5 * (c + c.T)) if np.all(np.linalg.eigvalsh(0.5 * (c + c.T)) > 0) else c)
    return _Fake(matrix=jnp.asarray(c), inverse=jnp.asarray(inv), chol=jnp.asarray(chol), **kw)


def _subject(op: Any) -> _Subject:
    return _Subject(op, {"key": _KEY}, 1.0)


def test_catalog_names_and_no_placeholders():
    """The three names exist, none is a placeholder, and the Phase 01 CATALOG still has them as placeholders."""
    from satobs.testing.invariants import CATALOG

    assert tuple(NOISE_CATALOG) == NOISE_NAMES == ("covariance_spd", "operator_consistency", "covariance_transform")
    for n in NOISE_NAMES:
        with pytest.raises(NotImplementedError):
            CATALOG[n](None)


# ------------------------------------------------------------------------------------------------ covariance_spd


def test_spd_accepts_a_healthy_subject_and_returns_magnitudes():
    """A healthy subject passes and the checker reports its magnitudes."""
    out = NOISE_CATALOG["covariance_spd"](_subject(_fake(_spd())))
    assert out["asymmetry"] == 0.0
    assert out["min_eigenvalue"] > 0.0
    assert out["max_abs_z"] <= N_SIGMA


def test_spd_rejects_a_non_symmetric_matrix():
    """A matrix with a symmetry defect far above round-off is rejected."""
    c = _spd()
    c = c + 1.0e-3 * np.triu(np.ones_like(c), 1)
    with pytest.raises(_REJECT, match="symmetry"):
        NOISE_CATALOG["covariance_spd"](_subject(_fake(c, inverse=np.eye(_N), chol=np.eye(_N))))


def test_spd_rejects_a_non_psd_matrix():
    """A symmetric matrix with a negative eigenvalue is rejected."""
    c = _spd()
    w, v = np.linalg.eigh(c)
    w[0] = -0.25
    bad = (v * w) @ v.T
    with pytest.raises(_REJECT, match="positive"):
        NOISE_CATALOG["covariance_spd"](_subject(_fake(0.5 * (bad + bad.T), inverse=np.eye(_N), chol=np.eye(_N))))


def test_spd_rejects_a_sampler_with_the_wrong_covariance():
    """A sampler whose factor is 1.2 times the true one fails the sample-covariance test."""
    c = _spd()
    with pytest.raises(_REJECT, match="sample covariance"):
        NOISE_CATALOG["covariance_spd"](_subject(_fake(c, chol=1.2 * np.linalg.cholesky(c))))


def test_spd_rejects_nonzero_entries_off_the_declared_support():
    """An operator claiming a support that excludes a nonzero row is rejected."""

    class _Supported(NamedTuple):
        operator: Any
        inputs: dict[str, Any]
        cond: float

    c = _spd()
    sup = np.ones(_N, dtype=bool)
    sup[-1] = False  # claims the last row is off support although it is not zero

    class _Claims(_Fake):
        support: Any = None

    op = _Claims(
        matrix=jnp.asarray(c),
        inverse=jnp.asarray(np.linalg.inv(c)),
        chol=jnp.asarray(np.linalg.cholesky(c)),
        support=jnp.asarray(sup),
    )
    with pytest.raises(_REJECT, match="support"):
        NOISE_CATALOG["covariance_spd"](_Supported(op, {"key": _KEY}, 1.0))


def test_module_has_no_unimplemented_checker():
    """No ``NOISE_CATALOG`` function raises ``NotImplementedError`` on a healthy subject."""
    sub = _subject(_fake(_spd()))
    for name in ("covariance_spd",):
        NOISE_CATALOG[name](sub)
    assert noise_checks.SAMPLE_DRAWS == 2000


# ------------------------------------------------------------------------------------------ operator_consistency


def test_consistency_accepts_a_healthy_subject_and_returns_magnitudes():
    """A healthy subject passes and the checker reports its magnitudes."""
    out = NOISE_CATALOG["operator_consistency"](_subject(_fake(_spd())))
    assert set(out) >= {"matvec_defect", "solve_forward_defect", "solve_residual", "logdet_defect"}
    assert all(v >= 0.0 for v in out.values())


def test_consistency_rejects_a_matvec_that_differs_from_dense():
    """A matvec inconsistent with dense() is rejected."""

    class _Skew(_Fake):
        def dense(self) -> Any:
            return self.matrix + 1.0e-3 * jnp.eye(self.size)

    c = _spd()
    op = _Skew(matrix=jnp.asarray(c), inverse=jnp.asarray(np.linalg.inv(c)), chol=jnp.asarray(np.linalg.cholesky(c)))
    with pytest.raises(_REJECT, match="matvec"):
        NOISE_CATALOG["operator_consistency"](_subject(op))


def test_consistency_rejects_a_solve_that_is_not_the_inverse_of_matvec():
    """A solve off by a relative 1e-3 from the inverse is rejected."""
    c = _spd()
    with pytest.raises(_REJECT, match="solve"):
        NOISE_CATALOG["operator_consistency"](_subject(_fake(c, inverse=1.001 * np.linalg.inv(c))))


@pytest.mark.parametrize("flaw", ["unit_vector", "sparse"])
def test_consistency_rejects_a_solve_wrong_only_on_unit_and_sparse_right_hand_sides(flaw: str):
    """A solve that is right on dense right-hand sides but wrong on a unit vector or a sparse one is caught."""
    with pytest.raises(_REJECT, match="solve"):
        NOISE_CATALOG["operator_consistency"](_subject(_fake(_spd(), solve_flaw=flaw)))


def test_consistency_rejects_a_wrong_logdet():
    """A log-determinant shifted by 1e-3 is rejected."""
    with pytest.raises(_REJECT, match="logdet"):
        NOISE_CATALOG["operator_consistency"](_subject(_fake(_spd(), logdet_shift=1.0e-3)))


@pytest.mark.parametrize("flaw", ["shape", "ignores_key"])
def test_consistency_rejects_a_sampler_with_wrong_shape_or_ignoring_its_key(flaw: str):
    """A sampler of the wrong shape, or one that ignores its key, is rejected."""
    with pytest.raises(_REJECT, match="sample"):
        NOISE_CATALOG["operator_consistency"](_subject(_fake(_spd(), sample_flaw=flaw)))


def test_consistency_iterative_path_uses_backward_and_forward_error():
    """An operator with a ``solve_config`` is held to rtol: a solve off by 10 rtol fails, one within rtol passes."""
    from satobs.noise.operator import SolveConfig

    cfg = SolveConfig.for_dtype("float64", max_steps=50, cond_bound=10.0)

    class _Cg(_Fake):
        solve_config: SolveConfig = cfg
        scale: float = eqx.field(static=True, default=0.0)

        def solve(self, x: Any) -> Any:
            return (1.0 + self.scale) * (self.inverse @ x)

        def solve_with_info(self, x: Any) -> Any:  # marks the operator as an iterative path
            return self.solve(x), None

    c = _spd()
    mk = lambda s: _Cg(  # noqa: E731
        matrix=jnp.asarray(c),
        inverse=jnp.asarray(np.linalg.inv(c)),
        chol=jnp.asarray(np.linalg.cholesky(c)),
        scale=s,
    )
    NOISE_CATALOG["operator_consistency"](_subject(mk(0.1 * cfg.rtol)))
    with pytest.raises(_REJECT, match="solve"):
        NOISE_CATALOG["operator_consistency"](_subject(mk(100.0 * cfg.rtol)))


# ------------------------------------------------------------------------------------------ covariance_transform


def _wrapped(dense: Any) -> _Fake:
    return _Fake(
        matrix=dense, inverse=dense, chol=dense
    )  # an operator (the annotated return of transform) with this matrix


def _omits_a_factor(op: Any, mat: Any) -> _Fake:
    """Return a pushforward result whose dense matrix is ``M C`` cut to square: the factor ``M^T`` is omitted."""
    return _wrapped((jnp.asarray(mat) @ op.dense())[:, : jnp.shape(mat)[0]])


def test_transform_accepts_a_healthy_subject_for_every_transform():
    """A healthy subject passes for all six Phase 01 transforms in both routes."""
    out = NOISE_CATALOG["covariance_transform"](_subject(_fake(_spd())))
    assert out["n_transforms"] == 6
    assert out["dense_route_defect"] >= 0.0
    assert out["stack_route_defect"] >= 0.0


def test_transform_rejects_a_dense_route_that_omits_one_factor_of_m(monkeypatch: pytest.MonkeyPatch):
    """A dense-route transform that omits the factor M^T is rejected."""
    import satobs.noise.pushforward as pushforward

    monkeypatch.setattr(pushforward, "dense_array_pushforward", _omits_a_factor)
    with pytest.raises(_REJECT, match="dense route"):
        NOISE_CATALOG["covariance_transform"](_subject(_fake(_spd())))


def test_transform_rejects_a_stack_route_that_omits_one_factor_of_m(monkeypatch: pytest.MonkeyPatch):
    """A stack-route transform that omits the factor M^T is rejected."""

    def wrong(op: Any, transform: Any, spec: Any, **_: Any) -> Any:
        return _omits_a_factor(op, transform.matrix(spec))

    monkeypatch.setattr(noise_checks, "transform_by_stack_transform", wrong)
    with pytest.raises(_REJECT, match="stack route"):
        NOISE_CATALOG["covariance_transform"](_subject(_fake(_spd())))


def test_transform_rejects_nonzero_entries_in_a_row_where_m_is_zero(monkeypatch: pytest.MonkeyPatch):
    """The reference rows of ReferencePoint and ReferenceEpoch are exactly zero; a leak into them is caught."""
    import satobs.noise.pushforward as pushforward

    def leaks(op: Any, mat: Any) -> _Fake:
        m = jnp.asarray(mat)
        return _wrapped(m @ op.dense() @ m.T + 1.0e-30 * jnp.ones((m.shape[0], m.shape[0])))

    monkeypatch.setattr(pushforward, "dense_array_pushforward", leaks)
    with pytest.raises(_REJECT, match="where M is zero"):
        NOISE_CATALOG["covariance_transform"](_subject(_fake(_spd())))


# ------------------------------------------------------------------------------------------ the committed operators


def _committed_cases() -> list[tuple[str, str]]:
    """Return ``(invariant, key)`` for every committed entry of kind covariance with a subject builder."""
    import importlib
    import pkgutil

    import satobs.noise as package

    subjects: dict[str, Any] = {}
    for info in pkgutil.iter_modules(package.__path__):
        if info.name.startswith("_entries_"):
            frag = info.name.removeprefix("_entries_")
            try:
                subjects.update(importlib.import_module(f"satobs.testing.noise_strategies_{frag}").SUBJECTS)
            except (ImportError, AttributeError):
                continue
    cases: list[tuple[str, str]] = []
    for info in pkgutil.iter_modules(package.__path__):
        if info.name.startswith("_entries_"):
            for entry in importlib.import_module(f"satobs.noise.{info.name}").ENTRIES:
                if entry.kind == "covariance" and entry.metadata.key in subjects:
                    cases.extend((n, entry.metadata.key) for n in NOISE_NAMES if n in entry.metadata.invariants)
    return sorted(cases, key=lambda c: (c[1], c[0]))


def _builder(key: str) -> Any:
    import importlib
    import pkgutil

    import satobs.noise as package

    for info in pkgutil.iter_modules(package.__path__):
        if info.name.startswith("_entries_"):
            mod = importlib.import_module(f"satobs.testing.noise_strategies_{info.name.removeprefix('_entries_')}")
            if key in getattr(mod, "SUBJECTS", {}):
                return mod.SUBJECTS[key]
    raise KeyError(key)


COMMITTED = _committed_cases()


def test_committed_cases_are_not_vacuous():
    """The parametrization below covers at least the ten committed covariance entries claiming all three names."""
    keys = {k for _, k in COMMITTED}
    assert len(keys) >= 10
    assert len(COMMITTED) == 3 * len(keys)


@pytest.mark.slow
@pytest.mark.parametrize(("name", "key"), COMMITTED, ids=[f"{n}-{k}" for n, k in COMMITTED])
@given(data=st.data())
def test_committed_operator_satisfies_its_claimed_invariant(name: str, key: str, data: st.DataObject) -> None:
    """Every committed covariance operator passes the checker of each invariant it claims, on drawn subjects."""
    NOISE_CATALOG[name](data.draw(_builder(key)(ad=False)))
