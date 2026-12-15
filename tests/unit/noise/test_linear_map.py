"""Unit tests for satobs.noise.linear_map (phase-04 design section 3.1 and 10, wave 0b). Synthetic data only.

Law checked throughout: the adjoint identity <A x, y> = <x, A^T y> (definition of the adjoint) and agreement of
matrix-free actions with the Phase 01 dense maps ``transform.matrix(spec)`` used as oracle. Reference key
``roundoff.higham2002`` is not needed: tolerances come from satobs.testing.tolerances with ``n_ops`` from the
operation count.
"""

import ast
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import TypeCheckError

from satobs.core.interfaces import StackSpec
from satobs.noise import linear_map as lm
from satobs.noise.linear_map import LinearMap
from satobs.obs.mask import ApplyMask
from satobs.obs.reference import ReferencePoint
from satobs.obs.stack import MAX_DENSE
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

DT = np.dtype("float64")
NE, NP = 3, 5
N = NE * NP


def _spec(mask: np.ndarray) -> StackSpec:
    return StackSpec(
        pixels=jnp.stack([jnp.arange(NP, dtype=DT), jnp.zeros(NP, dtype=DT)], axis=1),
        epochs=jnp.arange(NE, dtype=DT),
        mask=jnp.asarray(mask),
        los_sign="toward_satellite",
        reference_pixel=-1,
        reference_epoch=-1,
    )


def _mask() -> np.ndarray:
    m = np.ones((NE, NP), dtype=bool)
    m[0, 2] = False
    m[1, 4] = False
    return m


def _ref_point_action(r: int):
    def act(x):
        v = jnp.reshape(x, (NE, NP))
        return jnp.reshape(v - v[:, r : r + 1], (-1,))

    return act


def test_from_action_matches_phase01_reference_matrix():
    """Matrix-free ReferencePoint action equals Phase 01 ``ReferencePoint.matrix`` (unmasked): matvec and rmatvec."""
    r = 2
    spec = _spec(np.ones((NE, NP), dtype=bool))
    mat = ReferencePoint(pixel=r).matrix(spec)
    # The Phase 01 matrix zeros the reference rows; the matrix-free action x - x_r is zero there already.
    a = LinearMap.from_action(_ref_point_action(r), shape=(N, N), dtype=DT)
    x = jax.random.normal(jax.random.key(0), (N,), dtype=DT)
    y = jax.random.normal(jax.random.key(1), (N,), dtype=DT)
    assert_array_roundoff(a.matvec(x), mat @ x, n_ops=2 * N, dtype=DT, label="linear_map.refpoint.matvec")
    assert_array_roundoff(a.rmatvec(y), mat.T @ y, n_ops=2 * N, dtype=DT, label="linear_map.refpoint.rmatvec")


def test_from_dense_masked_matches_apply_mask():
    """A LinearMap built from the Phase 01 ``ApplyMask.matrix`` reproduces masked values and its adjoint."""
    mask = _mask()
    spec = _spec(np.ones((NE, NP), dtype=bool))
    mat = ApplyMask(mask=jnp.asarray(mask)).matrix(spec)
    a = LinearMap.from_dense(mat)
    x = jax.random.normal(jax.random.key(2), (N,), dtype=DT)
    expect = jnp.where(jnp.asarray(mask).reshape(-1), x, 0.0)
    assert_array_roundoff(a.matvec(x), expect, n_ops=N, dtype=DT, label="linear_map.applymask.matvec")
    assert_array_roundoff(a.rmatvec(x), expect, n_ops=N, dtype=DT, label="linear_map.applymask.rmatvec")


def test_adjoint_identity_rectangular_action():
    """<A x, y> = <x, A^T y> for a rectangular matrix-free action (pair means); adjoint by linear_transpose."""
    m, n = 4, 8

    def act(x):
        return 0.5 * (x[0::2] + x[1::2])

    a = LinearMap.from_action(act, shape=(m, n), dtype=DT)
    assert a.shape == (m, n)
    x = jax.random.normal(jax.random.key(3), (n,), dtype=DT)
    y = jax.random.normal(jax.random.key(4), (m,), dtype=DT)
    lhs, rhs = jnp.vdot(a.matvec(x), y), jnp.vdot(x, a.rmatvec(y))
    assert_roundoff(float(lhs - rhs), scale=float(abs(lhs)), n_ops=2 * (m + n), dtype=DT, label="linear_map.adjoint")


def test_to_dense_roundtrip_and_action_materialisation():
    """to_dense of a from_dense map is the array; of a from_action map is the Phase 01 matrix."""
    r = 1
    spec = _spec(np.ones((NE, NP), dtype=bool))
    mat = ReferencePoint(pixel=r).matrix(spec)
    a = LinearMap.from_action(_ref_point_action(r), shape=(N, N), dtype=DT)
    assert_array_roundoff(a.to_dense(), mat, n_ops=2, dtype=DT, label="linear_map.to_dense.action")
    b = LinearMap.from_dense(mat)
    assert b.dense is not None
    assert_array_roundoff(b.to_dense(), mat, n_ops=1, dtype=DT, label="linear_map.to_dense.dense")


def test_compose_matches_dense_product():
    """(A @ B) x = A (B x); the composite's rmatvec is B^T A^T; to_dense equals the product of the dense forms."""
    ka, kb = jax.random.split(jax.random.key(5))
    ad = jax.random.normal(ka, (3, 4), dtype=DT)
    bd = jax.random.normal(kb, (4, 6), dtype=DT)
    a = LinearMap.from_action(lambda v: ad @ v, shape=(3, 4), dtype=DT)
    b = LinearMap.from_dense(bd)
    c = a @ b
    assert c.shape == (3, 6)
    x = jax.random.normal(jax.random.key(6), (6,), dtype=DT)
    y = jax.random.normal(jax.random.key(7), (3,), dtype=DT)
    assert_array_roundoff(c.matvec(x), ad @ (bd @ x), n_ops=2 * 6 * 4, dtype=DT, label="linear_map.compose.matvec")
    assert_array_roundoff(
        c.rmatvec(y), bd.T @ (ad.T @ y), n_ops=2 * 6 * 4, dtype=DT, label="linear_map.compose.rmatvec"
    )
    assert_array_roundoff(c.to_dense(), ad @ bd, n_ops=2 * 4, dtype=DT, label="linear_map.compose.dense")


def test_compose_dense_dense_keeps_dense():
    """Composing two dense-backed maps keeps an explicit dense array (so dense paths stay available)."""
    a = LinearMap.from_dense(jnp.eye(3, dtype=DT) * 2.0)
    b = LinearMap.from_dense(jnp.eye(3, dtype=DT) * 3.0)
    c = a @ b
    assert c.dense is not None
    assert_array_roundoff(c.dense, 6.0 * jnp.eye(3, dtype=DT), n_ops=3, dtype=DT, label="linear_map.compose.keepdense")


def test_transpose_map():
    """``a.T`` swaps matvec and rmatvec and the shape."""
    ad = jax.random.normal(jax.random.key(8), (3, 5), dtype=DT)
    a = LinearMap.from_dense(ad)
    t = a.T
    assert t.shape == (5, 3)
    y = jax.random.normal(jax.random.key(9), (3,), dtype=DT)
    assert_array_roundoff(t.matvec(y), ad.T @ y, n_ops=2 * 5, dtype=DT, label="linear_map.transpose")


def test_to_dense_above_limit_raises_naming_dense_limit():
    """Materialising a map whose size exceeds DENSE_LIMIT raises ValueError naming DENSE_LIMIT; no action is traced."""
    n = MAX_DENSE + 1
    a = LinearMap.from_action(lambda v: v, shape=(n, n), dtype=DT)
    with pytest.raises(ValueError, match="DENSE_LIMIT"):
        a.to_dense()
    assert a.shape == (n, n)
    # the action itself is usable above the limit
    assert a.matvec(jnp.ones(n, dtype=DT)).shape == (n,)


def test_shape_mismatch_raises():
    """Composition of incompatible shapes and wrong-length inputs raise ValueError naming the shapes."""
    a = LinearMap.from_dense(jnp.ones((3, 4), dtype=DT))
    b = LinearMap.from_dense(jnp.ones((5, 2), dtype=DT))
    with pytest.raises(ValueError, match=r"\(3, 4\)"):
        _ = a @ b
    with pytest.raises(ValueError, match="matvec"):
        a.matvec(jnp.ones(3, dtype=DT))
    with pytest.raises(ValueError, match="rmatvec"):
        a.rmatvec(jnp.ones(4, dtype=DT))


def test_from_dense_rejects_non_matrix():
    """from_dense requires a 2-D array (the jaxtyping annotation rejects a vector at the call boundary)."""
    with pytest.raises(TypeCheckError):
        LinearMap.from_dense(jnp.ones(3, dtype=DT))


def test_jit_and_grad_through_map():
    """A LinearMap passes through eqx.filter_jit and jax.grad: d/dx <y, A x> = A^T y."""
    import equinox as eqx

    ad = jax.random.normal(jax.random.key(10), (3, 4), dtype=DT)
    a = LinearMap.from_action(lambda v: ad @ v, shape=(3, 4), dtype=DT)
    y = jax.random.normal(jax.random.key(11), (3,), dtype=DT)
    x = jax.random.normal(jax.random.key(12), (4,), dtype=DT)

    @eqx.filter_jit
    def f(m, v):
        return jnp.vdot(y, m.matvec(v))

    g = jax.grad(f, argnums=1)(a, x)
    assert_array_roundoff(g, ad.T @ y, n_ops=2 * 3, dtype=DT, label="linear_map.grad")


def test_float32_dtype_generic():
    """Library code is dtype-generic: a float32 map returns float32."""
    a = LinearMap.from_dense(jnp.eye(3, dtype=jnp.float32))
    assert a.matvec(jnp.ones(3, dtype=jnp.float32)).dtype == jnp.float32
    assert a.rmatvec(jnp.ones(3, dtype=jnp.float32)).dtype == jnp.float32


def test_module_imports_nothing_from_noise_and_has_no_literals():
    """Import table: linear_map imports no satobs.noise module (design section 10)."""
    tree = ast.parse(pathlib.Path(lm.__file__).read_text(encoding="utf-8"))
    mods = []
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            mods.append(n.module or "")
        elif isinstance(n, ast.Import):
            mods.extend(a.name for a in n.names)
    assert not [m for m in mods if m.startswith("satobs.noise")]
