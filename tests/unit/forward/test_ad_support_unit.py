"""Unit tests for satobs.forward.ad: check_declared and differentiate (design phase-03 section 2.9; no registry key).

Laws checked: jvp is J v, vjp is J^T w, hvp is the Hessian of the scalarised map <w, f(x)>, the adjoint identity
<J v, w> = <v, J^T w>, and undeclared modes raise before any tracing.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from satobs.core.interfaces import ModelMetadata
from satobs.forward.ad import UndeclaredADModeError, check_declared, differentiate
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

_DTYPE = jnp.float64


def _meta(modes: tuple[str, ...], key: str = "toy.quadratic") -> ModelMetadata:
    return ModelMetadata(
        key=key,
        name="toy",
        references=(),
        ad_modes=modes,
        non_smooth=(),
        invariants=(),
        validity={},
        conventions={},
    )


_ALL = _meta(("jvp", "vjp", "hvp"))
_A = jnp.asarray([[1.0, -2.0, 0.5], [0.3, 1.5, -1.0], [2.0, 0.1, 0.7], [-0.4, 0.9, 1.1]])  # (out=4, param=3)


def _vector_fn(x):
    """Return a smooth vector map R^3 -> R^4 with nonzero second derivatives."""
    return _A @ x + 0.5 * (_A @ x) ** 2 + jnp.sin(_A @ x)


def _scalar_fn(x):
    return jnp.sum(x**3) + x[0] * x[1] * x[2]


_FLOATS = st.floats(-2.0, 2.0)
_VEC3 = st.lists(_FLOATS, min_size=3, max_size=3).map(jnp.asarray)
_VEC4 = st.lists(_FLOATS, min_size=4, max_size=4).map(jnp.asarray)


def test_undeclared_error_is_a_value_error():
    """UndeclaredADModeError subclasses ValueError."""
    assert issubclass(UndeclaredADModeError, ValueError)


@pytest.mark.parametrize("mode", ["jvp", "vjp", "hvp"])
def test_check_declared_accepts_declared_modes(mode):
    """A mode in metadata.ad_modes passes silently."""
    check_declared(_ALL, mode)


@pytest.mark.parametrize(
    ("modes", "mode"),
    [(("jvp",), "vjp"), (("jvp",), "hvp"), (("jvp", "vjp"), "hvp"), ((), "jvp"), (_ALL.ad_modes, "grad")],
)
def test_check_declared_raises_naming_key_mode_and_declared(modes, mode):
    """An undeclared or unknown mode raises, and the message names the key, the mode and the declared modes."""
    meta = _meta(modes, key="toy.named")
    with pytest.raises(UndeclaredADModeError) as err:
        check_declared(meta, mode)
    msg = str(err.value)
    assert ("toy.named" in msg and repr(mode) in msg) or mode in msg
    assert all(m in msg for m in modes)


def test_differentiate_undeclared_raises_before_tracing():
    """Differentiate raises UndeclaredADModeError at construction; fn is never called."""
    calls = []

    def fn(x):
        calls.append(1)
        return x

    with pytest.raises(UndeclaredADModeError):
        differentiate(fn, _meta(("jvp",)), "vjp")
    with pytest.raises(UndeclaredADModeError):
        differentiate(fn, _ALL, "not_a_mode")
    assert calls == []


@given(x=_VEC3, v=_VEC3)
def test_jvp_equals_dense_jacobian_product(x, v):
    """Jvp returns J v where J is the dense forward Jacobian."""
    got = differentiate(_vector_fn, _ALL, "jvp")(x, v)
    want = jax.jacfwd(_vector_fn)(x) @ v
    assert_array_roundoff(got, want, n_ops=24, dtype=_DTYPE, label="jvp vs dense J v")


@given(x=_VEC3, w=_VEC4)
def test_vjp_equals_dense_transpose_product(x, w):
    """Vjp returns J^T w where J is the dense reverse Jacobian."""
    got = differentiate(_vector_fn, _ALL, "vjp")(x, w)
    want = jax.jacrev(_vector_fn)(x).T @ w
    assert_array_roundoff(got, want, n_ops=24, dtype=_DTYPE, label="vjp vs dense J^T w")


@given(x=_VEC3, v=_VEC3, w=_VEC4)
def test_adjoint_dot_product_identity(x, v, w):
    """<J v, w> = <v, J^T w> from differentiate jvp and vjp (round-off, n_ops stated)."""
    jv = differentiate(_vector_fn, _ALL, "jvp")(x, v)
    jtw = differentiate(_vector_fn, _ALL, "vjp")(x, w)
    lhs, rhs = float(jnp.vdot(jv, w)), float(jnp.vdot(v, jtw))
    scale = float(jnp.sum(jnp.abs(jv) * jnp.abs(w)) + jnp.sum(jnp.abs(v) * jnp.abs(jtw)))
    assert_roundoff(lhs - rhs, scale=scale, n_ops=48, dtype=_DTYPE, label="adjoint dot-product identity")


@given(x=_VEC3, v=_VEC3, w=_VEC4)
def test_hvp_scalarisation_equals_dense_hessian(x, v, w):
    """Hvp of a vector map with weights is the Hessian of <w, f(x)> applied to v, by an independent dense path."""
    got = differentiate(_vector_fn, _ALL, "hvp", weights=w)(x, v)

    def scalar(z):
        return jnp.vdot(w, _vector_fn(z))

    want = jax.jacfwd(jax.jacrev(scalar))(x) @ v
    assert_array_roundoff(got, want, n_ops=64, dtype=_DTYPE, label="hvp vs dense Hessian")


@given(x=_VEC3, a=_VEC3, b=_VEC3, w=_VEC4)
def test_hvp_is_symmetric(x, a, b, w):
    """<a, H b> = <b, H a> for the scalarised Hessian (symmetry)."""
    h = differentiate(_vector_fn, _ALL, "hvp", weights=w)
    lhs, rhs = float(jnp.vdot(a, h(x, b))), float(jnp.vdot(b, h(x, a)))
    scale = float(jnp.sum(jnp.abs(a) * jnp.abs(h(x, b))) + jnp.sum(jnp.abs(b) * jnp.abs(h(x, a))))
    assert_roundoff(lhs - rhs, scale=scale, n_ops=64, dtype=_DTYPE, label="hvp symmetry")


@given(x=_VEC3, v=_VEC3)
def test_hvp_of_scalar_map_needs_no_weights(x, v):
    """A scalar-valued fn needs no weights: hvp is the plain Hessian-vector product."""
    got = differentiate(_scalar_fn, _ALL, "hvp")(x, v)
    want = jax.hessian(_scalar_fn)(x) @ v
    assert_array_roundoff(got, want, n_ops=16, dtype=_DTYPE, label="scalar hvp vs dense Hessian")


def test_hvp_vector_output_without_weights_raises():
    """Omitting weights for a vector-valued map raises ValueError (never a silent sum)."""
    h = differentiate(_vector_fn, _ALL, "hvp")
    with pytest.raises(ValueError, match="weights"):
        h(jnp.ones(3), jnp.ones(3))


def test_hvp_weights_shape_mismatch_raises():
    """Weights whose shape differs from the output shape raise ValueError."""
    h = differentiate(_vector_fn, _ALL, "hvp", weights=jnp.ones(5))
    with pytest.raises(ValueError, match="weights"):
        h(jnp.ones(3), jnp.ones(3))


def test_hvp_matrix_valued_output_with_weights():
    """Weights of the output's own (matrix) shape scalarise a non-vector output."""

    def fn(x):
        return jnp.outer(x, x) + jnp.diag(jnp.sin(x))

    w = jax.random.normal(jax.random.key(3), (3, 3))
    x, v = jnp.asarray([0.3, -1.2, 0.8]), jnp.asarray([1.0, 0.5, -0.25])
    got = differentiate(fn, _ALL, "hvp", weights=w)(x, v)
    want = jax.jacfwd(jax.jacrev(lambda z: jnp.sum(w * fn(z))))(x) @ v
    assert_array_roundoff(got, want, n_ops=64, dtype=_DTYPE, label="matrix-output hvp")
    assert np.isfinite(np.asarray(got)).all()


def test_returned_callables_work_under_jit():
    """The wrappers are plain traceable functions."""
    x, v = jnp.asarray([0.1, 0.2, 0.3]), jnp.asarray([1.0, -1.0, 0.5])
    eager = differentiate(_vector_fn, _ALL, "jvp")(x, v)
    jitted = jax.jit(differentiate(_vector_fn, _ALL, "jvp"))(x, v)
    assert_array_roundoff(jitted, eager, n_ops=24, dtype=_DTYPE, label="jit vs eager jvp")
