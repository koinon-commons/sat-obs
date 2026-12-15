"""The pytest jaxtyping hook type-checks every call into satobs (criterion P00-C03).

pyproject.toml passes --jaxtyping-packages=satobs,beartype.beartype, so shape and dtype
annotations are enforced at runtime in the test session only.
"""

import subprocess
import sys

import jax.numpy as jnp
import jaxtyping
import pytest

from satobs.core.interfaces import StackSpec
from satobs.testing.fixtures import scale_los

pytestmark = pytest.mark.unit


def test_wrong_rank_function_call_raises():
    """scale_los takes Float[Array, " pixel"]; a rank-2 array is rejected."""
    with pytest.raises(jaxtyping.TypeCheckError, match="scale_los"):
        scale_los(jnp.ones((2, 2)), 1.0)


def test_wrong_shape_module_field_raises():
    """StackSpec.pixels is Float[Array, "pixel 2"]; a vector is rejected at construction."""
    with pytest.raises(jaxtyping.TypeCheckError):
        StackSpec(
            pixels=jnp.ones(3),
            epochs=jnp.ones(2),
            mask=jnp.ones(3, bool),
            los_sign="toward_satellite",
            reference_pixel=0,
            reference_epoch=0,
        )


def test_wrong_dtype_raises():
    """Float annotations reject integer arrays."""
    with pytest.raises(jaxtyping.TypeCheckError):
        scale_los(jnp.ones(3, int), 1.0)


def test_correct_call_passes():
    """A conforming call is unaffected by the hook."""
    out = scale_los(jnp.ones(3), 2.0)
    assert jnp.array_equal(out, 2.0 * jnp.ones(3))


def test_hook_is_what_raises():
    """Outside pytest (no import hook) the same wrong-rank call does not raise: the check comes from the hook."""
    code = (
        "import jax.numpy as jnp\n"
        "from satobs.testing.fixtures import scale_los\n"
        "print(scale_los(jnp.ones((2, 2)), 1.0).shape)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "(2, 2)"
