"""AD tests of noise.unwrap_mixture (design phase-04 5.1, 5.4; criterion P04-C07 fragment, also gated by P04-C09).

No reference key. ``log_prob`` is differentiated in the base sill and the log prior logits (region labels and offsets
are static or integer). Cases are parametrized from the ``SUBJECTS_AD`` fragment: ``test_ad_unwrap`` carries ids
``<function>-<mode>``; the adjoint, Hessian and margin cases carry ids ``<key>-<function>`` and ``<key>-<mode>``. The
output is a scalar, so tangents are aligned with the gradient (a random tangent can be nearly orthogonal to it). The
mixture is an exact path (Cholesky solves, logsumexp), so the plain round-off form applies.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy, hypothesis and equinox signatures (docs/decisions/tooling.md)
from typing import Any

import jax
import jax.numpy as jnp
import pytest
from hypothesis import given
from hypothesis import strategies as st
from jax.flatten_util import ravel_pytree
from sibling import load_sibling

from satobs.noise.operator import derivative_wrt_coordinates
from satobs.testing import noise_strategies_unwrap as frag
from satobs.testing.strategies import NON_SMOOTH_MARGIN
from satobs.testing.tolerances import assert_roundoff, assert_taylor_slopes, roundoff_atol, unit_roundoff

pytestmark = pytest.mark.ad

common = load_sibling("tests/ad/noise/_ad_common.py")

DTYPE = "float64"
KEY = frag.KEY


def _cases() -> list[Any]:
    return [pytest.param(fn, mode, id=f"{fn}-{mode}") for fn, modes in frag.SUBJECTS_AD[KEY].items() for mode in modes]


def _aligned(f: Any, theta: Any, key: Any, mix: float) -> Any:
    """Return a unit tangent along ``grad f + mix r`` for scalar ``f``."""
    g = jax.grad(lambda *t: jnp.sum(f(*t)), argnums=tuple(range(len(theta))))(*theta)
    r = common.random_tree(key, theta)
    d = jax.tree_util.tree_map(lambda a, b: a / common.tree_norm(g) + mix * b, g, r)
    return jax.tree_util.tree_map(lambda a: a / common.tree_norm(d), d)


def _curved(f: Any, theta: Any) -> Any:
    """Return a unit tangent along ``e + 0.3 g/|g|`` (``e``: top-|eigenvalue| Hessian eigenvector, ``e.g >= 0``).

    A tangent whose second derivative vanishes by cancellation (possible for an indefinite Hessian) has remainder
    slope 3, not 2; this one has ``|v^T H v| >= |lambda| (1 - 2 a - a^2) / |v|^2`` with ``a = 0.3`` and a first-order
    term at least ``a |g| / |v|``.
    """
    flat, unravel = ravel_pytree(theta)
    g = jax.grad(lambda x: jnp.sum(f(*unravel(x))))(flat)
    h = jax.hessian(lambda x: jnp.sum(f(*unravel(x))))(flat)
    w, q = jnp.linalg.eigh(0.5 * (h + h.T))
    e = q[:, jnp.argmax(jnp.abs(w))]
    e = e * jnp.where(jnp.vdot(e, g) >= 0.0, 1.0, -1.0)
    d = e + 0.3 * g / jnp.linalg.norm(g)
    return unravel(d / jnp.linalg.norm(d))


def _taylor(f: Any, theta: Any, *, label: str, n: int) -> None:
    """Taylor slopes 1 and 2 along the gradient; an exactly linear remainder is asserted at round-off."""
    v = _curved(f, theta)
    hs = [common.TAYLOR_H_MAX * 2.0**-i for i in range(common.TAYLOR_LEVELS)]
    r0, r1 = common.taylor_remainders(f, theta, v, hs)
    jv = jax.jvp(f, theta, v)[1]
    scale = max(common.tree_norm(f(*theta)), common.TAYLOR_H_MAX * common.tree_norm(jv))
    if max(r1) <= roundoff_atol(n * n, scale, DTYPE):
        for h, r in zip(hs, r1, strict=True):
            assert_roundoff(r, scale=scale, n_ops=n * n, dtype=DTYPE, label=f"{label} linear remainder h={h:.3e}")
        return
    assert_taylor_slopes(hs, r0, r1, scale=scale, label=label, dtype=DTYPE)


@pytest.mark.parametrize(("function", "mode"), _cases())
@given(sub=frag.SUBJECTS[KEY](ad=True))
def test_ad_unwrap(sub: frag.NoiseSubject, function: str, mode: str):
    """Taylor slopes (jvp) and check_grads of the declared (function, mode) away from the degenerate set."""
    f, theta = frag.AD_FUNCTIONS[KEY](sub.inputs, function)
    n = sub.operator.base.size
    if mode == "hvp":
        common.run_check_grads(f, theta, "hvp")
        return
    common.run_check_grads(f, theta, mode)
    if mode == "jvp":
        _taylor(f, theta, label=f"{KEY} {function} jvp n={n}", n=n)


def _pairs(select: Any) -> list[Any]:
    return [pytest.param(k, fn, id=f"{k}-{fn}") for k, fn in sorted(select(frag.SUBJECTS_AD))]


@pytest.mark.parametrize(("key", "function"), _pairs(common.adjoint_pairs))
@given(data=st.data())
def test_ad_adjoint_identity(data: Any, key: str, function: str):
    """<jvp(v), w> = <v, vjp(w)> at round-off, two gradient-aligned draws per example."""
    sub = data.draw(frag.SUBJECTS[key](ad=True))
    f, theta = frag.AD_FUNCTIONS[key](sub.inputs, function)
    n = sub.operator.base.size
    out = f(*theta)
    for i in range(common.ADJOINT_DRAWS):
        v = _aligned(f, theta, jax.random.fold_in(common.base_key(), i), 0.5 * i)
        common.adjoint_identity(
            f, theta, v, jnp.ones_like(out), n_ops=4 * n * n, dtype=DTYPE, label=f"{key} {function} adjoint draw {i}"
        )


@pytest.mark.parametrize(("key", "function"), _pairs(common.hessian_pairs))
@given(data=st.data())
def test_ad_hessian_symmetry(data: Any, key: str, function: str):
    """<H v, w> = <v, H w> at round-off for the scalar log_prob, two draws per example."""
    sub = data.draw(frag.SUBJECTS[key](ad=True))
    f, theta = frag.AD_FUNCTIONS[key](sub.inputs, function)
    n = sub.operator.base.size
    common.hessian_symmetry_draws(f, theta, n_ops=4 * n * n, dtype=DTYPE, label=f"{key} {function} Hessian n={n}")


@pytest.mark.parametrize("mode", [pytest.param(m, id=f"{KEY}-{m}") for m in ("jvp", "vjp", "hvp")])
def test_ad_margin_self_test(mode: str):
    """The predicate is False at the AD margin of this order and True on the hand-placed degenerate point."""
    d = NON_SMOOTH_MARGIN[common.MODES[mode][0]]
    (name,) = frag.NON_SMOOTH
    common.assert_margin_separation(
        frag.NON_SMOOTH[name],
        at_margin=frag.NON_SMOOTH_AT_MARGIN[KEY](d),
        on_set=frag.NON_SMOOTH_ON_SET[KEY](),
        margin=d,
    )
    assert d >= 100 * unit_roundoff(DTYPE) ** (1.0 / (common.MODES[mode][0] + 2))


def test_ad_undeclared_raises():
    """Undeclared function names and coordinate derivatives raise a clear ValueError."""
    inputs = frag.NON_SMOOTH_AT_MARGIN[KEY](1.0)
    with pytest.raises(ValueError, match="undeclared function"):
        frag.AD_FUNCTIONS[KEY](inputs, "matvec")
    assert set(frag.SUBJECTS_AD[KEY]) <= set(common.FUNCTIONS)
    with pytest.raises(ValueError, match="undeclared AD mode"):
        derivative_wrt_coordinates("pixels")
