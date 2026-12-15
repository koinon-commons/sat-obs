"""AD tests of noise.low_rank_plus_base (design phase-04 5.1, 5.4; criterion P04-C09).

No reference key. Cases are parametrized from the ``SUBJECTS_AD`` fragment, never a hand list. ``test_ad_lowrank``
carries ids ``<key>-<function>-<mode>`` (the entry key is in the id because the module name ``lowrank`` is not the
key suffix of ``noise.low_rank_plus_base``, which the coverage guard needs to attribute a case); the adjoint identity,
Hessian symmetry and margin cases carry ids ``<key>-<function>`` and ``<key>-<mode>``. Woodbury and the determinant
lemma over a dense base are exact paths (Cholesky, a ``q`` by ``q`` LU), so the plain round-off form of the dot-product
tests applies. The differentiated parameters are the base matrix (symmetrized inside the function) and
``prior_variance``; the design is data. The home table of design 5.4 lists
``tests/verification/noise/test_nuisance_marginal.py`` (P04-C04) for this entry; the harness collects
``tests/ad/noise/``, so the cases live here.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy, hypothesis and equinox signatures (docs/decisions/tooling.md)
from typing import Any

import jax
import jax.numpy as jnp
import pytest
from hypothesis import given
from hypothesis import strategies as st
from sibling import load_sibling

from satobs.noise.operator import derivative_wrt_coordinates
from satobs.testing import noise_strategies_lowrank as frag
from satobs.testing.strategies import NON_SMOOTH_MARGIN
from satobs.testing.tolerances import assert_roundoff, assert_taylor_slopes, roundoff_atol, unit_roundoff

pytestmark = pytest.mark.ad

common = load_sibling("tests/ad/noise/_ad_common.py")

DTYPE = "float64"
KEY = frag.KEY
_FIXED = {
    "base": 2.0 * jnp.eye(3),
    "design": jnp.ones((3, 2)),
    "prior_variance": jnp.ones(2),
    "vec_x": jnp.arange(1.0, 4.0),
    "vec_b": jnp.arange(2.0, 5.0),
    "key": jax.random.key(0),
}


def _cases() -> list[Any]:
    return [
        pytest.param(fn, mode, id=f"{KEY}-{fn}-{mode}") for fn, modes in frag.SUBJECTS_AD[KEY].items() for mode in modes
    ]


def _scalar(f: Any, w: Any) -> Any:
    """Scalar contraction ``w . f(theta)`` used by hvp (design 5.1)."""
    return lambda *theta: jnp.vdot(w, f(*theta))


def _check(function: str, mode: str, sub: frag.NoiseSubject) -> None:
    f, theta = frag.AD_FUNCTIONS[KEY](sub.inputs, function)
    out = f(*theta)
    n = sub.operator.size
    label = f"{KEY} {function} {mode} n={n}"
    if mode == "hvp":
        w = common.random_tree(common.base_key(), out, unit=False)
        common.run_check_grads(_scalar(f, w), theta, "hvp")
        return
    common.run_check_grads(f, theta, mode)
    if mode == "jvp":
        _taylor(f, theta, label=label, n=n)


def _aligned(f: Any, theta: Any, key: Any, mix: float) -> Any:
    """Return a unit tangent along ``grad f + mix r`` for scalar ``f`` (a random unit tangent otherwise).

    A random tangent of a scalar function can be nearly orthogonal to its gradient, so the first-order term is lost
    in cancellation and the round-off scale ``||J v||`` no longer bounds the absolute error; an aligned tangent has
    ``J v = ||grad||`` and no such loss.
    """
    if jnp.size(f(*theta)) != 1:
        return common.random_tree(key, theta)
    g = jax.grad(lambda *t: jnp.sum(f(*t)), argnums=tuple(range(len(theta))))(*theta)
    r = common.random_tree(key, theta)
    d = jax.tree_util.tree_map(lambda a, b: a / common.tree_norm(g) + mix * b, g, r)
    return jax.tree_util.tree_map(lambda a: a / common.tree_norm(d), d)


def _taylor(f: Any, theta: Any, *, label: str, n: int) -> None:
    """Taylor slopes 1 and 2 along a gradient-aligned tangent; an exactly linear map is asserted at round-off."""
    v = _aligned(f, theta, common.base_key(), 0.0)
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
def test_ad_lowrank(sub: frag.NoiseSubject, function: str, mode: str):
    """Taylor slopes (jvp) and check_grads of the declared (function, mode) at draws away from the singular set."""
    _check(function, mode, sub)


def _pairs(select: Any) -> list[Any]:
    return [pytest.param(k, fn, id=f"{k}-{fn}") for k, fn in sorted(select(frag.SUBJECTS_AD))]


@pytest.mark.parametrize(("key", "function"), _pairs(common.adjoint_pairs))
@given(data=st.data())
def test_ad_adjoint_identity(data: Any, key: str, function: str):
    """<jvp(v), w> = <v, vjp(w)> at round-off, two (v, w) draws per example (exact paths: solver factor 1)."""
    sub = data.draw(frag.SUBJECTS[key](ad=True))
    f, theta = frag.AD_FUNCTIONS[key](sub.inputs, function)
    n = sub.operator.size
    label = f"{key} {function} adjoint n={n}"
    out = f(*theta)
    if jnp.size(out) != 1:
        common.adjoint_identity_draws(f, theta, n_ops=4 * n * n, dtype=DTYPE, label=label)
        return
    for i in range(common.ADJOINT_DRAWS):  # scalar output: tangent aligned with the gradient, mixed more each draw
        kv = jax.random.fold_in(common.base_key(), i)
        v = _aligned(f, theta, kv, 0.5 * i)
        common.adjoint_identity(
            f, theta, v, jnp.ones_like(out), n_ops=4 * n * n, dtype=DTYPE, label=f"{label} draw {i}"
        )


@pytest.mark.parametrize(("key", "function"), _pairs(common.hessian_pairs))
@given(data=st.data())
def test_ad_hessian_symmetry(data: Any, key: str, function: str):
    """<H v, w> = <v, H w> at round-off for the scalar contraction of the function, two draws per example."""
    sub = data.draw(frag.SUBJECTS[key](ad=True))
    f, theta = frag.AD_FUNCTIONS[key](sub.inputs, function)
    w = common.random_tree(common.base_key(), f(*theta), unit=False)
    n = sub.operator.size
    common.hessian_symmetry_draws(
        _scalar(f, w), theta, n_ops=4 * n * n, dtype=DTYPE, label=f"{key} {function} Hessian n={n}"
    )


@pytest.mark.parametrize("mode", [pytest.param(m, id=f"{KEY}-{m}") for m in ("jvp", "vjp", "hvp")])
def test_ad_margin_self_test(mode: str):
    """The predicate is False at the AD margin of this order and True on the hand-placed singular point."""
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
    with pytest.raises(ValueError, match="undeclared function"):
        frag.AD_FUNCTIONS[KEY](_FIXED, "log_prob")
    assert set(frag.SUBJECTS_AD[KEY]) <= set(common.FUNCTIONS)
    with pytest.raises(ValueError, match="undeclared AD mode"):
        derivative_wrt_coordinates("pixels")


def test_taylor_detects_a_wrong_derivative():
    """Negative control: a function with a custom jvp that drops a factor fails the Taylor slope test."""

    @jax.custom_jvp
    def bad(a):
        return jnp.sum(jnp.log(a))

    @bad.defjvp
    def _(primals, tangents):
        (a,), (t,) = primals, tangents
        return bad(a), jnp.sum(t / a) * 1.1

    with pytest.raises(AssertionError):
        common.assert_taylor(
            bad, (jnp.asarray([1.0, 2.0, 3.0]),), key=common.base_key(), label="wrong derivative control", dtype=DTYPE
        )
