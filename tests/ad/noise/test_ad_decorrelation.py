"""AD tests of noise.decorrelation (design phase-04 5.1, 5.4; criterion P04-C09).

Reference key: ``sentinel1_cband.wavelength_m`` (read from the registry; the wavelength only scales the variance).
Cases are parametrized from the ``SUBJECTS_AD`` fragment, never a hand list: ``test_ad_decorrelation`` carries ids
``<function>-<mode>`` (Taylor slopes for jvp, ``check_grads`` in the mode); the adjoint identity, Hessian symmetry
and margin cases carry ids ``<key>-<function>`` and ``<key>-<mode>``. The operator is a diagonal whose variance is
the closed-form Cramer-Rao ``"crb"`` model (an exact path; the ``"exact"`` quadrature model has its own first-order
check at the end), differentiated in the coherence matrix, strictly inside (0, 1). Draws keep the coherence at least
``COH_LO`` from 0 and ``1 - COH_HI`` from 1, both above the order-2 margin ``NON_SMOOTH_MARGIN[2]``; tangents are
relative steps (``coherence * u``) because the variance goes as ``1 / g^2`` and the upper step must not leave (0, 1).
The fragment ``noise_strategies_decorrelation`` carries only ``SUBJECTS_AD``; the draws and the differentiated
functions are defined here.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy, hypothesis and equinox signatures (docs/decisions/tooling.md)
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from sibling import load_sibling

from satobs.noise._entries_decorrelation import ENTRIES
from satobs.noise.decorrelation import DecorrelationNoise
from satobs.noise.operator import derivative_wrt_coordinates
from satobs.testing.noise_strategies_decorrelation import SUBJECTS_AD
from satobs.testing.provenance import reference
from satobs.testing.strategies import NON_SMOOTH_MARGIN
from satobs.testing.tolerances import assert_roundoff, assert_taylor_slopes, roundoff_atol, unit_roundoff

pytestmark = pytest.mark.ad

common = load_sibling("tests/ad/noise/_ad_common.py")

DTYPE = "float64"
KEY = "noise.decorrelation"
WAVELENGTH = float(reference("sentinel1_cband.wavelength_m").value)  # VERIFIED registry leaf (m)
PHASE_CONVENTION, LOS_SIGN = "phase_increases_with_range", "toward_satellite"
SHAPES = ((2, 3), (3, 2))
"""(epoch, pixel) of the draws: two fixed shapes, because every distinct shape recompiles the derivative checks."""
LOOKS = (1, 4)
MARGIN = NON_SMOOTH_MARGIN[2]
COH_LO, COH_HI = 0.1, 0.9
"""Coherence draw interval: at least 4 margins from 0 and from 1."""
_SEED_MAX = int(np.iinfo(np.int32).max)
_SET_NAMES = ENTRIES[0].metadata.non_smooth  # ("coherence=1: ...", "coherence=0: ...")


def _operator(coherence: Any, looks: int, model: str = "crb") -> DecorrelationNoise:
    return DecorrelationNoise(
        coherence=coherence,
        looks=looks,
        wavelength=WAVELENGTH,
        model=model,
        phase_convention=PHASE_CONVENTION,
        los_sign=LOS_SIGN,
    )


@eqx.filter_jit
def _core(coherence: Any, x: Any, looks: int, function: str) -> Any:
    """Compiled per (shape, looks, function); the data are arguments, so draws of one shape do not recompile."""
    op = _operator(coherence, looks)
    return op.matvec(x) if function == "matvec" else op.dense()


class Subject:
    """A drawn coherence matrix with its looks and fixed data; ``f`` is a pure function of the coherence."""

    def __init__(self, shape: tuple[int, int], looks: int, vals: list[float], seed: int) -> None:
        self.shape, self.looks = shape, looks
        self.coherence = jnp.asarray(np.asarray(vals).reshape(shape))
        self.n = shape[0] * shape[1]
        key = jax.random.key(seed)
        self.x = jax.random.normal(key, (self.n,))

    def f(self, function: str) -> Any:
        """Return the pure function coherence -> ``function`` of this subject; undeclared names raise ValueError."""
        if function not in SUBJECTS_AD[KEY]:
            raise ValueError(f"undeclared function {function!r}; declared: {tuple(SUBJECTS_AD[KEY])}")
        return lambda c: _core(c, self.x, self.looks, function)

    @property
    def theta(self) -> tuple[Any, ...]:
        """The differentiated parameters: the coherence matrix."""
        return (self.coherence,)


_SUBJECT = st.builds(
    Subject,
    st.sampled_from(SHAPES),
    st.sampled_from(LOOKS),
    st.lists(st.floats(COH_LO, COH_HI, allow_nan=False), min_size=6, max_size=6),
    st.integers(0, _SEED_MAX),
)


def _cases() -> list[Any]:
    return [pytest.param(fn, mode, id=f"{fn}-{mode}") for fn, modes in SUBJECTS_AD[KEY].items() for mode in modes]


def _scalar(f: Any, w: Any) -> Any:
    """Scalar contraction ``w . f(theta)`` used by hvp (design 5.1)."""
    return lambda *theta: jnp.vdot(w, f(*theta))


def _relative(tree: Any, theta: Any) -> Any:
    return jax.tree_util.tree_map(lambda a, t: a * t, tree, theta)


def _taylor(f: Any, theta: Any, *, label: str, n: int) -> None:
    """Taylor slopes 1 and 2 along a relative unit tangent; a linear map has a round-off first-order remainder."""
    v = _relative(common.random_tree(common.base_key(), theta), theta)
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
@given(sub=_SUBJECT)
def test_ad_decorrelation(sub: Subject, function: str, mode: str):
    """Taylor slopes (jvp) and check_grads of the declared (function, mode) in the coherence, away from 0 and 1."""
    f, theta = sub.f(function), sub.theta
    label = f"{KEY} {function} {mode} n={sub.n} looks={sub.looks}"
    if mode == "hvp":
        w = common.random_tree(common.base_key(), f(*theta), unit=False)
        common.run_check_grads(_scalar(f, w), theta, "hvp")
        return
    common.run_check_grads(f, theta, mode)
    if mode == "jvp":
        _taylor(f, theta, label=label, n=sub.n)


def _pairs(select: Any) -> list[Any]:
    return [pytest.param(k, fn, id=f"{k}-{fn}") for k, fn in sorted(select(SUBJECTS_AD))]


@pytest.mark.parametrize(("key", "function"), _pairs(common.adjoint_pairs))
@given(sub=_SUBJECT)
def test_ad_adjoint_identity(sub: Subject, key: str, function: str):
    """<jvp(v), w> = <v, vjp(w)> at round-off, two (v, w) draws per example (exact path: solver factor 1)."""
    f, theta = sub.f(function), sub.theta
    for i in range(common.ADJOINT_DRAWS):
        kv, kw = jax.random.split(jax.random.fold_in(common.base_key(), i))
        v = _relative(common.random_tree(kv, theta), theta)
        w = common.random_tree(kw, f(*theta))
        common.adjoint_identity(
            f, theta, v, w, n_ops=4 * sub.n * sub.n, dtype=DTYPE, label=f"{key} {function} adjoint n={sub.n} draw {i}"
        )


@pytest.mark.parametrize(("key", "function"), _pairs(common.hessian_pairs))
@given(sub=_SUBJECT)
def test_ad_hessian_symmetry(sub: Subject, key: str, function: str):
    """<H v, w> = <v, H w> at round-off for the scalar contraction of the function, two draws per example."""
    f, theta = sub.f(function), sub.theta
    wf = common.random_tree(common.base_key(), f(*theta), unit=False)
    for i in range(common.ADJOINT_DRAWS):
        kv, kw = jax.random.split(jax.random.fold_in(common.base_key(), i))
        v, u = (_relative(common.random_tree(k, theta), theta) for k in (kv, kw))
        common.hessian_symmetry(
            _scalar(f, wf),
            theta,
            v,
            u,
            n_ops=4 * sub.n * sub.n,
            dtype=DTYPE,
            label=f"{key} {function} Hessian n={sub.n} draw {i}",
        )


def _near_set(coherence: Any, d: float) -> bool:
    """Return True strictly inside distance ``d`` of coherence 0 or 1 (absolute, coherence is dimensionless)."""
    g = np.asarray(coherence, dtype=float)
    return bool(np.min(g) < d or np.max(g) > 1.0 - d)


def _out(d: float) -> float:
    return d + 100 * unit_roundoff(DTYPE)


@pytest.mark.parametrize("mode", [pytest.param(m, id=f"{KEY}-{m}") for m in ("jvp", "vjp", "hvp")])
def test_ad_margin_self_test(mode: str):
    """The predicate is False at the AD margin of this order and True on the hand-placed points at 0 and 1."""
    d = NON_SMOOTH_MARGIN[common.MODES[mode][0]]
    assert len(_SET_NAMES) == 2
    for name, at_margin, on_set in (
        (_SET_NAMES[1], jnp.asarray([_out(d), 0.5, 0.5]), jnp.asarray([0.0, 0.5, 0.5])),
        (_SET_NAMES[0], jnp.asarray([0.5, 0.5, 1.0 - _out(d)]), jnp.asarray([0.5, 0.5, 1.0])),
    ):
        common.assert_margin_separation(
            lambda inputs, dd: _near_set(inputs["c"], dd), at_margin={"c": at_margin}, on_set={"c": on_set}, margin=d
        )
        assert name.startswith("coherence=")
    assert d >= 100 * unit_roundoff(DTYPE) ** (1.0 / (common.MODES[mode][0] + 2))
    assert COH_LO >= 4 * MARGIN and 1.0 - COH_HI >= 4 * MARGIN


@given(sub=_SUBJECT)
def test_ad_subjects_keep_the_margin_from_the_declared_sets(sub: Subject):
    """Every AD draw is outside both declared sets at the order-2 margin (and so at the order-1 margin)."""
    assert not _near_set(sub.coherence, MARGIN)
    assert sub.shape in SHAPES


def test_ad_undeclared_raises():
    """Undeclared function names and coordinate derivatives raise a clear ValueError."""
    sub = Subject((2, 3), 1, [0.5] * 6, 0)
    with pytest.raises(ValueError, match="undeclared function"):
        sub.f("log_prob")
    assert set(SUBJECTS_AD[KEY]) <= set(common.FUNCTIONS)
    assert {m for modes in SUBJECTS_AD[KEY].values() for m in modes} == set(ENTRIES[0].metadata.ad_modes)
    with pytest.raises(ValueError, match="undeclared AD mode"):
        derivative_wrt_coordinates("pixels")


def test_exact_model_first_order_derivatives():
    """The quadrature ``"exact"`` model differentiates in jvp and vjp (check_grads, order 1)."""
    c = jnp.asarray([[0.6, 0.7], [0.5, 0.8]])
    x = jnp.arange(1.0, 5.0)
    f = lambda coh: _operator(coh, 4, "exact").matvec(x)  # noqa: E731
    common.run_check_grads(f, (c,), "jvp")
    common.run_check_grads(f, (c,), "vjp")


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
