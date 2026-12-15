"""AD tests of noise.composed (design phase-04 5.1, 5.4; criterion P04-C09).

No reference key. Cases are parametrized from the ``SUBJECTS_AD`` fragment, never a hand list: ``test_ad_composed``
carries ids ``<function>-<mode>``; the adjoint-identity, Hessian-symmetry and margin cases carry ids
``<key>-<function>`` and ``<key>-<mode>``. ``ComposedNoise`` is a record, so the differentiated functions are
``dense``, ``solve`` and ``logdet`` of its ``covariance`` in the parameters of its parts: relative scale factors of
the spatial and temporal dense matrices (theta = 1), and either the coherence (decorrelation present: the sum, whose
solve is CG, first order only) or the nuisance prior variance (nuisances present, no decorrelation: Kronecker plus
Woodbury, exact paths). The dense-path logdet is exact in both. ``solve`` is declared jvp and vjp only; hvp of solve,
and of the logdet of a covariance that has both a decorrelation sum and a nuisance (its capacitance contains the CG
solve), raise ``ValueError`` and are asserted to.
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

from satobs.noise._entries_compose import ENTRIES
from satobs.noise.operator import derivative_wrt_coordinates
from satobs.testing import noise_strategies_compose as frag
from satobs.testing.strategies import NON_SMOOTH_MARGIN
from satobs.testing.tolerances import assert_roundoff, unit_roundoff

pytestmark = pytest.mark.ad

common = load_sibling("tests/ad/noise/_ad_common.py")

DTYPE = "float64"
KEY = frag.KEY
META = ENTRIES[0].metadata
CG_FUNCTIONS = ("solve",)


def _cases() -> list[Any]:
    return [pytest.param(fn, mode, id=f"{fn}-{mode}") for fn, modes in frag.SUBJECTS_AD[KEY].items() for mode in modes]


def _scalar(f: Any, w: Any) -> Any:
    """Scalar contraction ``w . f(theta)`` used by hvp (design 5.1)."""
    return lambda *theta: jnp.vdot(w, f(*theta))


def _factor(function: str, sub: frag.NoiseSubject) -> float:
    """CG solver factor on ``solve`` of the sum (decorrelation present); 1 on the exact paths."""
    if function not in CG_FUNCTIONS or not sub.inputs["decor"]:
        return 1.0
    return common.cg_solver_factor(sub.cond, frag.solve_rtol(), DTYPE)


def _vjp_matches_jacobian(f: Any, theta: Any, *, factor: float, floor: float, n: int, label: str) -> None:
    """vjp(w) equals the rows w . J assembled from forward-mode columns (both stop at the CG ``rtol``).

    ``floor = cond rtol ||b||`` is the absolute CG error of a tangent solve, whose stopping scale is the norm of the
    primal right-hand side ``b`` (not of the tangent): the decorrelation diagonal is tiny against the
    Kronecker term, so its column can sit below it. Only the excess over ``floor ||w||`` is judged at round-off.
    """
    out, pull = jax.vjp(f, *theta)
    w = common.random_tree(common.base_key(), out, unit=False)
    got = pull(w)
    for i, g in enumerate(got):
        e = tuple(jnp.ones_like(t) if j == i else jnp.zeros_like(t) for j, t in enumerate(theta))
        col = jax.jvp(f, theta, e)[1]
        scale = common.tree_norm(col) * common.tree_norm(w) * factor
        defect = max(abs(float(g) - float(jnp.vdot(col, w))) - floor * common.tree_norm(w), 0.0)
        assert_roundoff(defect, scale=scale, n_ops=4 * n * n, dtype=DTYPE, label=f"{label} param {i}")


def _check(function: str, mode: str, sub: frag.NoiseSubject) -> None:
    f, theta = frag.AD_FUNCTIONS[KEY](sub.inputs, function)
    out = f(*theta)
    n = sub.operator.size
    label = f"{KEY} {function} {mode} n={n} decor={sub.inputs['decor']} nuis={sub.inputs['nuis']}"
    if mode == "hvp":
        w = common.random_tree(common.base_key(), out, unit=False)
        common.run_check_grads(_scalar(f, w), theta, "hvp")
        return
    if function in CG_FUNCTIONS and sub.inputs["decor"]:
        if mode == "jvp":
            common.assert_taylor(f, theta, key=common.base_key(), label=label, dtype=DTYPE)
        else:
            floor = sub.cond * frag.solve_rtol() * float(jnp.linalg.norm(sub.inputs["vec_b"]))
            _vjp_matches_jacobian(f, theta, factor=_factor(function, sub), floor=floor, n=n, label=label)
        return
    common.run_check_grads(f, theta, mode)
    if mode == "jvp":
        common.assert_taylor(f, theta, key=common.base_key(), label=label, dtype=DTYPE)


@pytest.mark.parametrize(("function", "mode"), _cases())
@given(sub=frag.SUBJECTS[KEY](ad=True))
def test_ad_composed(sub: frag.NoiseSubject, function: str, mode: str):
    """Taylor slopes, check_grads and the CG comparison of the declared (function, mode) of the composed covariance."""
    _check(function, mode, sub)


def _pairs(select: Any) -> list[Any]:
    return [pytest.param(k, fn, id=f"{k}-{fn}") for k, fn in sorted(select(frag.SUBJECTS_AD))]


@pytest.mark.parametrize(("key", "function"), _pairs(common.adjoint_pairs))
@given(data=st.data())
def test_ad_adjoint_identity(data: Any, key: str, function: str):
    """<jvp(v), w> = <v, vjp(w)> at round-off (times the CG solver factor on solve), two draws per example."""
    sub = data.draw(frag.SUBJECTS[key](ad=True))
    f, theta = frag.AD_FUNCTIONS[key](sub.inputs, function)
    n = sub.operator.size
    common.adjoint_identity_draws(
        f,
        theta,
        n_ops=4 * n * n,
        dtype=DTYPE,
        label=f"{key} {function} adjoint n={n}",
        solver_factor=_factor(function, sub),
    )


@pytest.mark.parametrize(("key", "function"), _pairs(common.hessian_pairs))
@given(data=st.data())
def test_ad_hessian_symmetry(data: Any, key: str, function: str):
    """<H v, w> = <v, H w> at round-off for the scalar contraction of an exact-path function, two draws per example."""
    sub = data.draw(frag.SUBJECTS[key](ad=True))
    f, theta = frag.AD_FUNCTIONS[key](sub.inputs, function)
    w = common.random_tree(common.base_key(), f(*theta), unit=False)
    n = sub.operator.size
    common.hessian_symmetry_draws(
        _scalar(f, w), theta, n_ops=4 * n * n, dtype=DTYPE, label=f"{key} {function} Hessian n={n}"
    )


@pytest.mark.parametrize(("mode"), [pytest.param(m, id=f"{KEY}-{m}") for m in common.MODES])
def test_ad_margin_self_test(mode: str):
    """The predicate is False at the AD margin of this order and True on the hand-placed point of the set."""
    d = NON_SMOOTH_MARGIN[common.MODES[mode][0]]
    (name,) = META.non_smooth
    common.assert_margin_separation(
        frag.NON_SMOOTH[name],
        at_margin=frag.NON_SMOOTH_AT_MARGIN[KEY](d),
        on_set=frag.NON_SMOOTH_ON_SET[KEY](),
        margin=d,
    )
    assert d >= 100 * unit_roundoff(DTYPE) ** (1.0 / (common.MODES[mode][0] + 2))


def test_ad_undeclared_raises():
    """Undeclared function names, second-order solve and second-order logdet through a CG capacitance raise."""
    assert set(frag.SUBJECTS_AD[KEY]) <= set(common.FUNCTIONS)
    cg = frag.hand_inputs(decor=True, nuis=())
    with pytest.raises(ValueError, match="undeclared function"):
        frag.AD_FUNCTIONS[KEY](cg, "log_prob")
    f, theta = frag.AD_FUNCTIONS[KEY](cg, "solve")
    w = common.random_tree(common.base_key(), f(*theta), unit=False)
    common.assert_undeclared_raises(_scalar(f, w), theta, "hvp", match="second-order")
    both = frag.hand_inputs(decor=True, nuis=("ramp", "strat"))
    f, theta = frag.AD_FUNCTIONS[KEY](both, "logdet")
    common.run_mode(f, theta, "jvp")
    common.run_mode(f, theta, "vjp")
    common.assert_undeclared_raises(f, theta, "hvp", match="second-order")
    with pytest.raises(ValueError, match="undeclared AD mode"):
        derivative_wrt_coordinates("grid")
