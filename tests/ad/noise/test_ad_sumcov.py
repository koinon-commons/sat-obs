"""AD tests of noise.sum (design phase-04 5.1, 5.4; criterion P04-C09).

No reference key. Cases are parametrized from the ``SUBJECTS_AD`` fragment, never a hand list: ``test_ad_sum`` carries
ids ``<function>-<mode>``; the adjoint-identity, Hessian-symmetry and margin cases carry ids ``<key>-<function>`` and
``<key>-<mode>``. Differentiated parameters are the relative factors of ``(sill, range_, nugget)`` of a
turbulence term plus a named nugget (theta = 1; the curvature scale of the nugget is the nugget itself).
``matvec``, ``sample``, ``dense`` and ``logdet`` (dense path at n <= DENSE_LIMIT) are exact paths: Taylor slopes,
``check_grads`` and the plain round-off dot-product tests apply. ``solve`` is always CG (implicit adjoint, first order):
Taylor slopes (jvp), a Jacobian comparison (vjp) and the adjoint identity with the CG solver factor
``max(1, cond rtol / u)`` logged in the label; hvp is asserted to raise. ``check_grads`` is not used on the CG path
because its finite-difference step is below the stopping accuracy of the solve. The SLQ logdet above ``DENSE_LIMIT`` is
exercised by lowering the module limit in ``test_slq_logdet_rule_is_the_probe_trace`` (first order only).
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy, hypothesis and equinox signatures (docs/decisions/tooling.md)
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from sibling import load_sibling

from satobs.noise import sumcov
from satobs.noise._entries_sumcov import ENTRIES
from satobs.noise.operator import derivative_wrt_coordinates
from satobs.testing import noise_strategies_sumcov as frag
from satobs.testing.strategies import NON_SMOOTH_MARGIN
from satobs.testing.tolerances import assert_roundoff, assert_statistical, roundoff_atol, unit_roundoff

pytestmark = pytest.mark.ad

common = load_sibling("tests/ad/noise/_ad_common.py")

DTYPE = "float64"
KEY = frag.KEY
META = ENTRIES[0].metadata
CG_FUNCTIONS = ("solve",)
H_MAX = common.TAYLOR_H_MAX / 16  # kernels in range_ down to 0.25 spacings have higher-order terms until h is small


def _cases() -> list[Any]:
    return [pytest.param(fn, mode, id=f"{fn}-{mode}") for fn, modes in frag.SUBJECTS_AD[KEY].items() for mode in modes]


def _scalar(f: Any, w: Any) -> Any:
    """Scalar contraction ``w . f(theta)`` used by hvp (design 5.1)."""
    return lambda *theta: jnp.vdot(w, f(*theta))


def _factor(function: str, sub: frag.NoiseSubject) -> float:
    if function not in CG_FUNCTIONS:
        return 1.0
    op: Any = sub.operator
    return common.cg_solver_factor(sub.cond, op.solve_config.rtol, DTYPE)


def _vjp_matches_jacobian(f: Any, theta: Any, *, factor: float, n: int, label: str) -> None:
    """vjp(w) equals the rows w . J assembled from forward-mode columns (the CG path: both stop at ``rtol``)."""
    out, pull = jax.vjp(f, *theta)
    w = common.random_tree(common.base_key(), out, unit=False)
    got = pull(w)
    for i, g in enumerate(got):
        e = tuple(jnp.ones_like(t) if j == i else jnp.zeros_like(t) for j, t in enumerate(theta))
        col = jax.jvp(f, theta, e)[1]
        scale = common.tree_norm(col) * common.tree_norm(w) * factor
        assert_roundoff(
            float(g) - float(jnp.vdot(col, w)), scale=scale, n_ops=4 * n * n, dtype=DTYPE, label=f"{label} param {i}"
        )


def _check(function: str, mode: str, sub: frag.NoiseSubject) -> None:
    f, theta = frag.AD_FUNCTIONS[KEY](sub.inputs, function)
    out = f(*theta)
    n = sub.operator.size
    label = f"{KEY} {function} {mode} n={n}"
    if mode == "hvp":
        w = common.random_tree(common.base_key(), out, unit=False)
        common.run_check_grads(_scalar(f, w), theta, "hvp")
        return
    if function in CG_FUNCTIONS:
        if mode == "jvp":
            common.assert_taylor(f, theta, key=common.base_key(), label=label, dtype=DTYPE, h_max=H_MAX)
        else:
            _vjp_matches_jacobian(f, theta, factor=_factor(function, sub), n=n, label=label)
        return
    common.run_check_grads(f, theta, mode)
    if mode == "jvp":
        common.assert_taylor(f, theta, key=common.base_key(), label=label, dtype=DTYPE, h_max=H_MAX)


@pytest.mark.parametrize(("function", "mode"), _cases())
@given(sub=frag.SUBJECTS[KEY](ad=True))
def test_ad_sum(sub: frag.NoiseSubject, function: str, mode: str):
    """Taylor slopes, check_grads and the CG comparison of the declared (function, mode) of the sum."""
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


@given(sub=frag.SUBJECTS[KEY](ad=True))
def test_ad_undeclared_raises(sub: frag.NoiseSubject):
    """Second-order solve, an undeclared function name and coordinate derivatives raise ValueError."""
    assert set(frag.SUBJECTS_AD[KEY]) <= set(common.FUNCTIONS)
    with pytest.raises(ValueError, match="undeclared function"):
        frag.AD_FUNCTIONS[KEY](sub.inputs, "log_prob")
    f, theta = frag.AD_FUNCTIONS[KEY](sub.inputs, "solve")
    w = common.random_tree(common.base_key(), f(*theta), unit=False)
    common.assert_undeclared_raises(_scalar(f, w), theta, "hvp", match="second-order")
    with pytest.raises(ValueError, match="undeclared AD mode"):
        derivative_wrt_coordinates("grid")


def test_slq_logdet_rule_is_the_probe_trace(monkeypatch: pytest.MonkeyPatch):
    """Above ``DENSE_LIMIT`` (lowered) the logdet is SLQ: jvp and vjp equal ``mean z' C^-1 (dC z)`` of the same probes.

    The value of an SLQ estimate is not the function whose derivative is taken (design 5.1), so a Taylor test of the
    value does not apply. Checked: the rule equals the probe mean computed densely (round-off times the CG solver
    factor), the probe ensemble is within 5 SE of the dense trace, jvp and vjp agree, and hvp raises.
    """
    monkeypatch.setattr(sumcov, "DENSE_LIMIT", 8)
    inputs: dict[str, Any] = {
        "shape": frag.SHAPES[0],
        "family": "exponential",
        "nu": 0.5,
        "precond": "circulant_sum",
        "sill": 1.3,
        "range_": 1.5,
        "nugget": 0.4,
    }
    n = frag.SUBJECT_SIZE

    def f(sill: Any, range_: Any, nugget: Any) -> Any:
        return frag._make(inputs, sill, range_, nugget).logdet()  # pyright: ignore[reportPrivateUsage]

    def dense_of(sill: Any, range_: Any, nugget: Any) -> Any:
        # the terms' dense matrices: SumCovariance.dense() itself raises while the limit is lowered
        return sum(t.dense() for t in frag._make(inputs, sill, range_, nugget).terms)  # pyright: ignore[reportPrivateUsage]

    theta = tuple(jnp.asarray(inputs[k]) for k in ("sill", "range_", "nugget"))
    op: Any = frag._make(inputs, *theta)  # pyright: ignore[reportPrivateUsage]
    assert op.is_exact_logdet is False
    c = dense_of(*theta)
    z = sumcov._probe_vectors(op.probes, n, c.dtype)  # pyright: ignore[reportPrivateUsage]
    factor = common.cg_solver_factor(float(np.linalg.cond(np.asarray(c))), op.solve_config.rtol, DTYPE)
    _, pull = jax.vjp(f, *theta)
    reverse = pull(jnp.ones(()))
    for i in range(len(theta)):
        e = tuple(jnp.ones_like(x) if j == i else jnp.zeros_like(x) for j, x in enumerate(theta))
        got = float(jax.jvp(f, theta, e)[1])
        dc = jax.jvp(dense_of, theta, e)[1]
        exact = float(jnp.trace(jnp.linalg.solve(c, dc)))
        per_probe = jnp.asarray([jnp.vdot(zk, jnp.linalg.solve(c, dc @ zk)) for zk in z])
        label = f"sum slq logdet param {i}"
        assert_roundoff(
            got - float(jnp.mean(per_probe)),
            scale=float(jnp.max(jnp.abs(per_probe))) * factor,
            n_ops=4 * n * n,
            dtype=DTYPE,
            label=f"{label} rule vs probe mean",
        )
        assert_roundoff(
            float(reverse[i]) - got,
            scale=max(abs(got), float(jnp.max(jnp.abs(per_probe)))) * factor,
            n_ops=4 * n * n,
            dtype=DTYPE,
            label=f"{label} vjp vs jvp",
        )
        lab = f"{label} probe ensemble vs dense trace"
        if float(jnp.std(per_probe)) <= roundoff_atol(4 * n * n, abs(exact), DTYPE):  # dC proportional to C: exact
            assert_roundoff(
                float(jnp.mean(per_probe)) - exact, scale=abs(exact), n_ops=4 * n * n, dtype=DTYPE, label=lab
            )
        else:
            assert_statistical(np.asarray(per_probe), target=exact, label=lab)
    common.assert_undeclared_raises(f, theta, "hvp", match="second-order")
