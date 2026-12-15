"""AD tests of noise.turbulence_grid and noise.turbulence_points (design phase-04 5.1, 5.4; criterion P04-C09).

No reference key. Cases are parametrized from the ``SUBJECTS_AD`` fragment, never a hand list:
``test_ad_turbulence_grid`` and ``test_ad_turbulence_points`` carry ids ``<function>-<mode>``; the adjoint,
Hessian-symmetry and margin cases carry ids ``<key>-<function>`` and ``<string>-<mode>``. Differentiated parameters
are ``(sill, range_)``; coordinates are static. ``matvec`` and ``sample`` are exact paths (FFT, blocked kernel,
Cholesky/embedding): Taylor slopes, ``check_grads`` and the plain round-off dot-product tests apply. ``solve`` (CG,
implicit adjoint) and ``logdet`` (SLQ probe trace) are first order: they use Taylor slopes (jvp), a Jacobian
comparison (vjp) and the adjoint identity with the CG solver factor ``max(1, cond rtol / u)`` logged in the label;
hvp of both is asserted to raise. ``check_grads`` is not used on the CG paths because its finite-difference step
(1e-8) is below the stopping accuracy ``rtol`` of the solve.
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
from satobs.noise.turbulence import _probe_vectors  # pyright: ignore[reportPrivateUsage]
from satobs.testing import noise_strategies_turbulence as frag
from satobs.testing.strategies import NON_SMOOTH_MARGIN
from satobs.testing.tolerances import assert_roundoff, assert_statistical, roundoff_atol, unit_roundoff

pytestmark = pytest.mark.ad

common = load_sibling("tests/ad/noise/_ad_common.py")

DTYPE = "float64"
GRID, POINTS = "noise.turbulence_grid", "noise.turbulence_points"
CG_FUNCTIONS = ("solve", "logdet")
H_MAX = common.TAYLOR_H_MAX / 16  # kernels in range_ down to 0.25 spacings have higher-order terms until h is small


def _cases(key: str) -> list[Any]:
    return [pytest.param(fn, mode, id=f"{fn}-{mode}") for fn, modes in frag.SUBJECTS_AD[key].items() for mode in modes]


def _scalar(f: Any, w: Any) -> Any:
    """Scalar contraction ``w . f(theta)`` used by hvp (design 5.1)."""
    return lambda *theta: jnp.vdot(w, f(*theta))


def _factor(function: str, sub: frag.NoiseSubject) -> float:
    if function not in CG_FUNCTIONS:
        return 1.0
    op: Any = sub.operator
    return common.cg_solver_factor(sub.cond, op.solve_config.rtol, DTYPE)


def _vjp_matches_jacobian(f: Any, theta: Any, *, factor: float, n: int, label: str) -> None:
    """vjp(w) equals the rows w . J assembled from forward-mode columns (the CG paths: both stop at ``rtol``)."""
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


def _logdet_jvp_matches_dense_trace(sub: frag.NoiseSubject, theta: Any, *, label: str) -> None:
    """Check the SLQ logdet jvp is the probe trace mean_k z_k' C^-1 (dC z_k), unbiased for the dense tr(C^-1 dC).

    The value of the SLQ estimate is not the function whose derivative is taken (design 5.1: the derivative is the trace
    estimate by the same probes), so a Taylor test of the value does not apply. Checked: (1) the rule equals the probe
    mean computed densely (round-off times the CG solver factor); (2) the probe ensemble is within 5 SE of the dense
    trace (design 7, C08 accounting).
    """
    op: Any = sub.operator
    inputs = sub.inputs
    n = op.size
    c = op.dense()
    z = _probe_vectors(op.probes, n, c.dtype)
    factor = _factor("logdet", sub)
    f, _ = frag.AD_FUNCTIONS[GRID if inputs["grid"] is not None else POINTS](inputs, "logdet")
    for i in range(len(theta)):
        e = tuple(jnp.ones_like(x) if j == i else jnp.zeros_like(x) for j, x in enumerate(theta))
        got = float(jax.jvp(f, theta, e)[1])
        dc = jax.jvp(lambda s, r: frag._make(inputs, s, r).dense(), theta, e)[1]
        exact = float(jnp.trace(jnp.linalg.solve(c, dc)))
        per_probe = jnp.asarray([jnp.vdot(zk, jnp.linalg.solve(c, dc @ zk)) for zk in z])
        assert_roundoff(
            got - float(jnp.mean(per_probe)),
            scale=float(jnp.max(jnp.abs(per_probe))) * factor,
            n_ops=4 * n * n,
            dtype=DTYPE,
            label=f"{label} param {i} rule vs probe mean",
        )
        spread = float(jnp.std(per_probe))
        lab = f"{label} param {i} probe ensemble vs dense trace"
        if spread <= roundoff_atol(4 * n * n, abs(exact), DTYPE):  # probe-independent (dC proportional to C): exact
            assert_roundoff(
                float(jnp.mean(per_probe)) - exact, scale=abs(exact), n_ops=4 * n * n, dtype=DTYPE, label=lab
            )
        else:
            assert_statistical(per_probe, target=exact, label=lab)


def _check(key: str, function: str, mode: str, sub: frag.NoiseSubject) -> None:
    f, theta = frag.AD_FUNCTIONS[key](sub.inputs, function)
    out = f(*theta)
    n = sub.operator.size
    label = f"{key} {function} {mode} n={n}"
    if mode == "hvp":
        w = common.random_tree(common.base_key(), out, unit=False)
        common.run_check_grads(_scalar(f, w), theta, "hvp")
        return
    if function in CG_FUNCTIONS:
        if mode == "jvp" and function == "logdet":
            _logdet_jvp_matches_dense_trace(sub, theta, label=label)
        elif mode == "jvp":
            common.assert_taylor(f, theta, key=common.base_key(), label=label, dtype=DTYPE, h_max=H_MAX)
        else:
            _vjp_matches_jacobian(f, theta, factor=_factor(function, sub), n=n, label=label)
        return
    common.run_check_grads(f, theta, mode)
    if mode == "jvp":
        common.assert_taylor(f, theta, key=common.base_key(), label=label, dtype=DTYPE, h_max=H_MAX)


@pytest.mark.parametrize(("function", "mode"), _cases(GRID))
@given(sub=frag.SUBJECTS[GRID](ad=True))
def test_ad_turbulence_grid(sub: frag.NoiseSubject, function: str, mode: str):
    """Taylor slopes, check_grads and the CG/SLQ comparisons of the declared (function, mode), grid operator."""
    _check(GRID, function, mode, sub)


@pytest.mark.parametrize(("function", "mode"), _cases(POINTS))
@given(sub=frag.SUBJECTS[POINTS](ad=True))
def test_ad_turbulence_points(sub: frag.NoiseSubject, function: str, mode: str):
    """The same checks for the blocked points operator."""
    _check(POINTS, function, mode, sub)


def _pairs(select: Any) -> list[Any]:
    return [pytest.param(k, fn, id=f"{k}-{fn}") for k, fn in sorted(select(frag.SUBJECTS_AD))]


@pytest.mark.parametrize(("key", "function"), _pairs(common.adjoint_pairs))
@given(data=st.data())
def test_ad_adjoint_identity(data: Any, key: str, function: str):
    """<jvp(v), w> = <v, vjp(w)> at round-off times the CG solver factor on solve and logdet, two draws per example."""
    sub = data.draw(frag.SUBJECTS[key](ad=True))
    f, theta = frag.AD_FUNCTIONS[key](sub.inputs, function)
    n = sub.operator.size
    factor = _factor(function, sub)
    common.adjoint_identity_draws(
        f, theta, n_ops=4 * n * n, dtype=DTYPE, label=f"{key} {function} adjoint n={n}", solver_factor=factor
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


@pytest.mark.parametrize(
    ("name", "mode"), [pytest.param(s, m, id=f"{i}-{m}") for i, s in enumerate(frag.NON_SMOOTH) for m in common.MODES]
)
def test_ad_margin_self_test(name: str, mode: str):
    """The predicate is False at the AD margin of this order and True on the hand-placed point of the set."""
    d = NON_SMOOTH_MARGIN[common.MODES[mode][0]]
    common.assert_margin_separation(
        frag.NON_SMOOTH[name],
        at_margin=frag.NON_SMOOTH_AT_MARGIN[name](d),
        on_set=frag.NON_SMOOTH_ON_SET[name](),
        margin=d,
    )
    assert d >= 100 * unit_roundoff(DTYPE) ** (1.0 / (common.MODES[mode][0] + 2))


@given(sub=frag.SUBJECTS[GRID](ad=False))
def test_ad_undeclared_raises(sub: frag.NoiseSubject):
    """Second-order solve and logdet, an undeclared function name and coordinate derivatives raise ValueError."""
    for key in (GRID, POINTS):
        assert set(frag.SUBJECTS_AD[key]) <= set(common.FUNCTIONS)
        with pytest.raises(ValueError, match="undeclared function"):
            frag.AD_FUNCTIONS[key](sub.inputs, "dense")
    for function in CG_FUNCTIONS:
        f, theta = frag.AD_FUNCTIONS[GRID](sub.inputs, function)
        w = common.random_tree(common.base_key(), f(*theta), unit=False)
        common.assert_undeclared_raises(_scalar(f, w), theta, "hvp", match="second-order")
    with pytest.raises(ValueError, match="undeclared AD mode"):
        derivative_wrt_coordinates("grid")
