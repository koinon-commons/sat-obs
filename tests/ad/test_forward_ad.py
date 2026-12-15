"""AD tests of the Phase 03 forward models and the observation operator (design phase-03 section 4; criterion P03-C06).

Cases are parametrised over the registry, never a hand list: ``select(entries=FORWARD_ALL, ad_mode=mode)`` gives the
(entry, mode) pairs, so a model that drops a mode loses its case visibly and ``test_no_real_entry_lacks_a_mode``
fails. Inputs come from the model fixtures with ``ad=True``: they stay at least ``ad_margin(set, k)`` from every
declared non-smooth set, and ``test_ad_inputs_keep_the_margin`` asserts that through the fixture predicates. The
differentiated function is ``Subject.ad`` (``params -> prediction`` with every other input closed over; for the
operator, ``predict`` at fixed ``spec``). The margins are design parameters from
``docs/design/phase-03-measurements/``, never tolerances. Undeclared modes raise ``UndeclaredADModeError`` (synthetic
metadata of ``forward_fixtures/toy.py``, since every real entry declares all three modes).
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
from jax.test_util import check_grads

from satobs.forward.ad import MODES, UndeclaredADModeError, check_declared, differentiate
from satobs.registry import keys, select
from satobs.registry.forward_entries import FORWARD_ALL
from satobs.testing.forward_fixtures.toy import JVP_ONLY, JVP_VJP, TOY_INSTANCES
from satobs.testing.forward_strategies import FORWARD_AD_MARGIN, forward_subjects, on_set
from satobs.testing.jaxprs import backward_jaxpr, primitive_counts
from satobs.testing.strategies import FD_STEP, Subject
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff, assert_taylor_slopes

pytestmark = pytest.mark.ad

DTYPE = "float64"
SEED_V, SEED_W = 20261, 20262  # named seeds of the direction v and the weights w (drawn once per case)
ORDER = {"jvp": 1, "vjp": 1, "hvp": 2}
CHECK_MODES = {"jvp": ("fwd",), "vjp": ("rev",), "hvp": ("fwd", "rev")}
CASES = [(e, m) for m in MODES for e in select(entries=FORWARD_ALL, ad_mode=m)]
IDS = [f"{e.metadata.key}-{m}" for e, m in CASES]
ENTRIES = list(FORWARD_ALL)
ENTRY_IDS = [e.metadata.key for e in ENTRIES]
_TAYLOR_LEVELS = 6


def _ad(sub: Subject) -> tuple[Any, Any]:
    assert sub.ad is not None
    fn, (x,) = sub.ad
    return fn, jnp.asarray(x)


def _direction(x: Any) -> Any:
    return jax.random.normal(jax.random.PRNGKey(SEED_V), x.shape)


def _weights(fn: Any, x: Any) -> Any:
    return jax.random.normal(jax.random.PRNGKey(SEED_W), jnp.shape(fn(x)))


def _n_ops(x: Any, out: Any) -> int:
    """Operation count stated for the dot-product tests: 8 per entry of the output times the parameter count."""
    return 8 * int(np.size(out)) * int(x.size) + 64


# ------------------------------------------------------------------------------------------ declared modes


@pytest.mark.parametrize(("entry", "mode"), CASES, ids=IDS)
@given(data=st.data())
def test_declared_mode_check_grads(data: Any, entry: Any, mode: str) -> None:
    """check_grads in the declared mode at eps = FD_STEP[k] with JAX default tolerances, away from non-smooth sets."""
    sub = data.draw(forward_subjects(entry, ad=True))
    fn, x = _ad(sub)

    def f(p: Any) -> Any:
        return fn(jnp.asarray(p))  # check_grads passes NumPy arrays to its finite-difference calls

    k = ORDER[mode]
    check_grads(f, (x,), order=k, modes=CHECK_MODES[mode], eps=FD_STEP[k])


@pytest.mark.parametrize("entry", select(entries=FORWARD_ALL, ad_mode="jvp"), ids=lambda e: e.metadata.key)
@given(data=st.data())
def test_taylor_slopes_of_jvp(data: Any, entry: Any) -> None:
    """Taylor remainders r0 (slope 1) and r1 (slope 2) of F(p + h v), with J v from ``differentiate``."""
    sub = data.draw(forward_subjects(entry, ad=True))
    fn, x = _ad(sub)
    v = _direction(x)
    jv = differentiate(fn, entry.metadata, "jvp")(x, v)
    f0 = fn(x)
    margins = [FORWARD_AD_MARGIN[entry.metadata.key](s, 2) for s in entry.metadata.non_smooth]
    h_max = 0.25 * min([m for m in margins if m > 0.0] + [1.0]) / float(jnp.max(jnp.abs(v)))
    hs = [h_max * 2.0**-i for i in range(_TAYLOR_LEVELS)]
    r0 = [float(jnp.max(jnp.abs(fn(x + h * v) - f0))) for h in hs]
    r1 = [float(jnp.max(jnp.abs(fn(x + h * v) - f0 - h * jv))) for h in hs]
    scale = float(jnp.max(jnp.abs(f0))) + float(jnp.max(jnp.abs(jv))) * h_max
    assert_taylor_slopes(hs, r0, r1, scale=scale, label=f"{entry.metadata.key} jvp taylor", dtype=DTYPE)


@pytest.mark.parametrize("entry", select(entries=FORWARD_ALL, ad_mode="vjp"), ids=lambda e: e.metadata.key)
@given(data=st.data())
def test_adjoint_dot_product(data: Any, entry: Any) -> None:
    """<J v, w> = <v, J^T w> from ``differentiate`` jvp and vjp, at round-off with ``n_ops`` stated by ``_n_ops``."""
    sub = data.draw(forward_subjects(entry, ad=True))
    fn, x = _ad(sub)
    v, w = _direction(x), _weights(fn, x)
    jv = differentiate(fn, entry.metadata, "jvp")(x, v)
    jtw = differentiate(fn, entry.metadata, "vjp")(x, w)
    lhs, rhs = float(jnp.vdot(jv, w)), float(jnp.vdot(v, jtw))
    scale = float(jnp.vdot(jnp.abs(jv), jnp.abs(w))) + float(jnp.vdot(jnp.abs(v), jnp.abs(jtw)))
    assert_roundoff(lhs - rhs, scale=scale, n_ops=_n_ops(x, jv), dtype=DTYPE, label=f"{entry.metadata.key} dot-product")


@pytest.mark.parametrize("entry", select(entries=FORWARD_ALL, ad_mode="hvp"), ids=lambda e: e.metadata.key)
@given(data=st.data())
def test_hvp_scalarisation_and_symmetry(data: Any, entry: Any) -> None:
    """H v of f(x) = <w, F(x)> equals the dense ``jacfwd(jacrev(f)) v`` and <a, H b> = <b, H a> at round-off."""
    sub = data.draw(forward_subjects(entry, ad=True))
    fn, x = _ad(sub)
    w = _weights(fn, x)
    hvp = differentiate(fn, entry.metadata, "hvp", weights=w)
    a = _direction(x)
    b = jax.random.normal(jax.random.PRNGKey(SEED_W + 1), x.shape)

    def scalar(p: Any) -> Any:
        return jnp.vdot(w, fn(p))

    dense = jax.jacfwd(jax.jacrev(scalar))(x)
    got = hvp(x, a)
    n = _n_ops(x, got)
    assert_array_roundoff(got, dense @ a, n_ops=n, dtype=DTYPE, label=f"{entry.metadata.key} hvp vs dense")
    ha, hb = hvp(x, a), hvp(x, b)
    scale = float(jnp.vdot(jnp.abs(b), jnp.abs(ha))) + float(jnp.vdot(jnp.abs(a), jnp.abs(hb)))
    sym = float(jnp.vdot(b, ha) - jnp.vdot(a, hb))
    assert_roundoff(sym, scale=scale, n_ops=n, dtype=DTYPE, label=f"{entry.metadata.key} hvp symmetry")


@pytest.mark.parametrize("entry", ENTRIES, ids=ENTRY_IDS)
@given(data=st.data())
def test_ad_inputs_keep_the_margin(data: Any, entry: Any) -> None:
    """The drawn AD inputs are not within ``ad_margin(set, 2)`` of any declared set that has a positive margin."""
    sub = data.draw(forward_subjects(entry, ad=True))
    key = entry.metadata.key
    for name in entry.metadata.non_smooth:
        margin = FORWARD_AD_MARGIN[key](name, 2)
        if margin > 0.0:
            assert not on_set(key, name, sub.inputs, margin), f"{key}: inside the margin of {name!r}"


@pytest.mark.parametrize("entry", ENTRIES, ids=ENTRY_IDS)
@given(data=st.data())
def test_margin_separates_the_set(data: Any, entry: Any) -> None:
    """Margin self-test: a predicate with a positive margin is True at a huge margin and False at the AD margin."""
    sub = data.draw(forward_subjects(entry, ad=True))
    key = entry.metadata.key
    for name in entry.metadata.non_smooth:
        margin = FORWARD_AD_MARGIN[key](name, 2)
        if margin > 0.0:
            assert on_set(key, name, sub.inputs, 1.0e12), f"{key}: predicate of {name!r} never fires"
            assert not on_set(key, name, sub.inputs, margin)


@pytest.mark.parametrize("entry", ENTRIES, ids=ENTRY_IDS)
@given(data=st.data())
def test_no_while_loop_in_forward_and_backward_jaxprs(data: Any, entry: Any) -> None:
    """No ``while`` primitive in the forward or the reverse-mode jaxpr: no loop is differentiated (section 2.9)."""
    sub = data.draw(forward_subjects(entry, ad=True))
    fn, x = _ad(sub)
    w = _weights(fn, x)

    def scalar(p: Any) -> Any:
        return jnp.vdot(w, fn(p))

    assert primitive_counts(jax.make_jaxpr(fn)(x)).get("while", 0) == 0
    assert primitive_counts(backward_jaxpr(scalar, x)).get("while", 0) == 0


def test_every_entry_has_all_cases() -> None:
    """Each registry entry appears once per declared mode and the case list is not empty."""
    assert CASES
    assert len(CASES) == sum(len(e.metadata.ad_modes) for e in FORWARD_ALL)


# ----------------------------------------------------------------------------------------- undeclared modes


def test_no_real_entry_lacks_a_mode() -> None:
    """Every real forward entry declares jvp, vjp and hvp (Q7); a dropped mode is a visible decision."""
    for e in FORWARD_ALL:
        assert set(e.metadata.ad_modes) == set(MODES), e.metadata.key
    assert len(select(entries=FORWARD_ALL, ad_mode="hvp")) == len(FORWARD_ALL)
    assert keys(select(entries=FORWARD_ALL, ad_mode="no_such_mode")) == ()


UNDECLARED = [(m, mode) for m in TOY_INSTANCES for mode in MODES if mode not in m.metadata.ad_modes]
UNDECLARED_IDS = [f"{m.metadata.key}-{mode}" for m, mode in UNDECLARED]


def test_undeclared_cases_are_the_designed_ones() -> None:
    """Mode vjp and hvp for the jvp-only instance, hvp for the jvp and vjp instance; never empty."""
    assert {(m.metadata.key, mode) for m, mode in UNDECLARED} == {
        (JVP_ONLY.metadata.key, "vjp"),
        (JVP_ONLY.metadata.key, "hvp"),
        (JVP_VJP.metadata.key, "hvp"),
    }


@pytest.mark.parametrize(("model", "mode"), UNDECLARED, ids=UNDECLARED_IDS)
def test_undeclared_mode_raises(model: Any, mode: str) -> None:
    """``check_declared`` and ``differentiate`` raise UndeclaredADModeError naming the key, mode and declared modes."""
    meta = model.metadata
    for call in (lambda: check_declared(meta, mode), lambda: differentiate(model, meta, mode, weights=jnp.ones(3))):
        with pytest.raises(UndeclaredADModeError) as err:
            call()
        text = str(err.value)
        assert meta.key in text and repr(mode) in text and str(tuple(meta.ad_modes)) in text


@pytest.mark.parametrize("model", TOY_INSTANCES, ids=[m.metadata.key for m in TOY_INSTANCES])
def test_declared_modes_of_toy_match_dense_derivatives(model: Any) -> None:
    """The synthetic quadratic is differentiable in each mode it declares (so only the undeclared ones raise)."""
    x, v = jnp.array([0.3, -0.7, 1.1]), jnp.array([1.0, 0.5, -0.25])
    w = jnp.array([0.5, -1.0, 2.0])
    for mode in model.metadata.ad_modes:
        out = differentiate(model, model.metadata, mode, weights=w)(x, w if mode == "vjp" else v)
        if mode == "jvp":
            want = jax.jacfwd(model)(x) @ v
        elif mode == "vjp":
            want = jax.jacrev(model)(x).T @ w
        else:
            want = jax.jacfwd(jax.jacrev(lambda p: jnp.vdot(w, model(p))))(x) @ v
        assert_array_roundoff(out, want, n_ops=64, dtype=DTYPE, label=f"{model.metadata.key} {mode}")
