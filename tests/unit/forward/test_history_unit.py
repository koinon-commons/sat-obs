"""Unit tests for satobs.forward.history (design phase-03 section 2.1; no registry key).

Laws checked: the step and exponential-approach definitions of section 2.1, the exact values at the onset time and
finite gradients of the double-where selection (rules in .claude/rules/jax.md).
"""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from satobs.forward.history import AbstractTimeHistory, ConstantHistory, ExponentialHistory, StepHistory
from satobs.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

# XLA on CPU flushes subnormal floats to zero, so draws exclude them (a platform property, not a model one).
_T0 = st.floats(-50.0, 50.0, allow_subnormal=False)
_TAU = st.floats(0.1, 30.0, allow_subnormal=False)
_TIMES = st.lists(st.floats(-100.0, 100.0, allow_subnormal=False), min_size=4, max_size=4)


def test_base_history_is_not_callable():
    """The base class carries no factor: calling it raises NotImplementedError (not an abc, see its docstring)."""
    with pytest.raises(NotImplementedError, match="AbstractTimeHistory"):
        AbstractTimeHistory()(jnp.zeros(2))


@given(times=_TIMES)
def test_constant_history_is_one(times):
    """ConstantHistory is exactly 1 at every time and keeps shape and dtype."""
    t = jnp.asarray(times)
    h = ConstantHistory()(t)
    assert h.shape == t.shape and h.dtype == t.dtype
    assert bool(jnp.all(h == 1.0))


@given(t0=_T0, times=_TIMES)
def test_step_history_values(t0, times):
    """StepHistory is 0 for t < t0 and 1 for t >= t0, exactly, including at t = t0."""
    t = jnp.asarray([*times, t0])
    h = StepHistory(t0=jnp.asarray(t0))(t)
    expected = np.where(np.asarray(t) >= t0, 1.0, 0.0)
    assert np.array_equal(np.asarray(h), expected)
    assert float(h[-1]) == 1.0


@given(t0=_T0, tau=_TAU, times=_TIMES)
def test_exponential_history_matches_definition(t0, tau, times):
    """ExponentialHistory is 1 - exp(-(t - t0)/tau) for t > t0 and exactly 0 otherwise (section 2.1)."""
    t = jnp.asarray([*times, t0])
    h = np.asarray(ExponentialHistory(t0=jnp.asarray(t0), tau=jnp.asarray(tau))(t))
    tn = np.asarray(t)
    after = tn > t0
    expected = np.where(after, 1.0 - np.exp(-np.where(after, tn - t0, 0.0) / tau), 0.0)
    assert_array_roundoff(h, expected, n_ops=4, dtype=jnp.float64, label="exponential history vs definition")
    assert np.all(h[~after] == 0.0) and np.all((h >= 0.0) & (h <= 1.0))


@given(t0=_T0, tau=_TAU)
def test_exponential_history_monotone_and_saturating(t0, tau):
    """The factor is non-decreasing in t and approaches 1 after many time constants."""
    t = t0 + tau * jnp.asarray([-1.0, 0.0, 0.5, 1.0, 5.0, 40.0])
    h = np.asarray(ExponentialHistory(t0=jnp.asarray(t0), tau=jnp.asarray(tau))(t))
    assert np.all(np.diff(h) >= 0.0)
    assert abs(h[-1] - 1.0) <= float(np.exp(-40.0)) * 2.0


def test_history_gradients_are_finite_at_and_before_onset():
    """Gradients w.r.t. t0 and tau are finite for times before, at and after t0 (double-where, no NaN)."""
    times = jnp.asarray([-3.0, 0.0, 1e-3, 2.0])

    def f(p):
        return jnp.sum(ExponentialHistory(t0=p[0], tau=p[1])(times))

    g = jax.grad(f)(jnp.asarray([0.0, 1.5]))
    assert bool(jnp.all(jnp.isfinite(g)))
    # d/dt0 of the entries after onset is -exp(-(t-t0)/tau)/tau: negative; entries at or before onset contribute 0.
    assert float(g[0]) < 0.0


def test_histories_construct_positionally_and_by_keyword():
    """Every public class is constructible both positionally and by keyword (field order, design M2)."""
    a, b = jnp.asarray(1.0), jnp.asarray(2.0)
    assert float(StepHistory(a).t0) == float(StepHistory(t0=a).t0) == 1.0
    e1, e2 = ExponentialHistory(a, b), ExponentialHistory(t0=a, tau=b)
    assert (float(e1.t0), float(e1.tau)) == (float(e2.t0), float(e2.tau)) == (1.0, 2.0)
    assert isinstance(ConstantHistory(), AbstractTimeHistory)


def test_history_is_a_valid_defaulted_field():
    """A model dataclass may default a field to ConstantHistory() after the non-default fields (design M2)."""

    class Holder(eqx.Module):
        scale: float
        history: AbstractTimeHistory = ConstantHistory()

    h = Holder(2.0)
    assert isinstance(h.history, ConstantHistory)
    assert [f.name for f in dataclasses.fields(Holder)] == ["scale", "history"]
    # The history is a pytree and survives jit as a field.
    out = eqx.filter_jit(lambda m, t: m.history(t))(h, jnp.asarray([0.0, 1.0]))
    assert bool(jnp.all(out == 1.0))
