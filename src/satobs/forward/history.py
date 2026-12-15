"""Time histories: dimensionless factors in [0, 1] that multiply a static displacement field (design phase-03 2.1).

Times are float days since 1970-01-01T00:00:00Z (``core/units``). The onset time ``t0`` and the time constant
``tau`` are fields of the history, never part of a model's ``params``; times are never differentiated in this phase.

Notes
-----
``StepHistory``: 0 for ``t < t0``, 1 for ``t >= t0``. ``ExponentialHistory``: ``1 - exp(-(t - t0) / tau)`` for
``t > t0`` and 0 otherwise. Both are non-smooth at ``t = t0`` (a jump and a kink respectively). The selection is a
``jnp.where`` with a safe argument so the unselected branch is finite and gradients with respect to ``t0`` and
``tau`` are never NaN.

No error terms included: deterministic factors, no provenance (arrays only).
"""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

__all__ = ["AbstractTimeHistory", "ConstantHistory", "ExponentialHistory", "StepHistory"]


class AbstractTimeHistory(eqx.Module):
    """A dimensionless time factor in [0, 1], evaluated at times in days.

    Deliberately not an ``abc`` abstract class: the Phase 01 hierarchy test (``tests/unit/core/test_interfaces.py``)
    treats every abstract ``eqx.Module`` under ``satobs`` as a registrable model root. This is plain support, so the
    base ``__call__`` raises ``NotImplementedError`` instead (deviation from design 2.1, recorded in phase 03 step 0).
    """

    def __call__(self, times: Float[Array, " time"]) -> Float[Array, " time"]:
        """Return the factor at each time (days); implemented by every concrete history."""
        raise NotImplementedError(f"{type(self).__name__} does not implement __call__")


class ConstantHistory(AbstractTimeHistory):
    """Factor 1 at every time."""

    def __call__(self, times: Float[Array, " time"]) -> Float[Array, " time"]:
        """Return ones with the shape and dtype of ``times``."""
        return jnp.ones_like(times)


class StepHistory(AbstractTimeHistory):
    """Factor 0 for ``t < t0`` and 1 for ``t >= t0`` (non-smooth at ``t = t0``)."""

    t0: Float[Array, ""]

    def __call__(self, times: Float[Array, " time"]) -> Float[Array, " time"]:
        """Return the step factor."""
        return jnp.where(times >= self.t0, jnp.ones_like(times), jnp.zeros_like(times))


class ExponentialHistory(AbstractTimeHistory):
    """Factor ``1 - exp(-(t - t0)/tau)`` for ``t > t0``, else 0 (kink at ``t = t0``)."""

    t0: Float[Array, ""]
    tau: Float[Array, ""]

    def __call__(self, times: Float[Array, " time"]) -> Float[Array, " time"]:
        """Return the exponential-approach factor; the unselected branch gets a safe argument (double where)."""
        after = times > self.t0
        dt = jnp.where(after, times - self.t0, jnp.ones_like(times))
        return jnp.where(after, 1.0 - jnp.exp(-dt / self.tau), jnp.zeros_like(times))
