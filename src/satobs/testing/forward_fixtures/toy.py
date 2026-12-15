"""Synthetic-metadata quadratic models for the undeclared-AD-mode test (design phase-03 section 4).

``ToyQuadratic`` is a plain ``eqx.Module`` (not an ``AbstractForwardModel``, so the registry hierarchy test does not
see it): ``displacement(params, ...) = A params + params^T B params`` per output with fixed matrices, a smooth
quadratic whose derivatives are exact at round-off. The two instances declare fewer AD modes than the real entries so
that ``forward.ad.check_declared`` and ``differentiate`` have an undeclared mode to reject.

No error terms included: deterministic, arrays only.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy signatures (docs/decisions/tooling.md)
from typing import Any

import equinox as eqx
import jax.numpy as jnp

from satobs.core.interfaces import ModelMetadata
from satobs.geometry import conventions

__all__ = ["JVP_ONLY", "JVP_VJP", "TOY_INSTANCES", "ToyQuadratic", "toy_metadata"]

_NA = "n/a: synthetic quadratic test model"


def toy_metadata(key: str, ad_modes: tuple[str, ...]) -> ModelMetadata:
    """Return synthetic metadata declaring ``ad_modes`` for the toy model of registry key ``key``."""
    return ModelMetadata(
        key=key,
        name="Toy quadratic (undeclared AD mode fixture)",
        references=("derived:toy-quadratic",),
        ad_modes=ad_modes,
        non_smooth=(),
        invariants=(),
        validity={},
        conventions=conventions.standard_conventions(reference_point=_NA, reference_date=_NA),
    )


class ToyQuadratic(eqx.Module):
    """``f(p) = lin @ p + (p . quad p)``: three outputs of three parameters, exact first and second derivatives."""

    metadata: ModelMetadata = eqx.field(static=True)
    lin: Any = eqx.field(default_factory=lambda: jnp.array([[1.0, 2.0, 0.5], [0.0, -1.0, 3.0], [2.0, 0.0, 1.0]]))
    quad: Any = eqx.field(default_factory=lambda: jnp.array([[1.0, 0.5, 0.0], [0.5, 2.0, -1.0], [0.0, -1.0, 0.5]]))

    def __call__(self, params: Any) -> Any:
        """Return the three outputs at ``params`` (shape ``(3,)``)."""
        return self.lin @ params + params @ self.quad @ params * jnp.array([1.0, -2.0, 0.5])


JVP_ONLY = ToyQuadratic(toy_metadata("toy.quadratic_jvp", ("jvp",)))
JVP_VJP = ToyQuadratic(toy_metadata("toy.quadratic_jvp_vjp", ("jvp", "vjp")))
TOY_INSTANCES: tuple[ToyQuadratic, ...] = (JVP_ONLY, JVP_VJP)
