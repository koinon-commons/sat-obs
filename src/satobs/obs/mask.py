"""Masking of displacement stacks (design phase-01 2.10, D4'').

Discretization: none. ``ApplyMask`` is linear in ``values`` for a fixed mask. AD modes: jvp, vjp, hvp; no non-smooth
points; the mask is boolean and never differentiated. Claimed invariants: provenance_propagation. Known limitations:
dense matrices are limited to n <= 4096.

Notes
-----
Masks are True for valid. Every operation reads ``jnp.where(mask, values, 0)``, so masked outputs are exactly 0 and NaN
under the mask reaches neither outputs nor gradients. ``matrix(spec) = diag(vec(mask & spec.mask))``; the covariance of
the output is M C M^T (Lohman and Simons 2005, doi:10.1029/2004GC000841). Sign convention, reference point and date are
unchanged from the input spec. Provenance: the output provenance is the input object.
"""

import math
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float

from satobs.core.interfaces import DisplacementStack, ModelMetadata, StackSpec
from satobs.geometry import conventions
from satobs.obs.provenance import propagate
from satobs.obs.stack import MAX_DENSE, AbstractStackTransform

__all__ = ["ApplyMask", "mask_from_coherence", "masked_values"]

_APPLY_MASK_METADATA = ModelMetadata(
    key="obs.apply_mask",
    name="Intersect a stack mask with a boolean mask",
    references=("doi:10.1029/2004GC000841",),
    ad_modes=("jvp", "vjp", "hvp"),
    non_smooth=(),
    invariants=("provenance_propagation",),
    validity={},
    conventions=conventions.standard_conventions(),
)


def _check_dense_size(n: int) -> None:
    if n > MAX_DENSE:
        raise ValueError(f"dense operator size n={n} exceeds {MAX_DENSE}")


def masked_values(stack: DisplacementStack) -> Float[Array, "epoch pixel"]:
    """Return ``jnp.where(mask, values, 0)``; NaN under the mask never appears in the result."""
    return jnp.where(stack.spec.mask, stack.values, 0.0)


def mask_from_coherence(coherence: Float[Array, "epoch pixel"], threshold: float) -> Bool[Array, "epoch pixel"]:
    """Return ``coherence >= threshold`` (True is valid); NaN coherence is invalid.

    Raises
    ------
    ValueError
        If ``threshold`` is not in [0, 1] (NaN included).
    """
    if not 0.0 <= float(threshold) <= 1.0 or math.isnan(float(threshold)):
        raise ValueError(f"threshold={threshold}; expected a value in [0, 1]")
    return coherence >= threshold


class ApplyMask(AbstractStackTransform):
    """Intersect the stack mask with ``mask`` (True is valid); removed entries become exactly 0."""

    mask: Bool[Array, "epoch pixel"]

    def __check_init__(self) -> None:
        """Validate that the mask is boolean (concrete or traced dtype)."""
        if jnp.asarray(self.mask).dtype != jnp.bool_ and not isinstance(self.mask, jax.ShapeDtypeStruct):
            raise ValueError(f"ApplyMask.mask dtype {jnp.asarray(self.mask).dtype}; expected bool mask")

    metadata: ClassVar[ModelMetadata] = _APPLY_MASK_METADATA  # pyright: ignore[reportIncompatibleVariableOverride]  # CP2 fallback

    def _check_shape(self, spec: StackSpec) -> None:
        if jnp.shape(self.mask) != jnp.shape(spec.mask):
            raise ValueError(f"ApplyMask.mask shape {jnp.shape(self.mask)}; expected {jnp.shape(spec.mask)}")

    def __call__(self, stack: DisplacementStack) -> DisplacementStack:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Return the stack with mask ``mask & spec.mask``; masked values are exactly 0; provenance unchanged."""
        self._check_shape(stack.spec)
        new_mask = stack.spec.mask & self.mask
        spec = StackSpec(
            pixels=stack.spec.pixels,
            epochs=stack.spec.epochs,
            mask=new_mask,
            los_sign=stack.spec.los_sign,
            reference_pixel=stack.spec.reference_pixel,
            reference_epoch=stack.spec.reference_epoch,
        )
        return DisplacementStack(
            values=jnp.where(new_mask, stack.values, 0.0),
            spec=spec,
            provenance=propagate(stack.provenance),
            coherence=stack.coherence,
        )

    def matrix(self, spec: StackSpec) -> Float[Array, "n n"]:
        """Return ``diag(vec(mask & spec.mask))``."""
        self._check_shape(spec)
        n = int(np.prod(jnp.shape(spec.mask)))
        _check_dense_size(n)
        return jnp.diag(jnp.reshape(spec.mask & self.mask, (-1,)).astype(jnp.result_type(spec.pixels)))
