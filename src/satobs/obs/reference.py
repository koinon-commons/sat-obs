"""Re-referencing of displacement stacks in space and time (design phase-01 2.9, D4', D4'').

Discretization: none. Both maps are linear in ``values`` for a fixed mask. AD modes: jvp, vjp, hvp; no non-smooth
points. Claimed invariants: reference_invariance, provenance_propagation. Known limitations: dense matrices are limited
to n <= 4096; the value at a masked reference makes the whole epoch (point) or pixel history (epoch) masked.

Notes
-----
(D4') ReferencePoint: y[e,p] = x[e,p] - x[e,r]; ReferenceEpoch: y[e,p] = x[e,p] - x[k,p]. Rows of the reference are
exactly zero, so the referenced value and the covariance diagonal there are exactly 0.
(D4'') ``matrix(spec) = diag(vec(out_mask)) @ R`` with R the unmasked operator and
out_mask = in_mask & (reference valid); hence apply == matrix @ vec(masked_values) exactly and the output covariance is
M C M^T (Lohman and Simons 2005, doi:10.1029/2004GC000841). Sign convention: unchanged from the input spec. The
reference point is ``spec.reference_pixel`` and the reference date ``epochs[spec.reference_epoch]`` (see
``conventions.REFERENCE_POINT`` and ``REFERENCE_DATE``).
Provenance: the output provenance is the input object.
"""

from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from satobs.core.interfaces import DisplacementStack, ModelMetadata, StackSpec
from satobs.geometry import conventions
from satobs.obs.provenance import propagate
from satobs.obs.stack import MAX_DENSE, AbstractStackTransform

__all__ = ["ReferenceEpoch", "ReferencePoint"]

_REFS = ("doi:10.1029/2004GC000841",)
_AD = ("jvp", "vjp", "hvp")
_CONVENTIONS = conventions.standard_conventions()
_POINT_METADATA = ModelMetadata(
    key="obs.reference_point",
    name="Re-reference a stack to a pixel at every epoch (D4')",
    references=_REFS,
    ad_modes=_AD,
    non_smooth=(),
    invariants=("reference_invariance", "provenance_propagation"),
    validity={},
    conventions=_CONVENTIONS,
)
_EPOCH_METADATA = ModelMetadata(
    key="obs.reference_epoch",
    name="Re-reference a stack to an epoch at every pixel (D4')",
    references=_REFS,
    ad_modes=_AD,
    non_smooth=(),
    invariants=("reference_invariance", "provenance_propagation"),
    validity={},
    conventions=_CONVENTIONS,
)


def _check_dense_size(n: int) -> None:
    if n > MAX_DENSE:
        raise ValueError(f"dense operator size n={n} exceeds {MAX_DENSE}")


def _shape(spec: StackSpec) -> tuple[int, int]:
    ne, npx = jnp.shape(spec.mask)
    return int(ne), int(npx)


def _check_index(name: str, idx: int, bound: int) -> None:
    if not 0 <= idx < bound:
        raise ValueError(f"{name}={idx} outside [0, {bound})")


def _rebuild(stack: DisplacementStack, values: Array, mask: Array, ref_pixel: int, ref_epoch: int) -> DisplacementStack:
    spec = StackSpec(
        pixels=stack.spec.pixels,
        epochs=stack.spec.epochs,
        mask=mask,
        los_sign=stack.spec.los_sign,
        reference_pixel=ref_pixel,
        reference_epoch=ref_epoch,
    )
    return DisplacementStack(
        values=values, spec=spec, provenance=propagate(stack.provenance), coherence=stack.coherence
    )


class ReferencePoint(AbstractStackTransform):
    """Subtract the value at pixel ``pixel`` from every pixel, epoch by epoch; a masked reference masks the epoch."""

    pixel: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the reference pixel index."""
        if self.pixel < 0:
            raise ValueError(f"ReferencePoint.pixel={self.pixel}; expected a non-negative pixel index")

    metadata: ClassVar[ModelMetadata] = _POINT_METADATA  # pyright: ignore[reportIncompatibleVariableOverride]  # CP2 fallback

    def __call__(self, stack: DisplacementStack) -> DisplacementStack:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Return y[e,p] = x[e,p] - x[e,r], mask[e,:] &= mask[e,r]; masked outputs and the reference are 0."""
        mask = stack.spec.mask
        _check_index("ReferencePoint.pixel (pixel index)", self.pixel, jnp.shape(mask)[1])
        x = jnp.where(mask, stack.values, 0.0)
        out_mask = mask & mask[:, self.pixel : self.pixel + 1]
        y = jnp.where(out_mask, x - x[:, self.pixel : self.pixel + 1], 0.0)
        return _rebuild(stack, y, out_mask, self.pixel, stack.spec.reference_epoch)

    def matrix(self, spec: StackSpec) -> Float[Array, "n n"]:
        """Return ``diag(vec(out_mask)) @ blockdiag_e(I - 1 e_r^T)``; reference rows are exactly 0."""
        ne, npx = _shape(spec)
        _check_dense_size(ne * npx)
        _check_index("ReferencePoint.pixel (pixel index)", self.pixel, npx)
        dtype = jnp.result_type(spec.pixels)
        eye = jnp.eye(npx, dtype=dtype)
        block = eye - jnp.outer(jnp.ones(npx, dtype=dtype), eye[self.pixel])
        block = block.at[self.pixel].set(jnp.zeros(npx, dtype=dtype))  # exactly 0 by construction
        r = jnp.kron(jnp.eye(ne, dtype=dtype), block)
        mask = spec.mask
        out_mask = jnp.reshape(mask & mask[:, self.pixel : self.pixel + 1], (-1,))
        return jnp.where(out_mask[:, None], r, 0.0)


class ReferenceEpoch(AbstractStackTransform):
    """Subtract the epoch ``epoch`` from every epoch, pixel by pixel; a masked reference entry masks the pixel."""

    epoch: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the reference epoch index."""
        if self.epoch < 0:
            raise ValueError(f"ReferenceEpoch.epoch={self.epoch}; expected a non-negative epoch index")

    metadata: ClassVar[ModelMetadata] = _EPOCH_METADATA  # pyright: ignore[reportIncompatibleVariableOverride]  # CP2 fallback

    def __call__(self, stack: DisplacementStack) -> DisplacementStack:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Return y[e,p] = x[e,p] - x[k,p] with mask[:,p] &= mask[k,p]; masked outputs and epoch k are exactly 0."""
        mask = stack.spec.mask
        _check_index("ReferenceEpoch.epoch (epoch index)", self.epoch, jnp.shape(mask)[0])
        x = jnp.where(mask, stack.values, 0.0)
        out_mask = mask & mask[self.epoch : self.epoch + 1, :]
        y = jnp.where(out_mask, x - x[self.epoch : self.epoch + 1, :], 0.0)
        return _rebuild(stack, y, out_mask, stack.spec.reference_pixel, self.epoch)

    def matrix(self, spec: StackSpec) -> Float[Array, "n n"]:
        """Return ``diag(vec(out_mask)) @ ((I - 1 e_k^T) kron I)``; reference-epoch rows are exactly 0."""
        ne, npx = _shape(spec)
        _check_dense_size(ne * npx)
        _check_index("ReferenceEpoch.epoch (epoch index)", self.epoch, ne)
        dtype = jnp.result_type(spec.pixels)
        eye = jnp.eye(ne, dtype=dtype)
        block = eye - jnp.outer(jnp.ones(ne, dtype=dtype), eye[self.epoch])
        block = block.at[self.epoch].set(jnp.zeros(ne, dtype=dtype))
        r = jnp.kron(block, jnp.eye(npx, dtype=dtype))
        mask = spec.mask
        out_mask = jnp.reshape(mask & mask[self.epoch : self.epoch + 1, :], (-1,))
        return jnp.where(out_mask[:, None], r, 0.0)
