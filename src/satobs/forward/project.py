"""Bridge from a forward model to Phase 01 stacks (design phase-03 sections 2.7 and 6; key-free, no registry entry).

Discretization: none. ``enu_field`` evaluates the model on one shared point set for all epochs and ``project_enu``
is a thin wrapper over the Phase 01 ``LosProjection`` (the only projection code path; no second formula is written).
AD modes: jvp, vjp, hvp with respect to the model parameters (those of the wrapped model). Claimed invariants:
provenance_propagation. Known limitations: points are ground pixels at height 0; the pixel coordinates must be in one
projected metric CRS (the operator checks the CRS); a stack with no valid entry is rejected by the operator, not here.

Notes
-----
Per-epoch mask handling (``spec.mask`` has shape (epoch, pixel), the model sees one shared point set):

1. ``valid_any = mask.any(axis=0)``. A pixel masked in every epoch is evaluated at a safe substitute, the coordinates
   of the first valid pixel ``pixels[argmax(valid_any)]`` (a pixel the contract treats as non-singular), so no
   singular coordinate of a fully masked pixel reaches the model.
2. A pixel valid in some epochs is evaluated at its true coordinates in all epochs; entries masked only in some epochs
   are finite as long as pixel coordinates and epochs are finite (``check_spec_finite`` checks that eagerly; under
   tracing it is a documented contract).
3. ``values = where(mask, values, 0)``, one ``where`` on finite operands: the cotangent at a masked entry is exactly
   0, so the gradient of a masked output entry with respect to ``params`` is exactly 0, never NaN.

A stack with no valid entry at all is evaluated at ``pixels[0]`` and returns zeros; finite gradients are not claimed
for it. Provenance: SYNTHETIC with ``source="forward:<model key>"``, combined (``obs.provenance.propagate``) with
``param_provenance`` when given, so a prediction from measured parameters shows as a mix and is never MEASURED.
Frame: ENU metres, no LOS, in ``enu_field``; the LOS sign of ``project_enu`` is the caller's (the operator passes
``StackSpec.los_sign``).

No error terms included: deterministic prediction.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from satobs.core.interfaces import AbstractForwardModel, AbstractGeometry, DisplacementStack, Provenance, StackSpec
from satobs.geometry.enu import LosProjection
from satobs.obs.provenance import propagate
from satobs.obs.stack import EnuStack

__all__ = ["check_spec_finite", "enu_field", "project_enu"]


def _concrete(x: Array) -> np.ndarray | None:  # pyright: ignore[reportMissingTypeArgument]
    try:
        return np.asarray(x)
    except jax.errors.TracerArrayConversionError:
        return None


def check_spec_finite(spec: StackSpec) -> None:
    """Raise ValueError if pixel coordinates or epochs are not finite (concrete arrays only; traced arrays pass).

    Per-epoch masked entries are evaluated at the true pixel coordinates, so finiteness of the coordinates is what
    keeps the masked entries finite (design 2.7 item 2).
    """
    pixels, epochs = _concrete(spec.pixels), _concrete(spec.epochs)
    if pixels is not None and not bool(np.all(np.isfinite(pixels))):
        raise ValueError("StackSpec.pixels must be finite")
    if epochs is not None and not bool(np.all(np.isfinite(epochs))):
        raise ValueError("StackSpec.epochs must be finite")


def enu_field(
    model: AbstractForwardModel,
    params: Float[Array, " param"],
    spec: StackSpec,
    *,
    param_provenance: Provenance | None = None,
) -> EnuStack:
    """Evaluate ``model`` on the pixels of ``spec`` and return the ENU stack (metres, no LOS).

    The stack carries ``spec.mask``, ``reference_pixel`` and ``reference_epoch`` unchanged; masked entries are exactly
    0 and their gradients with respect to ``params`` are exactly 0. Provenance is SYNTHETIC with source
    ``forward:<model key>``, combined with ``param_provenance`` when given.
    """
    pixels = spec.pixels
    valid_any = jnp.any(spec.mask, axis=0)
    substitute = pixels[jnp.argmax(valid_any)]
    safe = jnp.where(valid_any[:, None], pixels, substitute[None, :])
    points = jnp.concatenate([safe, jnp.zeros_like(safe[:, :1])], axis=1)
    values = model.displacement(params, points, spec.epochs)
    values = jnp.where(spec.mask[:, :, None], values, 0.0)
    own = Provenance.synthetic(f"forward:{model.metadata.key}")
    prov = own if param_provenance is None else propagate(own, param_provenance)
    return EnuStack(
        values=values,
        pixels=pixels,
        epochs=spec.epochs,
        mask=spec.mask,
        reference_pixel=spec.reference_pixel,
        reference_epoch=spec.reference_epoch,
        provenance=prov,
    )


def project_enu(field: EnuStack, geometry: AbstractGeometry, los_sign: str) -> DisplacementStack:
    """Project an ENU stack on the LOS of ``geometry`` in sign ``los_sign`` (Phase 01 ``LosProjection``, D2)."""
    return LosProjection(geometry, los_sign)(field)
