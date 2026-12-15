"""Stack data model and linear stack transforms (design phase-01 2.8, D4, D4'', section 6).

Discretization: none. Every transform is linear in ``values`` for a fixed mask and exposes a dense ``matrix(spec)``
acting on ``vec(values)`` in row-major (epoch, pixel) order, so covariance transforms as M C M^T (Lohman and Simons
2005, doi:10.1029/2004GC000841). Masks are True for valid; every operation reads ``jnp.where(mask, values, 0)``, so
masked outputs are exactly 0 and NaN under the mask reaches neither outputs nor gradients.
AD modes: jvp, vjp, hvp (linear maps); no non-smooth points. Claimed invariants: los_sign_roundtrip (ConvertSign),
provenance_propagation (all). Provenance: ConvertSign returns the input object, ConcatEpochs combines in input order
through ``obs.provenance.propagate``. Known limitations: concrete-value checks (epoch order, pixel equality,
coherence range) are skipped for traced arrays; dense matrices are limited to n <= 4096.
"""

import abc
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float

from satobs.core.interfaces import (
    LOS_SIGNS,
    DisplacementStack,
    ModelMetadata,
    Provenance,
    StackSpec,
)
from satobs.geometry import conventions
from satobs.obs.provenance import propagate

__all__ = [
    "MAX_DENSE",
    "AbstractStackTransform",
    "ConcatEpochs",
    "ConvertSign",
    "EnuStack",
    "make_stack_spec",
    "transform_covariance_dense",
    "validate_stack",
]

MAX_DENSE = 4096  # largest dense operator dimension n = epoch * pixel


def _concrete(x: Any) -> bool:
    try:
        np.asarray(x)
    except jax.errors.TracerArrayConversionError:
        return False
    return True


def _check_dense_size(n: int) -> None:
    if n > MAX_DENSE:
        raise ValueError(f"dense operator size n={n} exceeds {MAX_DENSE}")


def _vec_mask(mask: Bool[Array, "epoch pixel"], dtype: Any) -> Float[Array, " n"]:
    return jnp.reshape(mask, (-1,)).astype(dtype)


class AbstractStackTransform(eqx.Module):
    """Linear map on displacement stacks, with its dense matrix so covariances transform with the data."""

    metadata: eqx.AbstractVar[ModelMetadata]

    @abc.abstractmethod
    def __call__(self, *stacks: DisplacementStack) -> DisplacementStack:
        """Apply the transform."""

    @abc.abstractmethod
    def matrix(self, spec: StackSpec) -> Float[Array, "out in"]:
        """Dense map on ``vec(values)`` in row-major (epoch, pixel) order; ValueError if n > 4096."""


class EnuStack(eqx.Module):
    """East-north-up displacement stack (metres), components ordered (e, n, u)."""

    values: Float[Array, "epoch pixel 3"]
    pixels: Float[Array, "pixel 2"]
    epochs: Float[Array, " epoch"]
    mask: Bool[Array, "epoch pixel"]
    reference_pixel: int = eqx.field(static=True)
    reference_epoch: int = eqx.field(static=True)
    provenance: Provenance = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate shapes and reference indices (static shapes, safe under tracing)."""
        if jnp.ndim(self.pixels) != 2 or jnp.shape(self.pixels)[1] != 2:
            raise ValueError(f"EnuStack.pixels shape {jnp.shape(self.pixels)}; expected (pixel, 2)")
        if jnp.ndim(self.epochs) != 1:
            raise ValueError(f"EnuStack.epochs shape {jnp.shape(self.epochs)}; expected (epoch,)")
        n_pix, n_ep = jnp.shape(self.pixels)[0], jnp.shape(self.epochs)[0]
        if jnp.shape(self.mask) != (n_ep, n_pix):
            raise ValueError(f"EnuStack.mask shape {jnp.shape(self.mask)}; expected {(n_ep, n_pix)}")
        if jnp.shape(self.values) != (n_ep, n_pix, 3):
            raise ValueError(f"EnuStack.values shape {jnp.shape(self.values)}; expected {(n_ep, n_pix, 3)}")
        if not -1 <= self.reference_pixel < n_pix:
            raise ValueError(f"EnuStack.reference_pixel={self.reference_pixel}; expected -1 or [0, {n_pix})")
        if not -1 <= self.reference_epoch < n_ep:
            raise ValueError(f"EnuStack.reference_epoch={self.reference_epoch}; expected -1 or [0, {n_ep})")


def make_stack_spec(
    pixels: Float[Array, "pixel 2"],
    epochs: Float[Array, " epoch"],
    mask: Bool[Array, "epoch pixel"],
    *,
    los_sign: str,
    reference_pixel: int = -1,
    reference_epoch: int = -1,
) -> StackSpec:
    """Build a ``StackSpec`` after the concrete-value checks (shape and index checks live in core).

    Raises
    ------
    ValueError
        If the mask is not boolean, epochs are not finite and strictly increasing (concrete arrays), or core
        validation fails (``los_sign``, shapes, reference indices).
    """
    if jnp.asarray(mask).dtype != jnp.bool_:
        raise ValueError(f"mask dtype {jnp.asarray(mask).dtype}; expected bool")
    if _concrete(epochs):
        e = np.asarray(epochs)
        if not np.all(np.isfinite(e)):
            raise ValueError("epochs must be finite")
        if e.ndim == 1 and np.any(np.diff(e) <= 0):
            raise ValueError("epochs must be strictly increasing")
    return StackSpec(
        pixels=pixels,
        epochs=epochs,
        mask=mask,
        los_sign=los_sign,
        reference_pixel=reference_pixel,
        reference_epoch=reference_epoch,
    )


def validate_stack(stack: DisplacementStack) -> DisplacementStack:
    """Return ``stack`` after checking shapes against the spec and, for concrete arrays, coherence in [0, 1].

    Raises
    ------
    ValueError
        On a shape mismatch of values or coherence, or coherence outside [0, 1] or NaN.
    """
    want = jnp.shape(stack.spec.mask)
    if jnp.shape(stack.values) != want:
        raise ValueError(f"values shape {jnp.shape(stack.values)}; expected {want}")
    if stack.coherence is not None:
        if jnp.shape(stack.coherence) != want:
            raise ValueError(f"coherence shape {jnp.shape(stack.coherence)}; expected {want}")
        if _concrete(stack.coherence):
            c = np.asarray(stack.coherence)
            if not np.all((c >= 0.0) & (c <= 1.0)):
                raise ValueError("coherence must lie in [0, 1]")
    return stack


def transform_covariance_dense(
    transform: AbstractStackTransform, spec: StackSpec, cov: Float[Array, "n n"]
) -> Float[Array, "m m"]:
    """Return ``M C M^T`` with ``M = transform.matrix(spec)``.

    Raises
    ------
    ValueError
        If n > 4096 or ``cov`` is not (n, n) for the operator's input size.
    """
    m = transform.matrix(spec)
    if jnp.shape(cov) != (m.shape[1], m.shape[1]):
        raise ValueError(f"cov shape {jnp.shape(cov)}; expected {(m.shape[1], m.shape[1])}")
    return m @ cov @ m.T


_CONVENTIONS = conventions.standard_conventions()
_REFS = ("doi:10.1029/2004GC000841",)
_AD = ("jvp", "vjp", "hvp")

_CONVERT_SIGN_METADATA = ModelMetadata(
    key="obs.convert_sign",
    name="Line-of-sight sign conversion of a stack (D4)",
    references=_REFS,
    ad_modes=_AD,
    non_smooth=(),
    invariants=("los_sign_roundtrip", "provenance_propagation"),
    validity={},
    conventions=_CONVENTIONS,
)
_CONCAT_METADATA = ModelMetadata(
    key="obs.concat_epochs",
    name="Concatenation of stacks along the epoch axis",
    references=_REFS,
    ad_modes=_AD,
    non_smooth=(),
    invariants=("provenance_propagation",),
    validity={},
    conventions=_CONVENTIONS,
)


class ConvertSign(AbstractStackTransform):
    """Convert a stack between ``los_sign`` conventions: y = sigma_a sigma_b x (D4); exact negation."""

    to_sign: str = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the target sign."""
        if self.to_sign not in LOS_SIGNS:
            raise ValueError(f"ConvertSign.to_sign={self.to_sign!r}; expected one of {LOS_SIGNS}")

    metadata: ClassVar[ModelMetadata] = _CONVERT_SIGN_METADATA  # pyright: ignore[reportIncompatibleVariableOverride]  # CP2 fallback

    def __call__(self, stack: DisplacementStack) -> DisplacementStack:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Return the stack in ``to_sign``; masked entries are exactly 0; provenance is the input object."""
        spec = stack.spec
        v = jnp.where(spec.mask, stack.values, 0.0)
        new_spec = StackSpec(
            pixels=spec.pixels,
            epochs=spec.epochs,
            mask=spec.mask,
            los_sign=self.to_sign,
            reference_pixel=spec.reference_pixel,
            reference_epoch=spec.reference_epoch,
        )
        return DisplacementStack(
            values=conventions.convert_los_sign(v, spec.los_sign, self.to_sign),
            spec=new_spec,
            provenance=propagate(stack.provenance),
            coherence=stack.coherence,
        )

    def matrix(self, spec: StackSpec) -> Float[Array, "n n"]:
        """Return ``sigma_a sigma_b diag(vec(mask))``."""
        n = int(jnp.shape(spec.mask)[0] * jnp.shape(spec.mask)[1])
        _check_dense_size(n)
        factor = conventions.los_sign_factor(spec.los_sign) * conventions.los_sign_factor(self.to_sign)
        return factor * jnp.diag(_vec_mask(spec.mask, jnp.result_type(spec.pixels)))


class ConcatEpochs(AbstractStackTransform):
    """Concatenate stacks on the same pixels along the epoch axis; provenance combined in input order."""

    metadata: ClassVar[ModelMetadata] = _CONCAT_METADATA  # pyright: ignore[reportIncompatibleVariableOverride]  # CP2 fallback

    def __call__(self, *stacks: DisplacementStack) -> DisplacementStack:
        """Concatenate epochs; masked values become exactly 0; coherence kept only if every stack has it.

        Raises
        ------
        ValueError
            On no input, different pixel counts or (concrete) pixel values, different ``los_sign`` or
            ``reference_pixel``, a non-first stack with ``reference_epoch`` set, or (concrete) epochs that are not
            strictly increasing across the concatenation.
        """
        if not stacks:
            raise ValueError("ConcatEpochs needs at least one stack")
        first = stacks[0].spec
        for s in stacks[1:]:
            sp = s.spec
            if jnp.shape(sp.pixels) != jnp.shape(first.pixels):
                raise ValueError(f"pixel count mismatch: {jnp.shape(sp.pixels)} vs {jnp.shape(first.pixels)}")
            if _concrete(sp.pixels) and _concrete(first.pixels) and not np.array_equal(sp.pixels, first.pixels):
                raise ValueError("pixels differ between stacks")
            if sp.los_sign != first.los_sign:
                raise ValueError(f"los_sign mismatch: {sp.los_sign!r} vs {first.los_sign!r}")
            if sp.reference_pixel != first.reference_pixel:
                raise ValueError(f"reference_pixel mismatch: {sp.reference_pixel} vs {first.reference_pixel}")
            if sp.reference_epoch != -1:
                raise ValueError("only the first stack may define reference_epoch")
        epochs = jnp.concatenate([s.spec.epochs for s in stacks])
        if _concrete(epochs) and np.any(np.diff(np.asarray(epochs)) <= 0):
            raise ValueError("concatenated epochs must be strictly increasing")
        mask = jnp.concatenate([s.spec.mask for s in stacks], axis=0)
        values = jnp.concatenate([jnp.where(s.spec.mask, s.values, 0.0) for s in stacks], axis=0)
        coherence = None
        if all(s.coherence is not None for s in stacks):
            coherence = jnp.concatenate([s.coherence for s in stacks if s.coherence is not None], axis=0)
        spec = StackSpec(
            pixels=first.pixels,
            epochs=epochs,
            mask=mask,
            los_sign=first.los_sign,
            reference_pixel=first.reference_pixel,
            reference_epoch=first.reference_epoch,
        )
        return DisplacementStack(
            values=values,
            spec=spec,
            provenance=propagate(*(s.provenance for s in stacks)),
            coherence=coherence,
        )

    def matrix(self, spec: StackSpec) -> Float[Array, "n n"]:
        """Return ``diag(vec(mask))`` for the concatenated spec (inputs enter masked)."""
        n = int(jnp.shape(spec.mask)[0] * jnp.shape(spec.mask)[1])
        _check_dense_size(n)
        return jnp.diag(_vec_mask(spec.mask, jnp.result_type(spec.pixels)))
