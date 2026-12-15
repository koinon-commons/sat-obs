"""Generic group-mean downsampling of a stack (design phase-04 sections 2 and 7, criterion P04-C05).

Discretization: none. ``GroupMean`` is a final ``AbstractStackTransform`` for ANY partition of the pixels: group ``q``
averages its valid members, ``y_eq = sum_{p in G_q} w_eqp x_ep`` with ``w_eqp = m_ep / sum_{p' in G_q} m_ep'``, the
masked block mean of Phase 01 (D6) with the block replaced by a group. A fully masked group is masked with value exactly
0 and the denominator is guarded with ``jnp.where``, so values and gradients stay finite and NaN under the mask reaches
neither. The dense map ``matrix(spec)`` acts on ``vec(values)`` in row-major (epoch, pixel) order, so a covariance
transforms as M C M^T (Lohman and Simons 2005, doi:10.1029/2004GC000841; the formula is DERIVED, the registry status of
that key covers only ``C_n = sigma^2 - S/2``).

Notes
-----
Precondition (statement). The partition ``groups`` is static integer data fixed before, and independent of, the noise
realization. If the groups were built from the noisy data, M would be random and correlated with the noise and
``M C M^T`` would not be the covariance of the group means. ``GroupMean`` therefore has no stack-typed field, and the
tests include a control that rank-based groups of a noisy draw break the formula. ``quadtree_groups`` (the split rule of
Lohman and Simons 2005, Section 3) is NOT implemented: it waits for the provenance auditor's written confirmation of the
rule (design section 7, C05).

Output geometry: group ``q`` is placed at the unweighted mean of its members' coordinates (static geometry, not
dependent on the mask). For regular blocks the values, mask, reference pixel and dense matrix equal those of
``BlockMean``; the coordinates differ because ``BlockMean`` keeps the grid corner as its origin.

AD modes: jvp, vjp, hvp (linear in values for a fixed mask); no non-smooth points. Claimed invariant:
provenance_propagation. Known limitations: dense matrices are limited to n <= 4096 (``MAX_DENSE``); the partition must
cover every pixel and use the labels 0..m-1 each at least once; coherence is set to None.
"""

# pyright: reportUnknownMemberType=false
# why: partially Unknown jax.numpy and equinox signatures (docs/decisions/tooling.md)
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from satobs.core.interfaces import DisplacementStack, ModelMetadata, StackSpec
from satobs.geometry import conventions
from satobs.obs.provenance import propagate
from satobs.obs.stack import MAX_DENSE, AbstractStackTransform

__all__ = ["GroupMean"]

_METADATA = ModelMetadata(
    key="obs.group_mean",
    name="Masked group mean of a stack over a noise-independent partition of the pixels",
    references=("doi:10.1029/2004GC000841",),
    ad_modes=("jvp", "vjp", "hvp"),
    non_smooth=(),
    invariants=("provenance_propagation",),
    validity={},
    conventions=conventions.standard_conventions(),
)


def _check_pixels(spec: StackSpec, n: int) -> None:
    if jnp.shape(spec.pixels)[0] != n:
        raise ValueError(f"GroupMean: stack has {jnp.shape(spec.pixels)[0]} pixels; expected {n} (len(groups))")


def _blockdiag(w: Float[Array, "epoch m n"]) -> Float[Array, "out in"]:
    e, m, n = jnp.shape(w)
    eye = jnp.eye(e, dtype=w.dtype)
    return jnp.reshape(jnp.einsum("eqp,ef->eqfp", w, eye), (e * m, e * n))


class GroupMean(AbstractStackTransform):
    """Masked mean over the groups of a static partition of the pixels.

    ``groups[p]`` is the group of pixel ``p`` (row-major pixel order of the stack); the labels are the integers
    ``0 .. m - 1``, each used at least once, and output pixel ``q`` is group ``q``. The partition must be independent of
    the noise (module Notes).

    Raises
    ------
    ValueError
        At construction for an empty partition, a negative label, or a label set that is not ``0 .. m - 1``; at use if
        the stack's pixel count differs from ``len(groups)``; in ``matrix`` if n > 4096.
    """

    groups: tuple[int, ...] = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static partition."""
        if len(self.groups) == 0:
            raise ValueError("GroupMean.groups must not be empty")
        if min(self.groups) < 0:
            raise ValueError(f"GroupMean.groups contain negative labels (min {min(self.groups)})")
        used = set(self.groups)
        if used != set(range(max(self.groups) + 1)):
            missing = sorted(set(range(max(self.groups) + 1)) - used)
            raise ValueError(f"GroupMean.groups labels must be contiguous 0..m-1; unused labels {missing}")

    metadata: ClassVar[ModelMetadata] = _METADATA  # pyright: ignore[reportIncompatibleVariableOverride]  # CP2 fallback

    @classmethod
    def from_labels(cls, labels: Any) -> "GroupMean":
        """Build from a one-dimensional integer array of labels (concrete values; never from traced data).

        Raises
        ------
        ValueError
            If ``labels`` is not one-dimensional integer, or fails the construction checks.
        """
        a = np.asarray(labels)
        if a.ndim != 1:
            raise ValueError(f"labels must be one-dimensional, got shape {a.shape}")
        if not np.issubdtype(a.dtype, np.integer):
            raise ValueError(f"labels must be integer, got dtype {a.dtype}")
        return cls(groups=tuple(int(v) for v in a))

    @property
    def n_groups(self) -> int:
        """Number of groups m (output pixels)."""
        return max(self.groups) + 1

    def _labels(self) -> Array:
        return jnp.asarray(self.groups, dtype=jnp.int32)

    def _sum(self, v: Float[Array, "*b pixel"]) -> Float[Array, "*b group"]:
        moved = jnp.moveaxis(v, -1, 0)
        total = jax.ops.segment_sum(moved, self._labels(), num_segments=self.n_groups, indices_are_sorted=False)
        return jnp.moveaxis(total, 0, -1)

    def __call__(self, stack: DisplacementStack) -> DisplacementStack:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Return the group-mean stack; fully masked groups are masked with value exactly 0.

        The output ``reference_pixel`` is the group containing the old one (-1 if unset); coherence is None; pixels are
        the member centroids.
        """
        spec = stack.spec
        _check_pixels(spec, len(self.groups))
        v = jnp.where(spec.mask, stack.values, 0.0)
        total = self._sum(v)
        count = self._sum(spec.mask.astype(stack.values.dtype))
        out_mask = count > 0
        y = jnp.where(out_mask, total / jnp.where(out_mask, count, 1.0), 0.0)
        size = np.bincount(np.asarray(self.groups), minlength=self.n_groups).astype(np.float64)
        px = jnp.moveaxis(self._sum(jnp.moveaxis(spec.pixels, -1, 0)), 0, -1) / jnp.asarray(size)[:, None]
        ref = self.groups[spec.reference_pixel] if spec.reference_pixel >= 0 else -1
        new_spec = StackSpec(
            pixels=px.astype(spec.pixels.dtype),
            epochs=spec.epochs,
            mask=out_mask,
            los_sign=spec.los_sign,
            reference_pixel=ref,
            reference_epoch=spec.reference_epoch,
        )
        return DisplacementStack(values=y, spec=new_spec, provenance=propagate(stack.provenance), coherence=None)

    def matrix(self, spec: StackSpec) -> Float[Array, "m n"]:
        """Dense ``blockdiag_e(W_e)`` with ``W_e[q, p] = m_ep / sum_{p' in G_q} m_ep'`` (0 for a masked group)."""
        n_pix = len(self.groups)
        _check_pixels(spec, n_pix)
        n = int(jnp.shape(spec.mask)[0]) * n_pix
        if n > MAX_DENSE:
            raise ValueError(f"dense operator size n={n} exceeds {MAX_DENSE}")
        dtype = jnp.result_type(spec.pixels)
        onehot = jnp.asarray(np.arange(self.n_groups)[:, None] == np.asarray(self.groups)[None, :], dtype=dtype)
        m = spec.mask.astype(dtype)
        count = m @ onehot.T
        denom = jnp.where(count > 0, count, 1.0)
        w = onehot[None, :, :] * m[:, None, :] / denom[:, :, None]
        return _blockdiag(w)
