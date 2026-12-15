"""Array-level actions of the stack transforms as matrix-free linear maps (design phase-04 section 3.1, option (b)).

Discretization: none. Phase 01 transforms act on a ``DisplacementStack`` or build a dense matrix limited to
n <= ``DENSE_LIMIT`` (4096); neither serves a matrix-free pushforward at n = 10^4. This module is Phase 04's own
duplicate of the array-level action: for a fixed ``StackSpec`` every transform is linear in ``vec(values)`` (row-major
(epoch, pixel); the line-of-sight projection acts on (epoch, pixel, component)), so ``array_action`` returns
``x -> M x`` without ever forming M and ``map_from_transform`` wraps it as a ``LinearMap`` whose adjoint ``M^T`` comes
from ``jax.linear_transpose``. A covariance transforms as ``M C M^T`` (Lohman and Simons 2005,
doi:10.1029/2004GC000841; the formula is DERIVED).

Notes
-----
The maps equal the Phase 01 dense matrices (``diag(vec(out_mask))`` times the unmasked operator, D4' and D4''):
``ReferencePoint`` and ``ReferenceEpoch`` have exactly zero reference rows, ``ApplyMask`` and fully masked blocks or
groups have zero rows. ``output_support`` returns ``any(M != 0, axis=1)`` (the support of design 3.3) from the spec
alone, in O(n). Dispatch is ``functools.singledispatch`` on the concrete class; an unregistered class raises
``TypeError`` naming it (no dense fallback). Nothing here calls ``transform.matrix`` or ``transform(stack)`` and no
``Provenance`` is built. ``restrict_rows`` gives the row subset of a map used to examine a square n by n map above
``DENSE_LIMIT`` through an m by m output.

AD modes: none declared (the maps are data and registry-free; every function is linear in x for a fixed spec, so jvp,
vjp and hvp of x -> M x hold trivially and are covered by the transform entries of Phase 01 and ``GroupMean``).
Known limitations: spec shapes and the static transform fields must be concrete; ``ConcatEpochs`` is the diagonal mask
map on the concatenated spec (inputs enter masked); the dense size limit applies only to ``to_dense``.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# why: partially Unknown jax.numpy and equinox signatures (docs/decisions/tooling.md)
from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float

from satobs.core.interfaces import StackSpec
from satobs.geometry import conventions
from satobs.geometry.enu import LosProjection
from satobs.noise.grouping import GroupMean
from satobs.noise.linear_map import LinearMap
from satobs.obs.downsample import BlockMean, Subsample
from satobs.obs.mask import ApplyMask
from satobs.obs.reference import ReferenceEpoch, ReferencePoint
from satobs.obs.stack import AbstractStackTransform, ConcatEpochs, ConvertSign

__all__ = ["array_action", "map_from_transform", "output_support", "registered_transforms", "restrict_rows"]


class _Built(NamedTuple):
    """Action ``x -> M x``, input length, output length and the support ``any(M != 0, axis=1)``."""

    action: Callable[[Array], Array]
    n_in: int
    n_out: int
    support: Bool[Array, " m"]


def _dims(spec: StackSpec) -> tuple[int, int]:
    ne, npx = jnp.shape(spec.mask)
    return int(ne), int(npx)


def _index(name: str, idx: int, bound: int) -> None:
    if not 0 <= idx < bound:
        raise ValueError(f"{name}={idx} outside [0, {bound})")


def _pixels(name: str, spec: StackSpec, n: int) -> None:
    if int(jnp.shape(spec.pixels)[0]) != n:
        raise ValueError(f"{name}: stack has {jnp.shape(spec.pixels)[0]} pixels; expected {n}")


def _dtype(spec: StackSpec) -> Any:
    return jnp.result_type(spec.pixels)


def _diagonal(spec: StackSpec, keep: Bool[Array, "epoch pixel"], factor: float = 1.0) -> _Built:
    """Build the map ``x -> factor * where(keep, x, 0)`` (ConvertSign, ConcatEpochs, ApplyMask)."""
    ne, npx = _dims(spec)

    def action(x: Array) -> Array:
        return factor * jnp.where(jnp.reshape(keep, (-1,)), x, 0.0)

    return _Built(action, ne * npx, ne * npx, jnp.reshape(keep, (-1,)))


@functools.singledispatch
def _build(transform: AbstractStackTransform, spec: StackSpec) -> _Built:
    """Build the action of ``transform`` for ``spec``; the base case is the explicit failure (no dense fallback)."""
    raise TypeError(
        f"no array action registered for {type(transform).__name__}; "
        f"registered: {sorted(c.__name__ for c in registered_transforms())}"
    )


@_build.register
def _(transform: ReferencePoint, spec: StackSpec) -> _Built:
    ne, npx = _dims(spec)
    r = transform.pixel
    _index("ReferencePoint.pixel (pixel index)", r, npx)
    mask = spec.mask
    out = (mask & mask[:, r : r + 1]).at[:, r].set(False)  # the reference row is exactly zero (D4')

    def action(x: Array) -> Array:
        v = jnp.reshape(x, (ne, npx))
        return jnp.reshape(jnp.where(out, v - v[:, r : r + 1], 0.0), (-1,))

    return _Built(action, ne * npx, ne * npx, jnp.reshape(out, (-1,)))


@_build.register
def _(transform: ReferenceEpoch, spec: StackSpec) -> _Built:
    ne, npx = _dims(spec)
    k = transform.epoch
    _index("ReferenceEpoch.epoch (epoch index)", k, ne)
    mask = spec.mask
    out = (mask & mask[k : k + 1, :]).at[k, :].set(False)

    def action(x: Array) -> Array:
        v = jnp.reshape(x, (ne, npx))
        return jnp.reshape(jnp.where(out, v - v[k : k + 1, :], 0.0), (-1,))

    return _Built(action, ne * npx, ne * npx, jnp.reshape(out, (-1,)))


@_build.register
def _(transform: ApplyMask, spec: StackSpec) -> _Built:
    if jnp.shape(transform.mask) != jnp.shape(spec.mask):
        raise ValueError(f"ApplyMask.mask shape {jnp.shape(transform.mask)}; expected {jnp.shape(spec.mask)}")
    return _diagonal(spec, spec.mask & transform.mask)


@_build.register
def _(transform: ConvertSign, spec: StackSpec) -> _Built:
    factor = float(conventions.los_sign_factor(spec.los_sign) * conventions.los_sign_factor(transform.to_sign))
    return _diagonal(spec, spec.mask, factor)


@_build.register
def _(transform: ConcatEpochs, spec: StackSpec) -> _Built:
    return _diagonal(spec, spec.mask)


@_build.register
def _(transform: BlockMean, spec: StackSpec) -> _Built:
    ne, _ = _dims(spec)
    ny, nx = transform.grid.ny, transform.grid.nx
    ly, lx = transform.factor
    _pixels("BlockMean", spec, nx * ny)
    shape = (ne, ny // ly, ly, nx // lx, lx)
    m5 = jnp.reshape(spec.mask, shape)
    count = jnp.sum(m5.astype(_dtype(spec)), axis=(2, 4))
    valid = count > 0
    w = m5.astype(_dtype(spec)) / jnp.where(valid, count, 1.0)[:, :, None, :, None]

    def action(x: Array) -> Array:
        v = jnp.where(m5, jnp.reshape(x, shape), 0.0)
        return jnp.reshape(jnp.sum(w * v, axis=(2, 4)), (-1,))

    return _Built(action, ne * ny * nx, ne * (ny // ly) * (nx // lx), jnp.reshape(valid, (-1,)))


@_build.register
def _(transform: Subsample, spec: StackSpec) -> _Built:
    ne, npx = _dims(spec)
    if max(transform.indices) >= npx:
        raise ValueError(f"Subsample.indices max {max(transform.indices)} out of range for {npx} pixels")
    idx = jnp.asarray(transform.indices)
    keep = spec.mask[:, idx]

    def action(x: Array) -> Array:
        return jnp.reshape(jnp.where(keep, jnp.reshape(x, (ne, npx))[:, idx], 0.0), (-1,))

    return _Built(action, ne * npx, ne * len(transform.indices), jnp.reshape(keep, (-1,)))


@_build.register
def _(transform: GroupMean, spec: StackSpec) -> _Built:
    ne, npx = _dims(spec)
    _pixels("GroupMean", spec, len(transform.groups))
    m = transform.n_groups
    labels = jnp.asarray(transform.groups, dtype=jnp.int32)
    mf = spec.mask.astype(_dtype(spec))
    count = jnp.moveaxis(jax.ops.segment_sum(jnp.moveaxis(mf, -1, 0), labels, num_segments=m), 0, -1)
    valid = count > 0
    w = mf / jnp.where(valid, count, 1.0)[:, labels]

    def action(x: Array) -> Array:
        v = jnp.where(spec.mask, jnp.reshape(x, (ne, npx)), 0.0) * w
        return jnp.reshape(
            jnp.moveaxis(jax.ops.segment_sum(jnp.moveaxis(v, -1, 0), labels, num_segments=m), 0, -1), (-1,)
        )

    return _Built(action, ne * npx, ne * m, jnp.reshape(valid, (-1,)))


@_build.register
def _(transform: LosProjection, spec: StackSpec) -> _Built:
    ne, npx = _dims(spec)
    g = conventions.los_sign_factor(transform.los_sign) * transform.geometry.los(spec.pixels)
    mask = spec.mask

    def action(x: Array) -> Array:
        v = jnp.reshape(x, (ne, npx, 3))
        return jnp.reshape(jnp.where(mask, jnp.einsum("pc,epc->ep", g, v), 0.0), (-1,))

    support = mask & jnp.any(g != 0.0, axis=1)[None, :]
    return _Built(action, 3 * ne * npx, ne * npx, jnp.reshape(support, (-1,)))


def registered_transforms() -> tuple[type, ...]:
    """Return the transform classes that have an array action (the coverage guard of design 3.1 reads this)."""
    return tuple(c for c in _build.registry if c is not object)


def array_action(
    transform: AbstractStackTransform, spec: StackSpec
) -> Callable[[Float[Array, " n"]], Float[Array, " m"]]:
    """Return ``x -> M x``, the action of ``transform.matrix(spec)`` on ``vec(values)`` without forming ``M``.

    Raises
    ------
    TypeError
        If the class of ``transform`` has no registered action (the message names it).
    ValueError
        If the transform is inconsistent with ``spec`` (index range, pixel count, mask shape), or when the returned
        function gets a vector of the wrong length.
    """
    built = _build(transform, spec)

    def action(x: Float[Array, " n"]) -> Float[Array, " m"]:
        if jnp.shape(x) != (built.n_in,):
            raise ValueError(f"array_action: x shape {jnp.shape(x)}; expected ({built.n_in},)")
        return built.action(x)

    return action


def map_from_transform(transform: AbstractStackTransform, spec: StackSpec) -> LinearMap:
    """Return the matrix-free ``LinearMap`` of ``transform`` for ``spec`` (shape (m, n), adjoint by linear transpose).

    Raises
    ------
    TypeError
        If the class of ``transform`` has no registered action.
    ValueError
        If the transform is inconsistent with ``spec``.
    """
    built = _build(transform, spec)
    return LinearMap.from_action(built.action, shape=(built.n_out, built.n_in), dtype=_dtype(spec))


def output_support(transform: AbstractStackTransform, spec: StackSpec) -> Bool[Array, " m"]:
    """Return ``any(M != 0, axis=1)`` for the map of ``transform`` and ``spec`` (design 3.3), computed from the spec.

    Raises
    ------
    TypeError
        If the class of ``transform`` has no registered action.
    ValueError
        If the transform is inconsistent with ``spec``.
    """
    return _build(transform, spec).support


def restrict_rows(linear_map: LinearMap, rows: Any) -> LinearMap:
    """Return the map ``x -> (A x)[rows]`` with adjoint ``y -> A^T scatter(y)`` (the ``output_rows`` of design 3.1).

    ``rows`` is concrete (static) one-dimensional integer data within ``[0, m)``.

    Raises
    ------
    ValueError
        If ``rows`` is not a one-dimensional integer array with entries in ``[0, A.shape[0])``.
    """
    r = np.asarray(rows)
    m_full, n = linear_map.shape
    if r.ndim != 1 or r.size == 0 or not np.issubdtype(r.dtype, np.integer):
        raise ValueError(
            f"restrict_rows: rows must be a non-empty one-dimensional integer array; got {r.dtype} {r.shape}"
        )
    if r.min() < 0 or r.max() >= m_full:
        raise ValueError(f"restrict_rows: rows within [0, {m_full}) required; got range [{r.min()}, {r.max()}]")
    idx = jnp.asarray(r)

    def forward(x: Array) -> Array:
        return linear_map.matvec(x)[idx]

    def adjoint(y: Array) -> Array:
        return linear_map.rmatvec(jnp.zeros((m_full,), dtype=y.dtype).at[idx].add(y))

    return LinearMap(shape=(int(r.size), n), dtype=linear_map.dtype, forward=forward, adjoint=adjoint, dense=None)
