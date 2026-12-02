"""Block-mean, subsampling and multilook of stacks (design phase-01 2.11, D6).

Discretization: none; every operation is linear in ``values`` for a fixed mask. Each transform exposes a dense
``matrix(spec)`` acting on ``vec(values)`` in row-major (epoch, pixel) order, so covariances transform as M C M^T
(Lohman and Simons 2005, doi:10.1029/2004GC000841). Pixels are row-major over the grid, ``p = row nx + col`` (D10).

Notes
-----
(D6) ``y_q = sum_{p in B_q} w_qp x_p`` with ``w_qp = m_p / sum_{p' in B_q} m_p'``. A fully masked block is masked
with value exactly 0, and the denominator is guarded with ``jnp.where`` so values and gradients stay finite. NaN
under the mask reaches neither outputs nor gradients. Multilooking itself follows Bamler and Hartl 1998
(doi:10.1088/0266-5611/14/4/001).

AD modes: jvp, vjp, hvp (linear maps); no non-smooth points. Claimed invariant: provenance_propagation (output
provenance is the input object). Known limitations: the output ``reference_pixel`` of ``BlockMean`` is the block
containing the old reference pixel and its value is not zero in general (callers re-apply ``ReferencePoint``);
``Subsample`` maps the reference pixel to its position in ``indices`` or -1 if dropped; coherence is set to None;
dense matrices are limited to n <= 4096; quadtree downsampling is deferred to Phase 04.
"""

from typing import Any, ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Shaped

from satobs.core.interfaces import DisplacementStack, ModelMetadata, StackSpec
from satobs.geometry import conventions
from satobs.geometry.grid import RegularGrid
from satobs.obs.provenance import propagate
from satobs.obs.stack import MAX_DENSE, AbstractStackTransform

__all__ = ["BlockMean", "Subsample", "multilook", "multilook_matrix"]

_REFS = ("doi:10.1029/2004GC000841", "doi:10.1088/0266-5611/14/4/001")
_AD = ("jvp", "vjp", "hvp")
_CONVENTIONS = conventions.standard_conventions()

_BLOCK_MEAN_METADATA = ModelMetadata(
    key="obs.block_mean",
    name="Masked block mean of a stack on a regular grid (D6)",
    references=_REFS,
    ad_modes=_AD,
    non_smooth=(),
    invariants=("provenance_propagation",),
    validity={},
    conventions=_CONVENTIONS,
)
_SUBSAMPLE_METADATA = ModelMetadata(
    key="obs.subsample",
    name="Pixel subsampling of a stack",
    references=_REFS,
    ad_modes=_AD,
    non_smooth=(),
    invariants=("provenance_propagation",),
    validity={},
    conventions=_CONVENTIONS,
)


def _check_looks(looks: tuple[int, int], ny: int, nx: int, name: str) -> None:
    ly, lx = looks
    if ly < 1 or lx < 1:
        raise ValueError(f"{name}={looks}; looks must be positive")
    if ny % ly != 0 or nx % lx != 0:
        raise ValueError(f"{name}={looks} does not divide the (row, col) shape {(ny, nx)}")


def _block_onehot(ny: int, nx: int, looks: tuple[int, int]) -> np.ndarray:
    """Return the static 0/1 membership matrix (m, n) of blocks over row-major pixels, q = qi nx2 + qj."""
    ly, lx = looks
    nx2 = nx // lx
    rows = np.repeat(np.arange(ny), nx)
    cols = np.tile(np.arange(nx), ny)
    q = (rows // ly) * nx2 + cols // lx
    b = np.zeros(((ny // ly) * nx2, ny * nx))
    b[q, np.arange(ny * nx)] = 1.0
    return b


def _check_dense(n: int) -> None:
    if n > MAX_DENSE:
        raise ValueError(f"dense operator size n={n} exceeds {MAX_DENSE}")


def multilook(z: Shaped[Array, "*b row col"], looks: tuple[int, int]) -> Shaped[Array, "*b row2 col2"]:
    """Mean over non-overlapping ``looks = (row looks, col looks)`` blocks of the trailing two axes (real or complex).

    Raises
    ------
    ValueError
        If ``looks`` is not positive or does not divide the trailing shape.
    """
    if jnp.ndim(z) < 2:
        raise ValueError(f"multilook needs trailing (row, col) axes, got shape {jnp.shape(z)}")
    ny, nx = jnp.shape(z)[-2:]
    _check_looks(looks, ny, nx, "looks")
    ly, lx = looks
    zb = jnp.reshape(z, (*jnp.shape(z)[:-2], ny // ly, ly, nx // lx, lx))
    return jnp.mean(zb, axis=(-3, -1))


def multilook_matrix(grid: RegularGrid, looks: tuple[int, int]) -> Float[Array, "m n"]:
    """Dense unmasked multilook operator (D6 with all pixels valid) on the row-major pixel vector of ``grid``.

    Raises
    ------
    ValueError
        If ``looks`` is not positive or does not divide the grid, or n > 4096.
    """
    _check_looks(looks, grid.ny, grid.nx, "looks")
    _check_dense(grid.ny * grid.nx)
    b = jnp.asarray(_block_onehot(grid.ny, grid.nx, looks))
    return b / (looks[0] * looks[1])


def _check_pixels(spec: StackSpec, n: int, name: str) -> None:
    if jnp.shape(spec.pixels)[0] != n:
        raise ValueError(f"{name}: stack has {jnp.shape(spec.pixels)[0]} pixels; expected {n}")


def _blockdiag(w: Float[Array, "epoch m n"]) -> Float[Array, "out in"]:
    e, m, n = jnp.shape(w)
    eye = jnp.eye(e, dtype=w.dtype)
    return jnp.reshape(jnp.einsum("eqp,ef->eqfp", w, eye), (e * m, e * n))


class BlockMean(AbstractStackTransform):
    """Masked block mean (D6) over ``factor = (row looks, col looks)`` blocks of ``grid``.

    Raises
    ------
    ValueError
        At construction if ``factor`` is not positive or does not divide ``(grid.ny, grid.nx)``.
    """

    grid: RegularGrid = eqx.field(static=True)
    factor: tuple[int, int] = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the factor against the grid."""
        _check_looks(self.factor, self.grid.ny, self.grid.nx, "factor")

    metadata: ClassVar[ModelMetadata] = _BLOCK_MEAN_METADATA  # pyright: ignore[reportIncompatibleVariableOverride]  # CP2 fallback

    def output_grid(self) -> RegularGrid:
        """Grid of the block centres: same corner and crs, spacings multiplied by the factor."""
        g, (ly, lx) = self.grid, self.factor
        return RegularGrid(x0=g.x0, y0=g.y0, dx=g.dx * lx, dy=g.dy * ly, nx=g.nx // lx, ny=g.ny // ly, crs=g.crs)

    def _onehot(self, dtype: Any) -> Float[Array, "m n"]:
        return jnp.asarray(_block_onehot(self.grid.ny, self.grid.nx, self.factor), dtype=dtype)

    def __call__(self, stack: DisplacementStack) -> DisplacementStack:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Return the block-mean stack on ``output_grid()``; fully masked blocks are masked with value 0.

        The output ``reference_pixel`` is the block containing the old one (-1 if unset); coherence is None.
        """
        spec = stack.spec
        _check_pixels(spec, self.grid.nx * self.grid.ny, "BlockMean")
        b = self._onehot(stack.values.dtype)
        v = jnp.where(spec.mask, stack.values, 0.0)
        total = v @ b.T
        count = spec.mask.astype(stack.values.dtype) @ b.T
        out_mask = count > 0
        y = jnp.where(out_mask, total / jnp.where(out_mask, count, 1.0), 0.0)
        ref = spec.reference_pixel
        if ref >= 0:
            ly, lx = self.factor
            ref = (ref // self.grid.nx // ly) * (self.grid.nx // lx) + (ref % self.grid.nx) // lx
        new_spec = StackSpec(
            pixels=self.output_grid().centres().astype(spec.pixels.dtype),
            epochs=spec.epochs,
            mask=out_mask,
            los_sign=spec.los_sign,
            reference_pixel=ref,
            reference_epoch=spec.reference_epoch,
        )
        return DisplacementStack(values=y, spec=new_spec, provenance=propagate(stack.provenance), coherence=None)

    def matrix(self, spec: StackSpec) -> Float[Array, "m n"]:
        """Dense ``blockdiag_e(W_e)`` with ``W_e[q, p] = m_ep / sum_{p' in B_q} m_ep'`` (0 for a masked block)."""
        n_pix = self.grid.nx * self.grid.ny
        _check_pixels(spec, n_pix, "BlockMean")
        _check_dense(int(jnp.shape(spec.mask)[0]) * n_pix)
        dtype = jnp.result_type(spec.pixels)
        b = self._onehot(dtype)
        m = spec.mask.astype(dtype)
        count = m @ b.T
        denom = jnp.where(count > 0, count, 1.0)
        w = b[None, :, :] * m[:, None, :] / denom[:, :, None]
        return _blockdiag(w)


class Subsample(AbstractStackTransform):
    """Select the pixels ``indices`` (static, strictly valid and distinct) in the given order.

    Raises
    ------
    ValueError
        At construction for empty, negative or duplicate indices; at use for indices >= the pixel count.
    """

    indices: tuple[int, ...] = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static index tuple."""
        if len(self.indices) == 0:
            raise ValueError("Subsample.indices must not be empty")
        if min(self.indices) < 0:
            raise ValueError(f"Subsample.indices={self.indices} contain negative values")
        if len(set(self.indices)) != len(self.indices):
            raise ValueError(f"Subsample.indices={self.indices} contain duplicates")

    metadata: ClassVar[ModelMetadata] = _SUBSAMPLE_METADATA  # pyright: ignore[reportIncompatibleVariableOverride]  # CP2 fallback

    def _check(self, n_pix: int) -> None:
        if max(self.indices) >= n_pix:
            raise ValueError(f"Subsample.indices max {max(self.indices)} out of range for {n_pix} pixels")

    def __call__(self, stack: DisplacementStack) -> DisplacementStack:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Return the selected pixels; masked outputs are exactly 0; coherence is None."""
        spec = stack.spec
        self._check(int(jnp.shape(spec.pixels)[0]))
        idx = jnp.asarray(self.indices)
        mask = spec.mask[:, idx]
        values = jnp.where(mask, stack.values[:, idx], 0.0)
        ref = self.indices.index(spec.reference_pixel) if spec.reference_pixel in self.indices else -1
        new_spec = StackSpec(
            pixels=spec.pixels[idx],
            epochs=spec.epochs,
            mask=mask,
            los_sign=spec.los_sign,
            reference_pixel=ref,
            reference_epoch=spec.reference_epoch,
        )
        return DisplacementStack(values=values, spec=new_spec, provenance=propagate(stack.provenance), coherence=None)

    def matrix(self, spec: StackSpec) -> Float[Array, "m n"]:
        """Dense ``blockdiag_e(diag(m_e)[indices, :])``."""
        n_pix = int(jnp.shape(spec.pixels)[0])
        self._check(n_pix)
        _check_dense(int(jnp.shape(spec.mask)[0]) * n_pix)
        dtype = jnp.result_type(spec.pixels)
        sel = jnp.eye(n_pix, dtype=dtype)[jnp.asarray(self.indices), :]
        w = sel[None, :, :] * spec.mask.astype(dtype)[:, None, :]
        return _blockdiag(w)
