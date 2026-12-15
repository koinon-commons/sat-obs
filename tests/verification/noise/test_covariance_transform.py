"""P04-C05: covariance transform M C M^T above DENSE_LIMIT (phase-04 design 3.3, 7; reference key lohman_simons2005).

The formula ``Cov(M x) = M C M^T`` is DERIVED; the registry key ``lohman_simons2005`` is the application to
downsampling (Lohman and Simons 2005). ``transform_by_stack_transform`` is exercised at n = 6400 (one epoch on an 80
by 80 grid and two epochs on a 40 by 80 grid), above ``DENSE_LIMIT``, with a ``TurbulenceOnGrid`` of stated sill and
range: ``BlockMean``, ``Subsample`` and ``GroupMean`` natively with output size m <= 300, and the square maps
``ReferencePoint``, ``ReferenceEpoch`` and ``ApplyMask`` through ``output_rows`` of m = 256 rows chosen by a fixed
seed to include the reference rows (exactly zero), masked rows and the rows that carry the subtraction; one chain
case applies ``ReferencePoint`` and then ``Subsample`` (the chained pushforward of design 3.3, the second step
through a hand-built spec).

The oracle is independent of the code under test: M is assembled by explicit loops (never ``array_action`` or
``matrix``), the exponential kernel is evaluated in NumPy in row chunks of 400 (the full n by n matrix is never
stored) and ``M C M^T`` is accumulated chunkwise. The check is on the m by m matrix, allowed because the limit
applies to m.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportOptionalSubscript=false, reportAttributeAccessIssue=false
# why: partially Unknown jax.numpy signatures and the scipy.sparse stubs (shape Optional, tocsr on products)
# (docs/decisions/tooling.md)
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sps

from satobs.core.interfaces import StackSpec
from satobs.geometry.grid import RegularGrid
from satobs.noise.grouping import GroupMean
from satobs.noise.operator import DENSE_LIMIT, AbstractNoiseOperator, SolveConfig
from satobs.noise.pushforward import ReferenceFrame, transform_by_stack_transform
from satobs.noise.solvers import LogdetProbes
from satobs.noise.turbulence import TurbulenceOnGrid
from satobs.obs.downsample import BlockMean, Subsample
from satobs.obs.mask import ApplyMask
from satobs.obs.reference import ReferenceEpoch, ReferencePoint
from satobs.obs.stack import AbstractStackTransform, make_stack_spec
from satobs.testing.noise_scenes import lattice_pixels
from satobs.testing.provenance import reference
from satobs.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.verification

DTYPE = "float64"
SILL = 1.0  # stated synthetic sill (units of the squared field; no physical claim)
RANGE = 12.0  # stated range in pixel spacings (spacing 1)
CHUNK = 400  # kernel rows per chunk of the oracle (design 7, C05)
M_ROWS = 256  # output_rows of the square maps
N_TOTAL = 6400
LAYOUTS = {"1x80x80": (1, 80, 80), "2x40x80": (2, 40, 80)}
SIGN = "toward_satellite"
CONFIG = SolveConfig.for_dtype(np.float64, max_steps=500, cond_bound=1.0e3)
PROBES = LogdetProbes(key=jax.random.key(0), n_probe=2, lanczos_steps=8)

assert reference("lohman_simons2005") is not None  # the registry key of this criterion must resolve


# ---- scene -----------------------------------------------------------------------------------------------------
def _scene(ne: int, ny: int, nx: int, seed: int) -> tuple[StackSpec, TurbulenceOnGrid, np.ndarray, int, int]:
    npix = ny * nx
    rng = np.random.default_rng(seed)
    mask = rng.random((ne, npix)) > 0.15
    ref_pixel = int(rng.integers(0, npix))
    ref_epoch = ne - 1
    mask[:, ref_pixel] = True
    if ne > 1:
        mask[ref_epoch, ref_pixel] = False  # the reference pixel is masked at the last epoch: that epoch has zero rows
    spec = make_stack_spec(
        lattice_pixels(ny, nx, 1.0),
        jnp.arange(ne, dtype=jnp.float64),
        jnp.asarray(mask),
        los_sign=SIGN,
        reference_pixel=ref_pixel,
        reference_epoch=ref_epoch if ne > 1 else 0,
    )
    grid = RegularGrid(x0=0.0, y0=0.0, dx=1.0, dy=-1.0, nx=nx, ny=ny, crs="EPSG:32631")
    op = TurbulenceOnGrid(
        grid=grid,
        sill=jnp.asarray(SILL),
        range_=jnp.asarray(RANGE),
        family="exponential",
        nu=0.5,
        n_epoch=ne,
        solve_config=CONFIG,
        probes=PROBES,
    )
    return spec, op, mask, ref_pixel, ref_epoch


# ---- independent oracle: M by explicit loops, kernel in chunks of 400 -----------------------------------------
def _rows_reference_point(mask: np.ndarray, r: int) -> list[list[tuple[int, float]]]:
    ne, npix = mask.shape
    rows: list[list[tuple[int, float]]] = []
    for e in range(ne):
        for p in range(npix):
            if mask[e, p] and mask[e, r] and p != r:
                rows.append([(e * npix + p, 1.0), (e * npix + r, -1.0)])
            else:
                rows.append([])
    return rows


def _rows_reference_epoch(mask: np.ndarray, k: int) -> list[list[tuple[int, float]]]:
    ne, npix = mask.shape
    rows: list[list[tuple[int, float]]] = []
    for e in range(ne):
        for p in range(npix):
            if mask[e, p] and mask[k, p] and e != k:
                rows.append([(e * npix + p, 1.0), (k * npix + p, -1.0)])
            else:
                rows.append([])
    return rows


def _rows_apply_mask(mask: np.ndarray, other: np.ndarray) -> list[list[tuple[int, float]]]:
    ne, npix = mask.shape
    return [[(e * npix + p, 1.0)] if (mask[e, p] and other[e, p]) else [] for e in range(ne) for p in range(npix)]


def _rows_block_mean(mask: np.ndarray, ny: int, nx: int, ly: int, lx: int) -> list[list[tuple[int, float]]]:
    ne, npix = mask.shape
    rows: list[list[tuple[int, float]]] = []
    for e in range(ne):
        for by in range(ny // ly):
            for bx in range(nx // lx):
                members = [
                    (e * npix + (by * ly + i) * nx + bx * lx + j)
                    for i in range(ly)
                    for j in range(lx)
                    if mask[e, (by * ly + i) * nx + bx * lx + j]
                ]
                rows.append([(k, 1.0 / len(members)) for k in members])
    return rows


def _rows_subsample(mask: np.ndarray, idx: tuple[int, ...]) -> list[list[tuple[int, float]]]:
    ne, npix = mask.shape
    return [[(e * npix + p, 1.0)] if mask[e, p] else [] for e in range(ne) for p in idx]


def _rows_group_mean(mask: np.ndarray, labels: tuple[int, ...]) -> list[list[tuple[int, float]]]:
    ne, npix = mask.shape
    n_groups = max(labels) + 1
    rows: list[list[tuple[int, float]]] = []
    for e in range(ne):
        for g in range(n_groups):
            members = [e * npix + p for p in range(npix) if labels[p] == g and mask[e, p]]
            rows.append([(k, 1.0 / len(members)) for k in members])
    return rows


def _sparse(rows: list[list[tuple[int, float]]], n: int) -> sps.csr_matrix:
    r, c, v = [], [], []
    for i, row in enumerate(rows):
        for k, w in row:
            r.append(i)
            c.append(k)
            v.append(w)
    return sps.csr_matrix((v, (r, c)), shape=(len(rows), n))


def _kernel_rows(ks: np.ndarray, ne: int, ny: int, nx: int) -> np.ndarray:
    """Rows ``C[ks, :]`` of ``I_epoch (x) C_s`` with ``C_s = sill exp(-h / range)``, evaluated in NumPy."""
    npix = ny * nx
    py, px = np.divmod(np.arange(npix), nx)
    xy = np.stack([px, py], axis=1).astype(float)
    out = np.zeros((len(ks), ne * npix))
    for i, k in enumerate(ks):
        e, p = divmod(int(k), npix)
        h = np.sqrt(np.sum((xy - xy[p]) ** 2, axis=1))
        out[i, e * npix : (e + 1) * npix] = SILL * np.exp(-h / RANGE)
    return out


def _oracle(m_sp: sps.csr_matrix, ne: int, ny: int, nx: int) -> np.ndarray:
    """``M C M^T`` accumulated over chunks of 400 kernel rows (the n by n matrix is never stored)."""
    n = ne * ny * nx
    acc = np.zeros((m_sp.shape[0], n))
    for start in range(0, n, CHUNK):
        ks = np.arange(start, min(start + CHUNK, n))
        acc += m_sp[:, ks].toarray() @ _kernel_rows(ks, ne, ny, nx)
    return np.asarray((m_sp @ acc.T).T)


def _pick_rows(forced: np.ndarray, n: int, seed: int) -> np.ndarray:
    """``M_ROWS`` distinct sorted rows: the forced ones first, the remainder drawn by the stated seed."""
    rng = np.random.default_rng(seed)
    forced = np.unique(forced)
    rest = rng.permutation(np.setdiff1d(np.arange(n), forced))[: M_ROWS - len(forced)]
    return np.sort(np.concatenate([forced, rest]))


def _transform(
    name: str, ne: int, ny: int, nx: int, mask: np.ndarray, ref_pixel: int, ref_epoch: int
) -> tuple[AbstractStackTransform, list[list[tuple[int, float]]], np.ndarray | None, ReferenceFrame]:
    """Return the transform, the explicit rows of M, the ``output_rows`` (or None) and the expected frame."""
    npix = ny * nx
    n = ne * npix
    rng = np.random.default_rng(101)
    if name == "ReferencePoint":
        t = ReferencePoint(pixel=ref_pixel)
        forced = np.array([e * npix + ref_pixel for e in range(ne)] + [e * npix + ref_pixel + 1 for e in range(ne)])
        masked = np.flatnonzero(~mask.reshape(-1))[:8]
        return (
            t,
            _rows_reference_point(mask, ref_pixel),
            _pick_rows(np.concatenate([forced, masked]), n, 7),
            ReferenceFrame(ref_pixel, None, ("obs.reference_point",)),
        )
    if name == "ReferenceEpoch":
        t = ReferenceEpoch(epoch=ref_epoch)
        forced = np.array([ref_epoch * npix + p for p in (0, 1, ref_pixel)] + [3, ref_pixel])
        masked = np.flatnonzero(~mask.reshape(-1))[:8]
        return (
            t,
            _rows_reference_epoch(mask, ref_epoch),
            _pick_rows(np.concatenate([forced, masked]), n, 8),
            ReferenceFrame(None, ref_epoch, ("obs.reference_epoch",)),
        )
    if name == "ApplyMask":
        other = rng.random((ne, npix)) > 0.3
        t = ApplyMask(mask=jnp.asarray(other))
        off = np.flatnonzero(~(mask & other).reshape(-1))[:12]
        return t, _rows_apply_mask(mask, other), _pick_rows(off, n, 9), ReferenceFrame(None, None, ("obs.apply_mask",))
    if name == "BlockMean":
        ly, lx = (8, 8) if ne == 1 else (4, 8)
        grid = RegularGrid(x0=0.0, y0=0.0, dx=1.0, dy=-1.0, nx=nx, ny=ny, crs="EPSG:32631")
        return (
            BlockMean(grid=grid, factor=(ly, lx)),
            _rows_block_mean(mask, ny, nx, ly, lx),
            None,
            ReferenceFrame(None, None, ("obs.block_mean",)),
        )
    if name == "Subsample":
        idx = tuple(int(i) for i in rng.choice(npix, size=140, replace=False))
        return Subsample(indices=idx), _rows_subsample(mask, idx), None, ReferenceFrame(None, None, ("obs.subsample",))
    labels = tuple(int((p * 7 + p // 3) % 120) for p in range(npix))
    return (
        GroupMean(groups=labels),
        _rows_group_mean(mask, labels),
        None,
        ReferenceFrame(None, None, ("obs.group_mean",)),
    )


NAMES = ("BlockMean", "Subsample", "GroupMean", "ReferencePoint", "ReferenceEpoch", "ApplyMask")


def _check(pf: Any, m_sp: sps.csr_matrix, ne: int, ny: int, nx: int, label: str) -> None:
    m_out = m_sp.shape[0]
    assert m_out <= 300 and m_out <= DENSE_LIMIT  # the limit applies to the output size before dense() is called
    want = _oracle(m_sp, ne, ny, nx)
    sp = np.asarray(m_sp.getnnz(axis=1)) > 0
    assert np.array_equal(np.asarray(pf.support), sp)
    got = np.asarray(pf.dense())
    assert got.shape == (m_out, m_out)
    assert np.all(got[~sp] == 0.0) and np.all(got[:, ~sp] == 0.0)  # exactly zero off support
    assert_array_roundoff(got, want, n_ops=N_TOTAL, dtype=DTYPE, label=f"{label}: dense vs chunked NumPy M C M^T")
    x = np.asarray(jax.random.normal(jax.random.key(5), (m_out,)))
    assert_array_roundoff(
        np.asarray(pf.matvec(jnp.asarray(x))), want @ x, n_ops=N_TOTAL + m_out, dtype=DTYPE, label=f"{label}: matvec"
    )


CASES = [
    pytest.param(layout, name, id=f"{layout}-{name}")
    for layout in LAYOUTS
    for name in NAMES
    if not (layout == "1x80x80" and name == "ReferenceEpoch")  # one epoch is the reference epoch: every row is zero
]


@pytest.mark.slow
@pytest.mark.parametrize(("layout", "name"), CASES)
def test_covariance_transform_by_stack_transform_above_dense_limit(layout: str, name: str):
    """N = 6400 > DENSE_LIMIT: the m by m pushforward equals an independent chunked NumPy ``M C M^T`` (m <= 300)."""
    ne, ny, nx = LAYOUTS[layout]
    assert ne * ny * nx == N_TOTAL > DENSE_LIMIT
    spec, op, mask, ref_pixel, ref_epoch = _scene(ne, ny, nx, seed=42)
    t, rows, out_rows, frame = _transform(name, ne, ny, nx, mask, ref_pixel, ref_epoch)
    m_full = _sparse(rows, N_TOTAL)
    assert m_full.shape[0] == (N_TOTAL if out_rows is not None else m_full.shape[0])
    pf = transform_by_stack_transform(
        op, t, spec, solve_config=CONFIG, probes=PROBES, output_rows=None if out_rows is None else jnp.asarray(out_rows)
    )
    m_sp = m_full if out_rows is None else m_full[out_rows]
    assert pf.size == m_sp.shape[0]
    assert pf.frame == frame
    if out_rows is not None:
        assert pf.size == M_ROWS
        assert (~np.asarray(pf.support)).any()  # reference or masked rows are in the output and are exactly zero
    _check(pf, m_sp, ne, ny, nx, f"{layout} {name}")


@pytest.mark.slow
@pytest.mark.parametrize("layout", tuple(LAYOUTS))
def test_covariance_transform_chained_pushforward_above_dense_limit(layout: str):
    """ReferencePoint then Subsample through the chaining of design 3.3 (spec of the second step built by hand)."""
    ne, ny, nx = LAYOUTS[layout]
    npix = ny * nx
    spec, op, mask, ref_pixel, _ = _scene(ne, ny, nx, seed=43)
    t1 = ReferencePoint(pixel=ref_pixel)
    pf1 = transform_by_stack_transform(op, t1, spec, solve_config=CONFIG, probes=PROBES)
    assert pf1.size == N_TOTAL > DENSE_LIMIT  # matrix-free: the first step alone cannot be densified
    with pytest.raises(ValueError, match="DENSE_LIMIT"):
        pf1.dense()
    idx = (ref_pixel, 0, 17, npix - 1, npix // 2, *range(30, 130, 2))
    spec2 = make_stack_spec(
        lattice_pixels(ny, nx, 1.0),
        jnp.arange(ne, dtype=jnp.float64),
        jnp.ones((ne, npix), dtype=bool),
        los_sign=SIGN,
        reference_pixel=ref_pixel,
        reference_epoch=0,
    )
    t2 = Subsample(indices=idx)
    pf2 = transform_by_stack_transform(pf1, t2, spec2, solve_config=CONFIG, probes=PROBES)
    assert pf2.base is op
    assert pf2.frame == ReferenceFrame(ref_pixel, None, ("obs.reference_point", "obs.subsample"))
    m1 = _sparse(_rows_reference_point(mask, ref_pixel), N_TOTAL)
    m2 = _sparse(_rows_subsample(np.ones((ne, npix), dtype=bool), idx), N_TOTAL)
    m_sp = (m2 @ m1).tocsr()
    sp = np.asarray(pf2.support).reshape(ne, len(idx))
    assert not sp[:, 0].any()  # Subsample's row of the reference pixel is nonzero alone, zero after ReferencePoint
    _check(pf2, m_sp, ne, ny, nx, f"{layout} ReferencePoint then Subsample")


def test_covariance_transform_oracle_agrees_with_a_dense_small_case():
    """Control of the chunked oracle: on an 8 by 8 grid it equals the dense formula built directly."""
    ny = nx = 8
    mask = np.random.default_rng(1).random((1, ny * nx)) > 0.2
    m_sp = _sparse(_rows_block_mean(mask, ny, nx, 2, 2), ny * nx)
    xy = lattice_pixels(ny, nx, 1.0)
    h = np.sqrt(np.sum((np.asarray(xy)[:, None] - np.asarray(xy)[None]) ** 2, axis=-1))
    dense = m_sp.toarray() @ (SILL * np.exp(-h / RANGE)) @ m_sp.toarray().T
    assert_array_roundoff(_oracle(m_sp, 1, ny, nx), dense, n_ops=ny * nx, dtype=DTYPE, label="chunked oracle control")


def test_covariance_transform_base_is_a_noise_operator_and_unflattened_by_one_step():
    """One stack step on a bare operator keeps the operator as base and reports the transform's registry key."""
    spec, op, _, ref_pixel, _ = _scene(1, 80, 80, seed=1)
    pf = transform_by_stack_transform(
        op, ReferencePoint(pixel=ref_pixel), spec, solve_config=CONFIG, probes=PROBES, output_rows=jnp.arange(10)
    )
    assert isinstance(pf.base, AbstractNoiseOperator) and pf.base is op
