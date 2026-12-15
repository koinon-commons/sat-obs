"""Unit tests for satobs.obs.downsample (design 2.11, D6, criterion P01-C06). Synthetic data only.

This is the one file in tests/unit/obs allowed to call ``reference()``, for speed_of_light and the Sentinel-1
C-band wavelength and frequency (unit conversions go through ``satobs.core.units``).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import TypeCheckError

from satobs.core import units
from satobs.core.interfaces import DisplacementStack, ModelMetadata, ProvenanceTag
from satobs.geometry import conventions
from satobs.geometry.grid import RegularGrid
from satobs.obs import downsample as ds
from satobs.obs.stack import make_stack_spec, transform_covariance_dense
from satobs.testing.provenance import reference
from satobs.testing.scenes import tagged_provenance
from satobs.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

SYN = tagged_provenance(ProvenanceTag.SYNTHETIC, ("p",), ("1",), ("2020-01-01",))
GRID = RegularGrid(x0=0.0, y0=60.0, dx=10.0, dy=-10.0, nx=6, ny=4, crs="EPSG:32611")
FACTOR = (2, 3)  # (row looks, col looks)
NE = 3
NPIX = GRID.nx * GRID.ny
F64 = "float64"
BLOCK0 = [0, 1, 2, 6, 7, 8]  # flat pixels of output block 0 (rows 0-1, cols 0-2)


def _mask(kind):
    m = np.ones((NE, NPIX), dtype=bool)
    if kind == "masked":
        m = np.random.default_rng(3).random((NE, NPIX)) > 0.35
        m[0, BLOCK0] = False  # epoch 0: block 0 fully masked
        m[1, BLOCK0] = False
        m[1, [0, 7]] = True  # epoch 1: block 0 partially masked (2 of 6 valid)
        m[2, BLOCK0] = True  # epoch 2: block 0 fully valid
    return m


def _stack(kind="unmasked", seed=0, ref_pix=-1, coherence=False):
    spec = make_stack_spec(
        GRID.centres(),
        jnp.arange(NE, dtype=jnp.float64),
        jnp.asarray(_mask(kind)),
        los_sign="toward_satellite",
        reference_pixel=ref_pix,
        reference_epoch=-1,
    )
    vals = jax.random.normal(jax.random.key(seed), (NE, NPIX), dtype=jnp.float64)
    coh = jnp.full((NE, NPIX), 0.5) if coherence else None
    return DisplacementStack(values=vals, spec=spec, provenance=SYN, coherence=coh)


def _dense_block_loop(mask_row, grid, looks):
    """NumPy loop of (D6) for one epoch: W[q, p] = m_p / sum_{p' in B_q} m_p' (0 for a fully masked block)."""
    ly, lx = looks
    ny2, nx2 = grid.ny // ly, grid.nx // lx
    w = np.zeros((ny2 * nx2, grid.ny * grid.nx))
    for qi in range(ny2):
        for qj in range(nx2):
            q = qi * nx2 + qj
            members = [(qi * ly + a) * grid.nx + (qj * lx + b) for a in range(ly) for b in range(lx)]
            s = sum(float(mask_row[p]) for p in members)
            for p in members:
                w[q, p] = float(mask_row[p]) / s if s > 0 else 0.0
    return w


def _dense_full(mask, grid, looks):
    mats = [_dense_block_loop(mask[e], grid, looks) for e in range(mask.shape[0])]
    m, n = mats[0].shape
    out = np.zeros((len(mats) * m, len(mats) * n))
    for e, w in enumerate(mats):
        out[e * m : (e + 1) * m, e * n : (e + 1) * n] = w
    return out


def _dense_select(mask, indices):
    k = len(indices)
    out = np.zeros((mask.shape[0] * k, mask.shape[0] * mask.shape[1]))
    for e in range(mask.shape[0]):
        for j, p in enumerate(indices):
            out[e * k + j, e * mask.shape[1] + p] = float(mask[e, p])
    return out


# ---- multilook / multilook_matrix -----------------------------------------------------------------------------------
def test_multilook_matches_numpy_block_loop():
    """Multilook equals the plain block average (D6, all valid) for a real array; key obs.multilook."""
    z = np.random.default_rng(1).normal(size=(2, 4, 6))
    got = ds.multilook(jnp.asarray(z), FACTOR)
    want = np.zeros((2, 2, 2))
    for i in range(2):
        for j in range(2):
            want[:, i, j] = z[:, i * 2 : i * 2 + 2, j * 3 : j * 3 + 3].mean(axis=(1, 2))
    assert_array_roundoff(got, want, n_ops=6, dtype=F64, label="multilook real vs loop")


def test_multilook_complex():
    """Complex input is averaged as complex (linear over C): real and imaginary parts average separately."""
    r = np.random.default_rng(2)
    z = r.normal(size=(4, 6)) + 1j * r.normal(size=(4, 6))
    got = np.asarray(ds.multilook(jnp.asarray(z), FACTOR))
    assert np.iscomplexobj(got)
    re = np.asarray(ds.multilook(jnp.asarray(z.real), FACTOR))
    im = np.asarray(ds.multilook(jnp.asarray(z.imag), FACTOR))
    assert_array_roundoff(np.real(got), re, n_ops=6, dtype=F64, label="multilook complex re")
    assert_array_roundoff(np.imag(got), im, n_ops=6, dtype=F64, label="multilook complex im")


def test_multilook_matrix_equals_dense_loop_and_multilook():
    """multilook_matrix equals the D6 loop with all-valid mask and acts as multilook on row-major vec."""
    m = np.asarray(ds.multilook_matrix(GRID, FACTOR))
    want = _dense_block_loop(np.ones(NPIX, dtype=bool), GRID, FACTOR)
    assert m.shape == (4, NPIX)
    assert_array_roundoff(m, want, n_ops=6, dtype=F64, label="multilook_matrix vs loop")
    z = np.random.default_rng(4).normal(size=(GRID.ny, GRID.nx))
    got = np.asarray(ds.multilook(jnp.asarray(z), FACTOR)).reshape(-1)
    assert_array_roundoff(m @ z.reshape(-1), got, n_ops=6, dtype=F64, label="multilook_matrix vs multilook")


@pytest.mark.parametrize("looks", [(3, 3), (2, 4), (0, 1), (1, -1)])
def test_looks_invalid_raises(looks):
    """Non-divisible or non-positive looks raise ValueError."""
    with pytest.raises(ValueError, match="looks"):
        ds.multilook_matrix(GRID, looks)
    with pytest.raises(ValueError, match="looks"):
        ds.multilook(jnp.zeros((GRID.ny, GRID.nx)), looks)


def test_multilook_bad_rank_raises():
    """A 1-D input has no (row, col) axes."""
    with pytest.raises((ValueError, TypeCheckError)):
        ds.multilook(jnp.zeros(6), (1, 1))


# ---- BlockMean ------------------------------------------------------------------------------------------------------
def test_blockmean_nondivisible_raises():
    """A factor that does not divide the grid, or is not positive, raises."""
    with pytest.raises(ValueError, match="factor"):
        ds.BlockMean(grid=GRID, factor=(3, 3))
    with pytest.raises(ValueError, match="factor"):
        ds.BlockMean(grid=GRID, factor=(0, 2))


def test_metadata():
    """Registry metadata keys and invariants."""
    t = ds.BlockMean(grid=GRID, factor=FACTOR)
    assert isinstance(t.metadata, ModelMetadata)
    assert t.metadata.key == "obs.block_mean"
    assert ds.Subsample(indices=(0,)).metadata.key == "obs.subsample"
    assert "provenance_propagation" in t.metadata.invariants
    assert t.metadata.non_smooth == ()


def test_output_grid():
    """Output grid keeps the corner and crs and scales the spacings by the factor."""
    g = ds.BlockMean(grid=GRID, factor=FACTOR).output_grid()
    assert (g.nx, g.ny) == (2, 2)
    assert (g.x0, g.y0, g.dx, g.dy, g.crs) == (0.0, 60.0, 30.0, -20.0, "EPSG:32611")


@pytest.mark.parametrize("kind", ["unmasked", "masked"])
def test_blockmean_matrix_equals_dense_loop(kind):
    """matrix(spec) equals the dense NumPy loop of D6 per epoch (n_ops = block size 6)."""
    s = _stack(kind)
    m = np.asarray(ds.BlockMean(grid=GRID, factor=FACTOR).matrix(s.spec))
    want = _dense_full(np.asarray(s.spec.mask), GRID, FACTOR)
    assert m.shape == (NE * 4, NE * NPIX)
    assert_array_roundoff(m, want, n_ops=6, dtype=F64, label=f"BlockMean matrix {kind}")


@pytest.mark.parametrize("kind", ["unmasked", "masked"])
def test_blockmean_apply_equals_matrix_vec(kind):
    """Apply equals matrix @ vec(masked values), including masked blocks."""
    s = _stack(kind)
    t = ds.BlockMean(grid=GRID, factor=FACTOR)
    y = t(s)
    vec = np.asarray(jnp.where(s.spec.mask, s.values, 0.0)).reshape(-1)
    want = np.asarray(t.matrix(s.spec)) @ vec
    assert y.values.shape == (NE, 4)
    assert_array_roundoff(np.asarray(y.values).reshape(-1), want, n_ops=6, dtype=F64, label=f"BlockMean apply {kind}")


def test_blockmean_masked_edge_cases():
    """All-masked block: mask False, value exactly 0. Partial block: mean of the valid pixels only."""
    s = _stack("masked")
    y = ds.BlockMean(grid=GRID, factor=FACTOR)(s)
    assert not bool(y.spec.mask[0, 0])
    assert float(y.values[0, 0]) == 0.0
    assert not bool(y.spec.mask[1, 0] is False) and bool(y.spec.mask[1, 0])
    v = np.asarray(s.values)
    assert_array_roundoff(float(y.values[1, 0]), v[1, [0, 7]].mean(), n_ops=6, dtype=F64, label="partial block mean")
    assert_array_roundoff(float(y.values[2, 0]), v[2, BLOCK0].mean(), n_ops=6, dtype=F64, label="full block mean")
    m = np.asarray(s.spec.mask)
    want_mask = np.array(
        [
            [
                m[e, [(qi * 2 + a) * GRID.nx + qj * 3 + b for a in range(2) for b in range(3)]].any()
                for qi in range(2)
                for qj in range(2)
            ]
            for e in range(NE)
        ]
    )
    assert np.array_equal(np.asarray(y.spec.mask), want_mask)
    assert bool(jnp.all(jnp.where(y.spec.mask, True, y.values == 0.0)))


def test_blockmean_nan_under_mask_does_not_leak():
    """NaN under the mask reaches neither values nor gradients (all-masked block included)."""
    s = _stack("masked")
    t = ds.BlockMean(grid=GRID, factor=FACTOR)
    bad = jnp.where(s.spec.mask, s.values, jnp.nan)
    assert bool(jnp.all(jnp.isfinite(t(DisplacementStack(values=bad, spec=s.spec, provenance=SYN)).values)))

    def f(v):
        return jnp.sum(t(DisplacementStack(values=v, spec=s.spec, provenance=SYN)).values ** 2)

    assert bool(jnp.all(jnp.isfinite(jax.grad(f)(bad))))


def test_blockmean_output_spec():
    """Output spec: grid centres, epochs, los_sign, provenance object, coherence None, reference block."""
    ref = 2 * GRID.nx + 4  # row 2, col 4 -> block (1, 1) -> q = 3
    s = _stack("unmasked", ref_pix=ref, coherence=True)
    t = ds.BlockMean(grid=GRID, factor=FACTOR)
    y = t(s)
    assert y.provenance is s.provenance
    assert y.coherence is None
    assert y.spec.reference_pixel == 3
    assert y.spec.los_sign == s.spec.los_sign
    assert y.spec.reference_epoch == s.spec.reference_epoch
    np.testing.assert_array_equal(y.spec.epochs, s.spec.epochs)
    np.testing.assert_array_equal(y.spec.pixels, t.output_grid().centres())
    assert t(_stack()).spec.reference_pixel == -1


def test_blockmean_wrong_pixel_count_raises():
    """A grid whose pixel count differs from the stack raises."""
    other = RegularGrid(x0=0.0, y0=0.0, dx=1.0, dy=-1.0, nx=4, ny=4, crs="EPSG:32611")
    with pytest.raises(ValueError, match="pixel"):
        ds.BlockMean(grid=other, factor=(2, 2))(_stack())
    with pytest.raises(ValueError, match="pixel"):
        ds.BlockMean(grid=other, factor=(2, 2)).matrix(_stack().spec)


def test_blockmean_linearity():
    """T(a x + b y) = a T(x) + b T(y) for a fixed mask."""
    t = ds.BlockMean(grid=GRID, factor=FACTOR)
    x, y = _stack("masked", 1), _stack("masked", 2)
    a, b = 1.7, -0.4
    z = DisplacementStack(values=a * x.values + b * y.values, spec=x.spec, provenance=SYN)
    assert_array_roundoff(t(z).values, a * t(x).values + b * t(y).values, n_ops=8, dtype=F64, label="linearity")


def test_dense_size_limit():
    """Matrix raises ValueError beyond n = 4096."""
    big = RegularGrid(x0=0.0, y0=0.0, dx=1.0, dy=-1.0, nx=70, ny=70, crs="EPSG:32611")
    spec = make_stack_spec(big.centres(), jnp.arange(1.0), jnp.ones((1, 4900), dtype=bool), los_sign="toward_satellite")
    with pytest.raises(ValueError, match="4096"):
        ds.BlockMean(grid=big, factor=(2, 2)).matrix(spec)
    with pytest.raises(ValueError, match="4096"):
        ds.Subsample(indices=(0, 1)).matrix(spec)


def test_blockmean_grad_equals_matrix_transpose():
    """Grad of sum(w * T(x)) equals M^T w (T is exactly linear for a fixed mask)."""
    s = _stack("masked")
    t = ds.BlockMean(grid=GRID, factor=FACTOR)
    w = jax.random.normal(jax.random.key(9), (NE, 4), dtype=jnp.float64)

    def f(v):
        return jnp.sum(w * t(DisplacementStack(values=v, spec=s.spec, provenance=SYN)).values)

    g = np.asarray(jax.grad(f)(s.values)).reshape(-1)
    want = np.asarray(t.matrix(s.spec)).T @ np.asarray(w).reshape(-1)
    assert_array_roundoff(g, want, n_ops=6, dtype=F64, label="BlockMean grad = M^T w")


# ---- Subsample ------------------------------------------------------------------------------------------------------
IDX = (1, 5, 8, 20)


@pytest.mark.parametrize("kind", ["unmasked", "masked"])
def test_subsample_matrix_and_apply(kind):
    """Subsample matrix equals the dense selection loop; apply equals matrix @ vec."""
    s = _stack(kind)
    t = ds.Subsample(indices=IDX)
    m = np.asarray(t.matrix(s.spec))
    mask = np.asarray(s.spec.mask)
    assert_array_roundoff(m, _dense_select(mask, IDX), n_ops=1, dtype=F64, label=f"Subsample matrix {kind}")
    y = t(s)
    vec = np.asarray(jnp.where(s.spec.mask, s.values, 0.0)).reshape(-1)
    assert_array_roundoff(
        np.asarray(y.values).reshape(-1), m @ vec, n_ops=1, dtype=F64, label=f"Subsample apply {kind}"
    )
    np.testing.assert_array_equal(y.spec.mask, mask[:, list(IDX)])
    np.testing.assert_array_equal(y.spec.pixels, np.asarray(s.spec.pixels)[list(IDX)])
    assert y.provenance is s.provenance
    assert y.coherence is None


def test_subsample_masked_is_zero_and_nan_safe():
    """Masked outputs are exactly 0 even when the input is NaN under the mask."""
    s = _stack("masked")
    bad = DisplacementStack(values=jnp.where(s.spec.mask, s.values, jnp.nan), spec=s.spec, provenance=SYN)
    y = ds.Subsample(indices=IDX)(bad)
    assert bool(jnp.all(jnp.isfinite(y.values)))
    assert bool(jnp.all(jnp.where(y.spec.mask, True, y.values == 0.0)))


def test_subsample_reference_pixel_mapping():
    """The reference pixel maps to its position in indices, or -1 if dropped or unset."""
    t = ds.Subsample(indices=IDX)
    assert t(_stack(ref_pix=8)).spec.reference_pixel == 2
    assert t(_stack(ref_pix=9)).spec.reference_pixel == -1
    assert t(_stack()).spec.reference_pixel == -1


@pytest.mark.parametrize("idx", [(), (-1,), (NPIX,), (1, 1)])
def test_subsample_invalid_indices_raise(idx):
    """Empty, out-of-range and duplicate indices raise ValueError."""
    with pytest.raises(ValueError, match="indices"):
        ds.Subsample(indices=idx)(_stack())
    with pytest.raises(ValueError, match="indices"):
        ds.Subsample(indices=idx).matrix(_stack().spec)


def test_subsample_linearity_and_grad():
    """Subsample is exactly linear: grad of sum(w * T(x)) is M^T w, and T(a x + b y) = a T(x) + b T(y)."""
    s = _stack("masked")
    t = ds.Subsample(indices=IDX)
    w = jax.random.normal(jax.random.key(5), (NE, len(IDX)), dtype=jnp.float64)

    def f(v):
        return jnp.sum(w * t(DisplacementStack(values=v, spec=s.spec, provenance=SYN)).values)

    g = np.asarray(jax.grad(f)(s.values)).reshape(-1)
    want = np.asarray(t.matrix(s.spec)).T @ np.asarray(w).reshape(-1)
    assert_array_roundoff(g, want, n_ops=1, dtype=F64, label="Subsample grad = M^T w")
    x, y = _stack("masked", 1), _stack("masked", 2)
    z = DisplacementStack(values=2.0 * x.values - 3.0 * y.values, spec=x.spec, provenance=SYN)
    assert_array_roundoff(t(z).values, 2.0 * t(x).values - 3.0 * t(y).values, n_ops=3, dtype=F64, label="sub linearity")


# ---- covariance -----------------------------------------------------------------------------------------------------
def _spd(n, seed):
    a = np.random.default_rng(seed).normal(size=(n, n))
    return a @ a.T / n + np.eye(n)


@pytest.mark.parametrize("kind", ["unmasked", "masked"])
@pytest.mark.parametrize("name", ["block_mean", "subsample", "multilook"])
def test_downsample_covariance_dense_loop(name, kind):
    """transform_covariance_dense equals a triple loop over the dense D6 definition (Lohman and Simons 2005).

    For ``multilook`` the unmasked ``multilook_matrix`` is the operator; the masked variant applies it to a
    covariance pre-multiplied by diag(vec(mask)) (masked data are zeros).
    """
    s = _stack(kind)
    mask = np.asarray(s.spec.mask)
    n = NE * NPIX
    c = _spd(n, 7)
    if name == "subsample":
        t = ds.Subsample(indices=IDX)
        m, spec, c_in, n_terms = _dense_select(mask, IDX), s.spec, c, 1
    elif name == "block_mean":
        t = ds.BlockMean(grid=GRID, factor=FACTOR)
        m, spec, c_in, n_terms = _dense_full(mask, GRID, FACTOR), s.spec, c, 6
    else:
        t = ds.BlockMean(grid=GRID, factor=FACTOR)
        m = np.kron(np.eye(NE), np.asarray(ds.multilook_matrix(GRID, FACTOR)))
        spec = _stack("unmasked").spec
        d = np.diag(mask.reshape(-1).astype(float)) if kind == "masked" else np.eye(n)
        c_in, n_terms = d @ c @ d, 6
    want = np.zeros((m.shape[0], m.shape[0]))
    for i in range(m.shape[0]):
        for j in range(m.shape[0]):
            want[i, j] = sum(m[i, a] * c_in[a, b] * m[j, b] for a in np.nonzero(m[i])[0] for b in np.nonzero(m[j])[0])
    got = np.asarray(transform_covariance_dense(t, spec, jnp.asarray(c_in)))
    assert_array_roundoff(got, want, n_ops=2 * n_terms * n_terms, dtype=F64, label=f"cov {name} {kind}")
    assert np.allclose(got, got.T)


# ---- units via registry ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("phase_convention", conventions.PHASE_CONVENTIONS)
def test_blockmean_commutes_with_phase_to_los(phase_convention):
    """Block mean commutes with the phase to LOS scaling of D5 (both linear); lambda from the registry.

    Wavelength is ``sentinel1_cband.wavelength_m`` and, separately, c / f from ``speed_of_light`` and
    ``sentinel1_cband.frequency_hz``.
    """
    lam_ref = float(reference("sentinel1_cband.wavelength_m").value)
    lam_cf = units.wavelength_from_frequency(float(reference("sentinel1_cband.frequency_hz").value))
    t = ds.BlockMean(grid=GRID, factor=FACTOR)
    s = _stack("masked")
    for lam in (lam_ref, lam_cf):
        kw = {"phase_convention": phase_convention, "los_sign": "toward_satellite"}
        a = units.phase_to_los(t(s).values, lam, **kw)
        s_los = DisplacementStack(values=units.phase_to_los(s.values, lam, **kw), spec=s.spec, provenance=SYN)
        assert_array_roundoff(a, t(s_los).values, n_ops=8, dtype=F64, label="blockmean commutes with phase_to_los")
