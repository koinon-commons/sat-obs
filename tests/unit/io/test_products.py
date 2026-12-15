"""Returned data classes of satobs.io (design phase-02 section 2.4): validity, pytree behaviour. No spec key.

Sign convention carried: ``ProductStack.stack.spec.los_sign`` (member of LOS_SIGNS); reference point and date live in
``StackSpec`` and ``ProductInfo``, never in the conventions dict beyond the ``n/a: `` overrides of design section 1.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import TypeCheckError

from satobs.core.interfaces import LOS_SIGNS, DisplacementStack, StackSpec
from satobs.geometry import conventions
from satobs.geometry.grid import RegularGrid
from satobs.geometry.los import PerPixelGeometry
from satobs.io import _prov, products

pytestmark = pytest.mark.unit

NX, NY, NE = 3, 2, 4
GRID = RegularGrid(x0=0.0, y0=0.0, dx=1.0, dy=-1.0, nx=NX, ny=NY, crs="EPSG:4326")
PROV = _prov.synthetic("generated:t")


def _info(**kw):
    base = {
        "product_name": "P",
        "product_version": "1",
        "native_los_sign": LOS_SIGNS[0],
        "native_unit": "meters",
        "native_dtype": "float32",
        "file_sha256": ("a" * 64,),
        "source_files": ("f.nc",),
        "added_reference_epoch": None,
        "attrs": {"k": "v"},
    }
    base.update(kw)
    return products.ProductInfo(**base)


def _stack(n_pix=NX * NY, with_coh=False):
    spec = StackSpec(
        pixels=GRID.centres()[:n_pix],
        epochs=jnp.arange(NE, dtype=jnp.float64),
        mask=jnp.ones((NE, n_pix), dtype=bool),
        los_sign=LOS_SIGNS[0],
        reference_pixel=-1,
        reference_epoch=0,
    )
    coh = jnp.ones((NE, n_pix)) if with_coh else None
    return DisplacementStack(values=jnp.zeros((NE, n_pix)), spec=spec, provenance=PROV, coherence=coh)


def _conv():
    return conventions.standard_conventions(
        reference_point="n/a: product states none", reference_date="n/a: product states none"
    )


def _product_stack(**kw):
    args = {"stack": _stack(), "grid": GRID, "info": _info(), "conventions": _conv()}
    args.update(kw)
    return products.ProductStack(**args)


def test_product_info_fields_and_frozen():
    """ProductInfo is a frozen dataclass with the design fields."""
    info = _info()
    assert [f.name for f in dataclasses.fields(info)] == [
        "product_name",
        "product_version",
        "native_los_sign",
        "native_unit",
        "native_dtype",
        "file_sha256",
        "source_files",
        "added_reference_epoch",
        "attrs",
    ]
    with pytest.raises(dataclasses.FrozenInstanceError):
        info.product_name = "Q"  # pyright: ignore[reportAttributeAccessIssue]


def test_product_info_hashable_and_equal_by_value():
    """Static pytree fields must hash: equal infos hash equal, different attrs differ."""
    assert _info() == _info()
    assert hash(_info()) == hash(_info())
    assert _info(attrs={"k": "w"}) != _info()
    assert len({_info(), _info(), _info(product_name="Q")}) == 2


def test_product_info_validation():
    """Native sign must be in LOS_SIGNS; hashes and basenames align one to one; hex is 64 chars."""
    with pytest.raises(ValueError, match="native_los_sign"):
        _info(native_los_sign="up")
    with pytest.raises(ValueError, match="per source file"):
        _info(file_sha256=("a" * 64, "b" * 64))
    with pytest.raises(ValueError, match="sha256"):
        _info(file_sha256=("zz",))
    with pytest.raises(ValueError, match="basename"):
        _info(source_files=("dir/f.nc",))


def test_product_stack_valid_and_exposes_parts():
    """A consistent ProductStack keeps its parts; provenance is the stack's."""
    ps = _product_stack()
    assert ps.stack.provenance is PROV
    assert ps.grid == GRID
    assert ps.conventions["reference_point"] == "n/a: product states none"
    assert set(ps.conventions) == set(conventions.standard_conventions())


def test_product_stack_rejects_pixel_count_not_grid():
    """The stack carries one value per grid pixel (design 1, Pixels row)."""
    with pytest.raises(ValueError, match="pixel"):
        _product_stack(stack=_stack(n_pix=NX * NY - 1))


def test_product_stack_rejects_bad_conventions():
    """Conventions must be the nine standard keys (design 1, Conventions dict row)."""
    bad = _conv()
    del bad["frame"]
    with pytest.raises(ValueError, match="conventions"):
        _product_stack(conventions=bad)
    with pytest.raises(ValueError, match="conventions"):
        _product_stack(conventions={**_conv(), "extra": "x"})


def test_product_stack_is_pytree_with_static_metadata():
    """Leaves are the arrays only; flatten then unflatten is the identity; jit accepts it (static dict hashes)."""
    ps = _product_stack()
    leaves, treedef = jax.tree_util.tree_flatten(ps)
    assert all(isinstance(leaf, jax.Array) for leaf in leaves)
    back = jax.tree_util.tree_unflatten(treedef, leaves)
    assert back.info == ps.info
    assert back.conventions == ps.conventions
    out = jax.jit(lambda p: p.stack.values.sum())(ps)
    assert float(out) == 0.0


def test_product_stack_coherence_optional():
    """Coherence None and present both pass."""
    assert _product_stack().stack.coherence is None
    assert _product_stack(stack=_stack(with_coh=True)).stack.coherence is not None


def _geometry(n):
    return PerPixelGeometry(jnp.full((n,), 0.6), jnp.full((n,), 0.1), "right")


def _static(**kw):
    n = NX * NY
    args = {
        "geometry": _geometry(n),
        "dem": jnp.zeros((n,)),
        "layover_shadow": jnp.zeros((n,), dtype=jnp.int32),
        "grid": GRID,
        "mask": jnp.ones((n,), dtype=bool),
        "info": _info(),
        "provenance": PROV,
    }
    args.update(kw)
    return products.StaticLayers(**args)


def test_static_layers_valid_and_pytree():
    """A consistent StaticLayers builds and round-trips through tree flatten."""
    sl = _static()
    leaves, treedef = jax.tree_util.tree_flatten(sl)
    assert jax.tree_util.tree_unflatten(treedef, leaves).provenance == PROV
    assert sl.geometry.los(GRID.centres()).shape == (NX * NY, 3)


@pytest.mark.parametrize(
    "bad",
    [
        {
            "dem": jnp.zeros((2,)),
            "layover_shadow": jnp.zeros((2,), dtype=jnp.int32),
            "mask": jnp.ones((2,), dtype=bool),
        },
        {"geometry": _geometry(2)},
    ],
)
def test_static_layers_shape_checks(bad):
    """Every per-pixel layer must have nx*ny entries."""
    with pytest.raises(ValueError, match="pixel"):
        _static(**bad)


def _raster(**kw):
    args = {
        "values": jnp.zeros((NY, NX)),
        "mask": jnp.ones((NY, NX), dtype=bool),
        "grid": GRID,
        "provenance": PROV,
        "units": "meters",
    }
    args.update(kw)
    return products.RasterLayer(**args)


def test_raster_layer_valid_and_pytree():
    """RasterLayer is (row, col) shaped on the grid and a pytree with static provenance and units."""
    r = _raster()
    leaves, treedef = jax.tree_util.tree_flatten(r)
    assert len(leaves) == 2
    back = jax.tree_util.tree_unflatten(treedef, leaves)
    assert back.units == "meters"
    assert back.provenance == PROV


def test_raster_layer_shape_checks():
    """Values and mask must be (ny, nx) of the grid; mask must be boolean."""
    with pytest.raises(ValueError, match="row, col"):
        _raster(values=jnp.zeros((NX, NY)), mask=jnp.ones((NX, NY), dtype=bool))
    with pytest.raises(ValueError, match="row, col"):
        _raster(values=jnp.zeros((NY, NX + 1)), mask=jnp.ones((NY, NX + 1), dtype=bool))
    with pytest.raises((ValueError, TypeCheckError), match=r"[Mm]ask|Bool"):  # the import hook may fire first
        _raster(mask=jnp.ones((NY, NX), dtype=jnp.float64))


def test_raster_values_accept_numpy_float32():
    """Stored dtype is kept (no silent narrowing or widening in the container)."""
    r = _raster(values=jnp.asarray(np.zeros((NY, NX), dtype=np.float32)))
    assert r.values.dtype == jnp.float32
