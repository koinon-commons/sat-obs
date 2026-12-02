"""AD tests for the obs.* registry entries (design phase-01 sections 4 and 7, criterion P01-C03).

Synthetic data only; no ``reference()`` calls. Entries are selected from the registry by AD mode and key namespace,
inputs come from ``subjects(entry, ad=True)``, and ``check_grads`` runs at JAX default tolerances with
``eps = FD_STEP[k]`` (Nocedal and Wright 2006, section 8.1). Derivatives are taken with respect to float leaves only;
masks and indices are closed over.
"""

from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import pytest
from hypothesis import given
from hypothesis import strategies as st
from jax.test_util import check_grads

from satobs.core.interfaces import DisplacementStack
from satobs.geometry.enu import LosProjection
from satobs.geometry.grid import RegularGrid
from satobs.geometry.los import ConstantGeometry
from satobs.obs.downsample import BlockMean, Subsample, multilook
from satobs.obs.mask import ApplyMask
from satobs.obs.reference import ReferenceEpoch, ReferencePoint
from satobs.obs.stack import ConcatEpochs, ConvertSign, EnuStack, make_stack_spec
from satobs.registry import select
from satobs.testing import scenes
from satobs.testing.strategies import FD_STEP, subjects, with_values

# (mode, derivative order k, check_grads modes): jvp is forward, vjp and hvp are reverse (design section 7).
MODES = {"jvp": (1, ("fwd",)), "vjp": (1, ("rev",)), "hvp": (2, ("rev",))}
CASES = [(m, e) for m in MODES for e in select(ad_mode=m) if e.metadata.key.startswith("obs.")]
_IDS = [f"{m}-{e.metadata.key}" for m, e in CASES]
OBS_ENTRIES = [e for e in select() if e.metadata.key.startswith("obs.")]
_PROV = scenes.synthetic_provenance("ad-edge")


def _grads(fn: Callable[..., Any], args: tuple[Any, ...], mode: str) -> None:
    k, modes = MODES[mode]
    # check_grads feeds NumPy arrays to its finite differences; convert so the jaxtyping hooks see jax arrays.
    check_grads(lambda *a: fn(*map(jnp.asarray, a)), args, order=k, modes=modes, eps=FD_STEP[k])


@pytest.mark.ad
@pytest.mark.parametrize(("mode", "entry"), CASES, ids=_IDS)
@given(data=st.data())
def test_ad_obs_transforms(mode, entry, data):
    """check_grads (order k, eps = u^(1/(k+2))) of every obs.* entry w.r.t. its float leaves, masks fixed."""
    subject = data.draw(subjects(entry, ad=True))
    assert subject.ad is not None
    fn, args = subject.ad
    _grads(fn, args, mode)


@pytest.mark.unit
def test_ad_obs_cases_cover_every_declared_mode():
    """Every obs.* registry entry appears under each mode it declares (the selection is non-empty and complete)."""
    assert OBS_ENTRIES
    for mode in MODES:
        want = {e.metadata.key for e in OBS_ENTRIES if mode in e.metadata.ad_modes}
        assert want
        assert {e.metadata.key for m, e in CASES if m == mode} == want


# ---- edge cases with masked blocks, masked references and empty masks ------------------------------------------------

NE, NY, NX = 3, 4, 4
NP = NY * NX
_GRID = RegularGrid(x0=0.0, y0=4.0, dx=1.0, dy=-1.0, nx=NX, ny=NY, crs="EPSG:32611")


def _mask() -> Any:
    """Epoch 1 fully masked; pixel 0 masked at epoch 2; the top-left 2x2 block fully masked at every epoch."""
    m = jnp.ones((NE, NY, NX), dtype=bool)
    m = m.at[:, 0:2, 0:2].set(False).at[1].set(False)
    return m.reshape(NE, NP).at[2, 0].set(False)


def _values(shape: tuple[int, ...]) -> Any:
    n = 1
    for s in shape:
        n *= s
    return jnp.sin(1.0 + jnp.arange(n, dtype=float)).reshape(shape)


def _stack(
    mask: Any, ref_pixel: int = -1, ref_epoch: int = -1, ne: int = NE, epochs0: float = 0.0
) -> DisplacementStack:
    epochs = epochs0 + 12.0 * jnp.arange(ne, dtype=float)
    spec = make_stack_spec(
        _GRID.centres(),
        epochs,
        mask[:ne],
        los_sign="toward_satellite",
        reference_pixel=ref_pixel,
        reference_epoch=ref_epoch,
    )
    return DisplacementStack(values=_values((ne, NP)), spec=spec, provenance=_PROV)


def _on_stack(inst: Any, stack: DisplacementStack) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    return (lambda v: inst(with_values(stack, v)).values), (stack.values,)


def _edge_los_projection() -> tuple[Callable[..., Any], tuple[Any, ...]]:
    spec = _stack(_mask()).spec
    enu = EnuStack(
        values=_values((NE, NP, 3)),
        pixels=spec.pixels,
        epochs=spec.epochs,
        mask=spec.mask,
        reference_pixel=-1,
        reference_epoch=-1,
        provenance=_PROV,
    )
    inc, head = jnp.asarray(0.6), jnp.asarray(-2.5)

    def f(v: Any, i: Any, h: Any) -> Any:
        return LosProjection(ConstantGeometry(i, h, "right"), "toward_satellite")(with_values(enu, v)).values

    return f, (enu.values, inc, head)


def _edge_concat() -> tuple[Callable[..., Any], tuple[Any, ...]]:
    a, b = _stack(_mask(), ne=2), _stack(_mask(), ne=2, epochs0=100.0)

    def f(x: Any, y: Any) -> Any:
        return ConcatEpochs()(with_values(a, x), with_values(b, y)).values

    return f, (a.values, b.values)


def _edge_multilook() -> tuple[Callable[..., Any], tuple[Any, ...]]:
    z = _values((2, NY, NX))
    return (lambda x: multilook(x, (2, 2))), (z,)


EDGE_CASES: dict[str, Callable[[], tuple[Callable[..., Any], tuple[Any, ...]]]] = {
    "obs.los_projection": _edge_los_projection,
    "obs.convert_sign": lambda: _on_stack(ConvertSign("away_from_satellite"), _stack(_mask())),
    "obs.reference_point": lambda: _on_stack(ReferencePoint(pixel=0), _stack(_mask())),
    "obs.reference_epoch": lambda: _on_stack(ReferenceEpoch(epoch=1), _stack(_mask())),
    "obs.apply_mask": lambda: _on_stack(ApplyMask(mask=jnp.zeros((NE, NP), dtype=bool)), _stack(_mask())),
    "obs.block_mean": lambda: _on_stack(BlockMean(grid=_GRID, factor=(2, 2)), _stack(_mask())),
    "obs.subsample": lambda: _on_stack(Subsample(indices=(0, 5, 15)), _stack(_mask())),
    "obs.concat_epochs": _edge_concat,
    "obs.multilook": _edge_multilook,
}


@pytest.mark.ad
@pytest.mark.parametrize(("mode", "entry"), CASES, ids=_IDS)
def test_ad_obs_margin_self_test(mode, entry):
    """obs.* entries declare no non-smooth set, and check_grads passes at masked-block, masked-reference edge cases."""
    assert entry.metadata.non_smooth == ()
    fn, args = EDGE_CASES[entry.metadata.key]()
    _grads(fn, args, mode)


@pytest.mark.unit
def test_ad_obs_edge_cases_cover_registry():
    """The edge-case table has exactly the obs.* registry keys (no entry is silently skipped)."""
    assert set(EDGE_CASES) == {e.metadata.key for e in OBS_ENTRIES}
