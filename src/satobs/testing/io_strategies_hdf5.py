"""Strategies fragment of ``satobs.io.hdf5`` (design phase-02 section 7, P02-C04): ``io_provenances``, ``io_stacks``.

``testing.strategies.stacks`` draws ``test-label:`` sources, which ``write_stack`` refuses, so the stack here comes from
``strategies.stacks`` (values, mask, epochs, sign) and its provenance is REPLACED by one drawn from SYNTHETIC
(``_prov.synthetic``), MEASURED (``_prov.measured`` with real-looking basenames and sha256 digests) or their
``Provenance.combine`` mix. Values get dtype (float32 or float64, epochs independently), optional coherence, NaN under
the mask, a signed zero and a drawn reference point. Synthetic data only. Draw shapes use ``st.sampled_from``.
"""

# pyright: reportUnknownMemberType=false
# why: partially Unknown jax.numpy signatures (docs/decisions/tooling.md)
from __future__ import annotations

import dataclasses
from typing import Any

import jax.numpy as jnp
import numpy as np
from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from satobs.core import units
from satobs.core.interfaces import DisplacementStack, Provenance
from satobs.io import _prov
from satobs.testing import scenes, strategies

__all__ = ["io_provenances", "io_stacks"]

_TEXT = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"), min_size=1, max_size=8
)
_NAME = st.text("abcdefgh._-", min_size=1, max_size=8)
_HEX = st.text("0123456789abcdef", min_size=64, max_size=64)


@st.composite
@strategies.keep_random
def _synthetic(draw: Any) -> Provenance:
    return _prov.synthetic(f"{_prov.MARKER_PREFIX}{draw(_TEXT)}")


@st.composite
@strategies.keep_random
def _measured(draw: Any) -> Provenance:
    n = draw(st.sampled_from([0, 1, 3]))
    days = draw(st.lists(st.integers(0, 30000), min_size=n, max_size=n))
    files = draw(st.lists(st.tuples(_NAME, _HEX), min_size=1, max_size=2))
    return _prov.measured(draw(_TEXT), draw(_TEXT), [units.days_to_iso(float(d)) for d in days], files)


@st.composite
@strategies.keep_random
def io_provenances(draw: Any) -> Provenance:
    """SYNTHETIC, MEASURED or a mixed provenance, all with sources ``write_stack`` accepts (unicode allowed)."""
    kind = draw(st.sampled_from(["synthetic", "measured", "mixed"]))
    if kind == "synthetic":
        return draw(_synthetic())
    if kind == "measured":
        return draw(_measured())
    return Provenance.combine(draw(_synthetic()), draw(_measured()))


@st.composite
@strategies.keep_random
def io_stacks(draw: Any) -> DisplacementStack:
    """Displacement stacks writable by ``write_stack``: drawn dtype, optional coherence, NaN under the mask."""
    base = draw(strategies.stacks())
    vdt = np.dtype(draw(st.sampled_from(["float32", "float64"])))
    edt = np.dtype(draw(st.sampled_from(["float32", "float64"])))
    mask = np.asarray(base.spec.mask)
    values = np.asarray(base.values).astype(vdt)
    if draw(st.booleans()):
        values = np.where(mask, values, np.asarray(np.nan, dtype=vdt))
    if draw(st.booleans()):
        values[0, 0] = -vdt.type(0.0)
    coherence = None
    if draw(st.booleans()):
        coherence = np.clip(np.abs(values) / 10.0, 0.0, 1.0).astype(vdt)
    n_pix, n_ep = mask.shape[1], mask.shape[0]
    ref_pixel = draw(st.sampled_from([-1, 0, n_pix - 1]))
    ref_epoch = draw(st.sampled_from([-1, 0, n_ep - 1]))
    spec = dataclasses.replace(
        base.spec,
        epochs=jnp.asarray(np.asarray(base.spec.epochs).astype(edt)),
        reference_pixel=ref_pixel,
        reference_epoch=ref_epoch,
    )
    stack = DisplacementStack(
        values=jnp.asarray(values),
        spec=spec,
        provenance=base.provenance,
        coherence=None if coherence is None else jnp.asarray(coherence),
    )
    return scenes.relabel_provenance(stack, draw(io_provenances()))


def subjects() -> SearchStrategy[DisplacementStack]:
    """Round-trip subjects for the conductor's ``io.read_stack`` wiring (``provenance_propagation``)."""
    return io_stacks()
