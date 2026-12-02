"""Analytic and generated test scenes, all tagged SYNTHETIC (KICKOFF Appendix C9; from Phase 01).

This module and ``core.interfaces`` (``Provenance.combine``) are the only library places that construct
``Provenance`` besides the ``io`` readers (design phase-01 section 0).
"""

# pyright: reportUnknownMemberType=false
# why: partially Unknown jax.numpy signatures (docs/decisions/tooling.md)
import dataclasses
import math
from typing import Any, NamedTuple

import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from satobs.core.interfaces import Provenance, ProvenanceTag
from satobs.geometry import conventions
from satobs.obs.stack import EnuStack

__all__ = ["Scene", "planar_tilt", "relabel_provenance", "synthetic_provenance", "tagged_provenance", "uniform_uplift"]

TEST_LABEL_PREFIX = "test-label:"


def tagged_provenance(
    tag: ProvenanceTag = ProvenanceTag.SYNTHETIC,
    products: tuple[str, ...] = (),
    versions: tuple[str, ...] = (),
    dates: tuple[str, ...] = (),
) -> Provenance:
    """Return a test-only label provenance whose source is ``"test-label:<tag>"`` (never written to artifacts)."""
    return Provenance(
        tags=(tag,),
        products=tuple(products),
        versions=tuple(versions),
        dates=tuple(dates),
        source=f"{TEST_LABEL_PREFIX}{tag.value}",
    )


SOURCE_KINDS: tuple[str, ...] = ("analytic", "generated")


def synthetic_provenance(config: str, kind: str = "analytic") -> Provenance:
    """Return SYNTHETIC provenance with source ``analytic:<config>`` or ``generated:<config>`` (design section 6)."""
    if kind not in SOURCE_KINDS:
        raise ValueError(f"kind={kind!r}; expected one of {SOURCE_KINDS}")
    return Provenance(tags=(ProvenanceTag.SYNTHETIC,), products=(), versions=(), dates=(), source=f"{kind}:{config}")


def relabel_provenance(obj: Any, provenance: Provenance) -> Any:
    """Return ``obj`` with its ``provenance`` field replaced; for tests that need a deliberately wrong label.

    This module is one of the sanctioned Provenance construction sites (non-negotiable 5), so the rewrite lives here.
    """
    return dataclasses.replace(obj, provenance=provenance)


class Scene(NamedTuple):
    """An ENU stack and its exact line-of-sight values for a stated geometry and sign convention."""

    enu: EnuStack
    los: Float[Array, "epoch pixel"]
    los_sign: str
    incidence: float
    heading: float
    look_side: str


def _scene(
    name: str,
    pixels: Float[Array, "pixel 2"],
    epochs: Float[Array, " epoch"],
    mask: Bool[Array, "epoch pixel"],
    up: Float[Array, "epoch pixel"],
    incidence: float,
    heading: float,
    look_side: str,
    los_sign: str,
) -> Scene:
    """Pure vertical motion ``up``: exact LOS is sigma cos(theta) up, with cos(theta) = g_u (D1, D2), 0 where masked."""
    zeros = jnp.zeros_like(up)
    values = jnp.stack([zeros, zeros, up], axis=-1)
    sigma = conventions.los_sign_factor(los_sign)
    los = jnp.where(mask, sigma * math.cos(incidence) * up, 0.0)
    enu = EnuStack(
        values=values,
        pixels=pixels,
        epochs=epochs,
        mask=mask,
        reference_pixel=-1,
        reference_epoch=-1,
        provenance=synthetic_provenance(name),
    )
    return Scene(enu, los, los_sign, incidence, heading, look_side)


def uniform_uplift(
    pixels: Float[Array, "pixel 2"],
    epochs: Float[Array, " epoch"],
    mask: Bool[Array, "epoch pixel"],
    *,
    rate: float,
    incidence: float,
    heading: float,
    look_side: str,
    los_sign: str,
) -> Scene:
    """Uniform uplift u(e, p) = rate (epochs[e] - epochs[0]); exact LOS sigma cos(theta) u (analytic:uniform_uplift)."""
    up = rate * (epochs - epochs[0])[:, None] * jnp.ones((1, pixels.shape[0]), dtype=pixels.dtype)
    return _scene("uniform_uplift", pixels, epochs, mask, up, incidence, heading, look_side, los_sign)


def planar_tilt(
    pixels: Float[Array, "pixel 2"],
    epochs: Float[Array, " epoch"],
    mask: Bool[Array, "epoch pixel"],
    *,
    slope: tuple[float, float],
    incidence: float,
    heading: float,
    look_side: str,
    los_sign: str,
) -> Scene:
    """Planar tilt u(e, p) = (slope_x x_p + slope_y y_p) (epochs[e] - epochs[0]); exact LOS sigma cos(theta) u."""
    plane = slope[0] * pixels[:, 0] + slope[1] * pixels[:, 1]
    up = (epochs - epochs[0])[:, None] * plane[None, :]
    return _scene("planar_tilt", pixels, epochs, mask, up, incidence, heading, look_side, los_sign)
