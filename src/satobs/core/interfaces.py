"""Abstract interfaces and frozen data classes for sat-obs (KICKOFF Appendix D1).

Concrete classes are final and never override a concrete method. Conventions: displacement in metres, phase in
radians, angles in radians, east-north-up order, every line-of-sight quantity states its sign convention, reference
point and reference date.

AD modes and non-smooth points are declared in ``ModelMetadata``. Provenance behaviour: every ``DisplacementStack``
carries a ``Provenance``; transforms propagate it (``Provenance.combine``). Included and excluded error terms are
reported by likelihoods and products. Known limitations: Phase 0 defines the interfaces only.
"""

from __future__ import annotations

import abc
import enum
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

__all__ = [
    "LOS_SIGNS",
    "ADMode",
    "AbstractAssetProduct",
    "AbstractChangeDetector",
    "AbstractCovarianceOperator",
    "AbstractForwardModel",
    "AbstractGeometry",
    "AbstractInversion",
    "AbstractLikelihood",
    "AbstractObservationOperator",
    "AbstractTimeSeriesModel",
    "Asset",
    "AssetAssessment",
    "ChangeMap",
    "DisplacementStack",
    "GNSSSeries",
    "ModelMetadata",
    "Posterior",
    "Provenance",
    "ProvenanceTag",
    "StackSpec",
]

ADMode = str  # "jvp" | "vjp" | "hvp"

LOS_SIGNS: tuple[str, ...] = ("toward_satellite", "away_from_satellite")


class ProvenanceTag(enum.Enum):
    """Origin of an observation. Synthetic data is never reported as measured (non-negotiable 5)."""

    MEASURED = "MEASURED"
    MEASURED_REPROCESSED = "MEASURED_REPROCESSED"
    SYNTHETIC = "SYNTHETIC"


class Provenance(eqx.Module):
    """Provenance of an observation set: tag(s), product name(s) and version(s), acquisition dates.

    Parameters
    ----------
    tags : tuple of ProvenanceTag
        Distinct tags present (more than one means a mixed stack, reported as such).
    products : tuple of str
        Product names.
    versions : tuple of str
        Product versions, aligned with ``products``.
    dates : tuple of str
        ISO-8601 acquisition dates (UTC).
    source : str
        ``"analytic:<name>"``, ``"generated:<config_hash>"``, ``"forward:<key>"`` (a noise-free forward-model
        prediction, ``<key>`` the ``ModelMetadata.key``) or a product file identifier.
    """

    tags: tuple[ProvenanceTag, ...] = eqx.field(static=True)
    products: tuple[str, ...] = eqx.field(static=True)
    versions: tuple[str, ...] = eqx.field(static=True)
    dates: tuple[str, ...] = eqx.field(static=True)
    source: str = eqx.field(static=True, default="")

    @staticmethod
    def synthetic(source: str) -> Provenance:
        """Return SYNTHETIC provenance with no products, versions or dates and the given ``source`` (design CP7)."""
        return Provenance(tags=(ProvenanceTag.SYNTHETIC,), products=(), versions=(), dates=(), source=source)

    @property
    def is_mixed(self) -> bool:
        """Whether more than one provenance tag is present."""
        return len(set(self.tags)) > 1

    @staticmethod
    def combine(*items: Provenance) -> Provenance:
        """Union of tags, products, versions and dates in first-seen order; a mix stays visible in ``tags``."""

        def uniq(seq: list[Any]) -> tuple[Any, ...]:
            return tuple(dict.fromkeys(seq))

        return Provenance(
            tags=uniq([t for p in items for t in p.tags]),
            products=uniq([x for p in items for x in p.products]),
            versions=uniq([x for p in items for x in p.versions]),
            dates=uniq([x for p in items for x in p.dates]),
            source="; ".join(p.source for p in items if p.source),
        )


class ModelMetadata(eqx.Module):
    """Declarative metadata for every registered model (key, references, AD modes, non-smooth points, ...)."""

    key: str = eqx.field(static=True)
    name: str = eqx.field(static=True)
    references: tuple[str, ...] = eqx.field(static=True)
    ad_modes: tuple[str, ...] = eqx.field(static=True)
    non_smooth: tuple[str, ...] = eqx.field(static=True)
    invariants: tuple[str, ...] = eqx.field(static=True)
    validity: dict[str, tuple[float, float]] = eqx.field(static=True)
    conventions: dict[str, str] = eqx.field(static=True)
    gpl_oracles: tuple[str, ...] = eqx.field(static=True, default=())
    oracles: tuple[str, ...] = eqx.field(static=True, default=())


class StackSpec(eqx.Module):
    """Pixel coordinates, epochs, mask, sign convention and reference definition."""

    pixels: Float[Array, "pixel 2"]
    epochs: Float[Array, " epoch"]
    mask: Array
    los_sign: str = eqx.field(static=True)  # "toward_satellite" | "away_from_satellite"
    reference_pixel: int = eqx.field(static=True)
    reference_epoch: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate static configuration and shapes (shapes are static, so this is safe under tracing)."""
        if self.los_sign not in LOS_SIGNS:
            raise ValueError(f"StackSpec.los_sign={self.los_sign!r}; expected one of {LOS_SIGNS}")
        if jnp.ndim(self.pixels) != 2 or jnp.shape(self.pixels)[1] != 2:
            raise ValueError(f"StackSpec.pixels shape {jnp.shape(self.pixels)}; expected (pixel, 2)")
        if jnp.ndim(self.epochs) != 1:
            raise ValueError(f"StackSpec.epochs shape {jnp.shape(self.epochs)}; expected (epoch,)")
        n_pix, n_ep = jnp.shape(self.pixels)[0], jnp.shape(self.epochs)[0]
        if jnp.shape(self.mask) != (n_ep, n_pix):
            raise ValueError(f"StackSpec.mask shape {jnp.shape(self.mask)}; expected {(n_ep, n_pix)}")
        if not -1 <= self.reference_pixel < n_pix:
            raise ValueError(f"StackSpec.reference_pixel={self.reference_pixel}; expected -1 or [0, {n_pix})")
        if not -1 <= self.reference_epoch < n_ep:
            raise ValueError(f"StackSpec.reference_epoch={self.reference_epoch}; expected -1 or [0, {n_ep})")


class DisplacementStack(eqx.Module):
    """Line-of-sight displacement (metres) with its spec, optional coherence and provenance."""

    values: Float[Array, "epoch pixel"]
    spec: StackSpec
    provenance: Provenance = eqx.field(static=True)
    coherence: Float[Array, "epoch pixel"] | None = None

    def __check_init__(self) -> None:
        """Validate that values and coherence match the mask shape."""
        want = jnp.shape(self.spec.mask)
        if jnp.shape(self.values) != want:
            raise ValueError(f"DisplacementStack.values shape {jnp.shape(self.values)}; expected {want}")
        if self.coherence is not None and jnp.shape(self.coherence) != want:
            raise ValueError(f"DisplacementStack.coherence shape {jnp.shape(self.coherence)}; expected {want}")


class GNSSSeries(eqx.Module):
    """GNSS position time series in east-north-up metres with covariance."""

    times: Float[Array, " epoch"]
    enu: Float[Array, "epoch 3"]
    cov: Float[Array, "epoch 3 3"]
    provenance: Provenance = eqx.field(static=True)


class Posterior(eqx.Module):
    """Posterior summary: mean, covariance, included error terms, provenance and calibration level."""

    mean: Float[Array, " param"]
    cov: Float[Array, "param param"]
    included_error_terms: tuple[str, ...] = eqx.field(static=True)
    provenance: Provenance = eqx.field(static=True)
    calibration_level: str = eqx.field(static=True, default="none")  # gates.md rule 7: a | b | c | none

    def interval(self, level: float) -> tuple[Array, Array]:
        """Central Gaussian interval at ``level`` per parameter."""
        z = jax.scipy.stats.norm.ppf(0.5 + level / 2)
        sd = jnp.sqrt(jnp.diag(self.cov))
        return self.mean - z * sd, self.mean + z * sd


class ChangeMap(eqx.Module):
    """Change score per pixel with its calibrated false-alarm rate."""

    score: Float[Array, " pixel"]
    false_alarm_rate: float = eqx.field(static=True)
    provenance: Provenance = eqx.field(static=True)


class Asset(eqx.Module):
    """An asset: identifier, footprint polygon (east-north metres) and optional geomcap geometry reference."""

    identifier: str = eqx.field(static=True)
    footprint: Float[Array, "vertex 2"]
    geometry_ref: str | None = eqx.field(static=True, default=None)


class AssetAssessment(eqx.Module):
    """Per-asset estimate with interval, exceedance probabilities, error terms, provenance and calibration level.

    A screening statement only; it never states that a structure is safe to occupy.
    """

    estimate: Float[Array, " quantity"]
    interval: Float[Array, "quantity 2"]
    exceedance: Float[Array, " quantity"]
    included_error_terms: tuple[str, ...] = eqx.field(static=True)
    provenance: Provenance = eqx.field(static=True)
    calibration_level: str = eqx.field(static=True)


class AbstractGeometry(eqx.Module):
    """Radar geometry."""

    metadata: eqx.AbstractVar[ModelMetadata]

    @abc.abstractmethod
    def los(self, pixels: Float[Array, "pixel 2"]) -> Float[Array, "pixel 3"]:
        """Return unit line-of-sight vectors in east-north-up; the sign convention is stated in the metadata."""


class AbstractForwardModel(eqx.Module):
    """Ground or structure model to displacement."""

    metadata: eqx.AbstractVar[ModelMetadata]

    @abc.abstractmethod
    def displacement(
        self, params: Float[Array, " param"], points: Float[Array, "point 3"], times: Float[Array, " time"]
    ) -> Float[Array, "time point 3"]:
        """East-north-up displacement in metres."""


class AbstractObservationOperator(eqx.Module):
    """Forward model, projection, referencing and downsampling in the product's own convention."""

    metadata: eqx.AbstractVar[ModelMetadata]

    @abc.abstractmethod
    def predict(self, params: Float[Array, " param"], stack_spec: StackSpec) -> Float[Array, "epoch pixel"]:
        """Predicted line-of-sight displacement (metres)."""


class AbstractCovarianceOperator(eqx.Module):
    """Covariance as a linear operator; never independent pixels unless a diagonal one was requested by name."""

    metadata: eqx.AbstractVar[ModelMetadata]

    @abc.abstractmethod
    def matvec(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        """Apply the covariance."""

    @abc.abstractmethod
    def solve(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        """Apply the inverse covariance."""

    @abc.abstractmethod
    def logdet(self) -> Float[Array, ""]:
        """Log-determinant."""

    @abc.abstractmethod
    def sample(self, key: PRNGKeyArray) -> Float[Array, " n"]:
        """Draw one realization."""

    @abc.abstractmethod
    def dense(self) -> Float[Array, "n n"]:
        """Dense matrix (size-limited)."""

    @abc.abstractmethod
    def transform(self, linear_map: Float[Array, "m n"]) -> AbstractCovarianceOperator:
        """Covariance of ``linear_map @ x`` (referencing, masking, downsampling)."""


class AbstractTimeSeriesModel(eqx.Module):
    """Temporal model with named parameters."""

    metadata: eqx.AbstractVar[ModelMetadata]
    names: eqx.AbstractVar[tuple[str, ...]]

    @abc.abstractmethod
    def design(self, times: Float[Array, " epoch"]) -> Float[Array, "epoch param"]:
        """Design matrix."""


class AbstractLikelihood(eqx.Module):
    """Built from an observation operator and a covariance operator."""

    metadata: eqx.AbstractVar[ModelMetadata]

    @abc.abstractmethod
    def log_prob(self, params: Float[Array, " param"], stack: DisplacementStack) -> Float[Array, ""]:
        """Log likelihood."""

    @property
    @abc.abstractmethod
    def included_error_terms(self) -> tuple[str, ...]:
        """Names of the error terms the noise model includes."""


class AbstractInversion(eqx.Module):
    """Inference algorithm."""

    metadata: eqx.AbstractVar[ModelMetadata]

    @abc.abstractmethod
    def fit(self, likelihood: AbstractLikelihood, prior: Callable[..., Any], key: PRNGKeyArray) -> Posterior:
        """Fit and return a posterior with intervals and diagnostics."""


class AbstractChangeDetector(eqx.Module):
    """Coherence-change detector with a calibrated false-alarm rate."""

    metadata: eqx.AbstractVar[ModelMetadata]

    @abc.abstractmethod
    def score(self, pre: DisplacementStack, post: DisplacementStack) -> ChangeMap:
        """Change map."""


class AbstractAssetProduct(eqx.Module):
    """Per-asset product built from a posterior or stack and asset geometry."""

    metadata: eqx.AbstractVar[ModelMetadata]

    @abc.abstractmethod
    def evaluate(self, source: Posterior | DisplacementStack, asset: Asset) -> AssetAssessment:
        """Assess one asset."""
