"""Surface observation operator: forward model, LOS projection, referencing, downsampling (design phase-03 2.8).

Discretization: none; composition of closed forms and Phase 01 linear maps. AD modes and non-smooth points: those of the
wrapped model, plus the operator's own ``"masked pixels: values and gradients exactly 0"`` (listed for the tests, not a
non-smooth point of the declared map). Claimed invariants: projection_linearity, reference_invariance,
provenance_propagation. Known limitations: ``StackSpec`` carries no CRS, so ``crs`` is an operator field (a geographic
CRS raises); after downsampling the reference pixel value is not zero in general (Phase 01 D6), callers re-apply
``ReferencePoint`` on ``output_spec``.

Notes
-----
``predict`` applies, in this fixed order (the contract of P03-C05): (1) ``enu_field``; (2) ``project_enu`` with
``stack_spec.los_sign``; (3) ``ReferencePoint(spec.reference_pixel)`` if ``reference_pixel >= 0``; (4)
``ReferenceEpoch(spec.reference_epoch)`` if ``reference_epoch >= 0``; (5) ``downsample`` if given. The result is the
line of sight in metres in the sign ``stack_spec.los_sign``, masked entries exactly 0 (Phase 01 D4'' and D6 apply
unchanged).

Sign authority: ``StackSpec.los_sign`` is the only authority. The operator field ``los_sign`` is ``None`` (the spec's
sign is used) or a string that must equal the spec's; any mismatch raises ``ValueError`` naming both values before any
computation, in ``predict``, ``predict_stack`` and ``output_spec``.

Provenance: SYNTHETIC with ``source="forward:<model key>"``; ``param_provenance`` (for example a MEASURED posterior)
is combined with it, so the result shows as a mix and is never labelled MEASURED (non-negotiable 5).

``metadata`` is a static field computed in ``__init__`` from the wrapped model (the CP2 property pattern cannot be used:
equinox turns a property override of the abstract variable into an init field). Replacing ``model`` with
``eqx.tree_at`` leaves it stale; rebuild the operator instead.

No error terms included: deterministic prediction, no covariance, no likelihood.
"""

from collections.abc import Iterable
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from satobs.core.interfaces import (
    LOS_SIGNS,
    AbstractForwardModel,
    AbstractGeometry,
    AbstractObservationOperator,
    DisplacementStack,
    ModelMetadata,
    Provenance,
    StackSpec,
)
from satobs.forward.project import check_spec_finite, enu_field, project_enu
from satobs.geometry import conventions
from satobs.geometry.crs import is_geographic
from satobs.obs.reference import ReferenceEpoch, ReferencePoint
from satobs.obs.stack import AbstractStackTransform
from satobs.registry.entry import ModelEntry

__all__ = [
    "MASKED_PIXELS",
    "OPERATOR_KEY",
    "OPERATOR_METADATA",
    "SurfaceObservationOperator",
    "operator_metadata",
    "registry_entries",
]

OPERATOR_KEY = "forward.observation_operator"
MASKED_PIXELS = "masked pixels: values and gradients exactly 0"
_AD = ("jvp", "vjp", "hvp")
_INVARIANTS = ("projection_linearity", "reference_invariance", "provenance_propagation")
_MODEL_KEYS = ("param_order", "strength_params", "depth_sign", "error_terms")
_REFS = ("doi:10.1007/0-306-47633-9", "doi:10.1029/2003GL018827", "doi:10.1029/2004GC000841")


def operator_metadata(model_metadata: ModelMetadata | None = None) -> ModelMetadata:
    """Return the operator metadata for a wrapped model's metadata (``None``: the generic, model-independent one).

    AD modes and non-smooth strings are the model's plus ``MASKED_PIXELS``; the conventions are the Phase 01 nine
    (the operator does project on the LOS) plus the model's parameter conventions.
    """
    conv = conventions.standard_conventions()
    if model_metadata is None:
        conv["param_order"] = "per wrapped model"
        conv["strength_params"] = "per wrapped model"
        conv["depth_sign"] = "positive down"
        conv["error_terms"] = "none: deterministic prediction"
        return ModelMetadata(
            key=OPERATOR_KEY,
            name="Surface observation operator (forward model, LOS projection, referencing, downsampling)",
            references=_REFS,
            ad_modes=_AD,
            non_smooth=(MASKED_PIXELS,),
            invariants=_INVARIANTS,
            validity={},
            conventions=conv,
        )
    for k in _MODEL_KEYS:
        if k in model_metadata.conventions:
            conv[k] = model_metadata.conventions[k]
    return ModelMetadata(
        key=OPERATOR_KEY,
        name=f"Surface observation operator of {model_metadata.key}",
        references=tuple(dict.fromkeys((*_REFS, *model_metadata.references))),
        ad_modes=model_metadata.ad_modes,
        non_smooth=(*model_metadata.non_smooth, MASKED_PIXELS),
        invariants=_INVARIANTS,
        validity=dict(model_metadata.validity),
        conventions=conv,
    )


OPERATOR_METADATA = operator_metadata(None)


@final
class SurfaceObservationOperator(AbstractObservationOperator):
    """Predicted LOS stack of a forward model: ``enu_field``, ``project_enu``, referencing, downsampling.

    Parameters
    ----------
    model : AbstractForwardModel
        Any forward model (displacement in ENU metres at points ``(e, n, 0)`` and epoch days).
    geometry : AbstractGeometry
        Radar geometry, LOS unit vectors ground to satellite.
    crs : str
        Projected metric CRS of ``stack_spec.pixels`` (``"EPSG:<int>"``); a geographic CRS raises ``ValueError``.
    los_sign : str or None
        ``None`` uses ``StackSpec.los_sign``; a string must equal it (the spec is the sole authority).
    downsample : AbstractStackTransform or None
        Applied last, for example ``BlockMean``.
    """

    model: AbstractForwardModel
    geometry: AbstractGeometry
    crs: str = eqx.field(static=True)
    los_sign: str | None = eqx.field(static=True)
    downsample: AbstractStackTransform | None
    metadata: ModelMetadata = eqx.field(static=True)

    def __init__(
        self,
        model: AbstractForwardModel,
        geometry: AbstractGeometry,
        crs: str,
        los_sign: str | None = None,
        downsample: AbstractStackTransform | None = None,
    ) -> None:
        if is_geographic(crs):
            raise ValueError(f"crs={crs!r} is geographic; the operator needs a projected metric CRS (axes east, north)")
        if los_sign is not None and los_sign not in LOS_SIGNS:
            raise ValueError(f"los_sign={los_sign!r}; expected None or one of {LOS_SIGNS}")
        self.model = model
        self.geometry = geometry
        self.crs = crs
        self.los_sign = los_sign
        self.downsample = downsample
        self.metadata = operator_metadata(model.metadata)

    def _check_sign(self, spec: StackSpec) -> None:
        if self.los_sign is not None and self.los_sign != spec.los_sign:
            raise ValueError(
                f"operator los_sign={self.los_sign!r} differs from StackSpec.los_sign={spec.los_sign!r}; "
                "the spec is the sole authority (pass los_sign=None or the equal value)"
            )

    def _compose(
        self, params: Float[Array, " param"], spec: StackSpec, param_provenance: Provenance | None
    ) -> DisplacementStack:
        self._check_sign(spec)
        field = enu_field(self.model, params, spec, param_provenance=param_provenance)
        stack = project_enu(field, self.geometry, spec.los_sign)
        if spec.reference_pixel >= 0:
            stack = ReferencePoint(spec.reference_pixel)(stack)
        if spec.reference_epoch >= 0:
            stack = ReferenceEpoch(spec.reference_epoch)(stack)
        if self.downsample is not None:
            stack = self.downsample(stack)
        return stack

    def predict(self, params: Float[Array, " param"], stack_spec: StackSpec) -> Float[Array, "epoch pixel_out"]:
        """Return the predicted LOS in metres (sign ``stack_spec.los_sign``), referenced and downsampled.

        Masked entries are exactly 0 and have exactly 0 gradient with respect to ``params``.

        Raises
        ------
        ValueError
            If the operator's ``los_sign`` differs from ``stack_spec.los_sign`` (before any computation).
        """
        return self._compose(params, stack_spec, None).values

    def predict_stack(
        self,
        params: Float[Array, " param"],
        stack_spec: StackSpec,
        *,
        param_provenance: Provenance | None = None,
    ) -> DisplacementStack:
        """Return ``predict`` wrapped in a ``DisplacementStack`` on ``output_spec``, provenance SYNTHETIC.

        Included error terms: none (deterministic prediction, no covariance or likelihood). With
        ``param_provenance`` the provenance is the combination, so measured parameters show as a mix.

        Raises
        ------
        ValueError
            On a sign mismatch, non-finite pixels or epochs, or a spec with no valid entry (checked eagerly).
        """
        self._check_sign(stack_spec)
        check_spec_finite(stack_spec)
        try:
            any_valid = bool(np.any(np.asarray(stack_spec.mask)))
        except jax.errors.TracerArrayConversionError:
            any_valid = True  # traced mask: the empty-mask check is a documented eager-only contract
        if not any_valid:
            raise ValueError("StackSpec.mask has no valid entry; nothing to predict")
        return self._compose(params, stack_spec, param_provenance)

    def output_spec(self, stack_spec: StackSpec) -> StackSpec:
        """Return the spec after referencing and downsampling (pixels, mask, reference as ``predict`` produces)."""
        self._check_sign(stack_spec)
        zeros = jnp.zeros(jnp.shape(stack_spec.mask), dtype=jnp.result_type(stack_spec.pixels))
        stack = DisplacementStack(zeros, stack_spec, Provenance.synthetic(f"forward:{self.model.metadata.key}"))
        if stack_spec.reference_pixel >= 0:
            stack = ReferencePoint(stack_spec.reference_pixel)(stack)
        if stack_spec.reference_epoch >= 0:
            stack = ReferenceEpoch(stack_spec.reference_epoch)(stack)
        if self.downsample is not None:
            stack = self.downsample(stack)
        return stack.spec


def registry_entries(models: Iterable[Any] | None = None) -> list[ModelEntry]:
    """Return the registry entries of the operator (kind ``observation_operator``).

    With no argument: one entry with the generic metadata (key ``forward.observation_operator``). With model classes
    (types exposing a ``metadata`` class attribute) the entries carry ``operator_metadata`` of each, same key; the
    caller picks one (the registry needs unique keys).
    """
    metas = [None] if models is None else [m.metadata for m in models]
    return [
        ModelEntry(metadata=operator_metadata(m), kind="observation_operator", target=SurfaceObservationOperator)
        for m in metas
    ]
