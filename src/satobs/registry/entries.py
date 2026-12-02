"""Explicit tuple of registered models (design phase-01 2.13).

Class entries reuse the module-level metadata of the class; function entries declare theirs here.
Conventions strings come from ``satobs.geometry.conventions``; nothing is retyped.
"""

from typing import Any

from satobs.core.interfaces import ModelMetadata
from satobs.geometry import conventions
from satobs.geometry.crs import ecef_to_geodetic, geodetic_to_ecef
from satobs.geometry.enu import LosProjection, ecef_to_enu, enu_rotation, enu_to_ecef
from satobs.geometry.los import ConstantGeometry, PerPixelGeometry, incidence_heading_from_los
from satobs.obs.downsample import BlockMean, Subsample, multilook
from satobs.obs.mask import ApplyMask
from satobs.obs.reference import ReferenceEpoch, ReferencePoint
from satobs.obs.stack import ConcatEpochs, ConvertSign
from satobs.registry.entry import ModelEntry

__all__ = ["ALL"]

_AD = ("jvp", "vjp", "hvp")
_NA = "n/a: pure geometry function, no stack"
_PURE = conventions.standard_conventions(reference_point=_NA, reference_date=_NA)
_HANSSEN = "doi:10.1007/0-306-47633-9"
_LOHMAN = "doi:10.1029/2004GC000841"
_VERMEILLE = "doi:10.1007/s00190-002-0273-6"


def _fn(
    key: str,
    name: str,
    references: tuple[str, ...],
    non_smooth: tuple[str, ...] = (),
    invariants: tuple[str, ...] = (),
) -> ModelMetadata:
    return ModelMetadata(
        key=key,
        name=name,
        references=references,
        ad_modes=_AD,
        non_smooth=non_smooth,
        invariants=invariants,
        validity={},
        conventions=_PURE,
    )


_SIGN_CONVERSION = _fn(
    "geometry.sign_conversion",
    "Line-of-sight sign conversion of values (D4)",
    (_LOHMAN, _HANSSEN),
    invariants=("los_sign_roundtrip",),
)
_LOS_INVERSE = _fn(
    "geometry.los_inverse",
    "Incidence and heading from a LOS unit vector (D3)",
    (_HANSSEN, "doi:10.1029/2003GL018827"),
    non_smooth=(
        "g_u=+1: incidence=0, heading undefined",
        "g_u=-1: arccos endpoint",
        "heading=+-pi: atan2 branch cut (s*g_n=0, -s*g_e<0)",
    ),
)
_GEODETIC_TO_ECEF = _fn("geometry.geodetic_to_ecef", "Geodetic to ECEF (D7)", (_VERMEILLE,))
_ECEF_TO_GEODETIC = _fn(
    "geometry.ecef_to_geodetic",
    "ECEF to geodetic (D8)",
    (_VERMEILLE,),
    non_smooth=(
        "pole: x=y=0, longitude undefined",
        "earth centre: x=y=z=0",
        "lon=+-pi: atan2 branch cut (y=0, x<0)",
    ),
)
_ENU_ROTATION = _fn("geometry.enu_rotation", "ECEF to ENU rotation matrix", (_VERMEILLE,))
_ECEF_TO_ENU = _fn("geometry.ecef_to_enu", "ECEF vectors to local ENU", (_VERMEILLE,))
_ENU_TO_ECEF = _fn("geometry.enu_to_ecef", "Local ENU vectors to ECEF", (_VERMEILLE,))
_MULTILOOK = _fn(
    "obs.multilook",
    "Block-mean multilook of the trailing two axes (D6)",
    (_LOHMAN, "doi:10.1088/0266-5611/14/4/001"),
)


def _cls(cls: Any, kind: str) -> ModelEntry:
    return ModelEntry(metadata=cls.metadata, kind=kind, target=cls)


ALL: tuple[ModelEntry, ...] = (
    _cls(ConstantGeometry, "geometry"),
    _cls(PerPixelGeometry, "geometry"),
    ModelEntry(_SIGN_CONVERSION, "function", conventions.convert_los_sign),
    ModelEntry(_LOS_INVERSE, "function", incidence_heading_from_los),
    ModelEntry(_GEODETIC_TO_ECEF, "function", geodetic_to_ecef),
    ModelEntry(_ECEF_TO_GEODETIC, "function", ecef_to_geodetic),
    ModelEntry(_ENU_ROTATION, "function", enu_rotation),
    ModelEntry(_ECEF_TO_ENU, "function", ecef_to_enu),
    ModelEntry(_ENU_TO_ECEF, "function", enu_to_ecef),
    _cls(LosProjection, "stack_transform"),
    _cls(ConvertSign, "stack_transform"),
    _cls(ReferencePoint, "stack_transform"),
    _cls(ReferenceEpoch, "stack_transform"),
    _cls(ApplyMask, "stack_transform"),
    _cls(BlockMean, "stack_transform"),
    _cls(Subsample, "stack_transform"),
    _cls(ConcatEpochs, "stack_transform"),
    ModelEntry(_MULTILOOK, "function", multilook),
)
