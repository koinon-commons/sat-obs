"""Unit tests for satobs.forward.project and satobs.forward.observation (design phase-03 2.7, 2.8; table name).

Laws checked: ``enu_field`` evaluation, per-epoch mask handling and provenance; ``project_enu`` equals the Phase 01
projection; ``check_spec_finite``; the operator's field order (positional and keyword construction), derived metadata,
sign authority, ``output_spec`` consistency with ``predict_stack``, registry entries; the three fixture checkers pass on
a drawn subject and fail on planted faults.
"""

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from satobs.core.interfaces import AbstractForwardModel, ModelMetadata, ProvenanceTag, StackSpec
from satobs.forward.footprint import Footprint
from satobs.forward.history import ConstantHistory
from satobs.forward.observation import (
    MASKED_PIXELS,
    OPERATOR_KEY,
    SurfaceObservationOperator,
    operator_metadata,
    registry_entries,
)
from satobs.forward.project import check_spec_finite, enu_field, project_enu
from satobs.forward.rigid_body import RigidFootprint
from satobs.geometry.enu import LosProjection
from satobs.geometry.los import ConstantGeometry
from satobs.obs.downsample import BlockMean
from satobs.registry.entry import ModelEntry
from satobs.testing.forward_fixtures import operator as fo
from satobs.testing.forward_fixtures import rigid as fr
from satobs.testing.scenes import tagged_provenance
from satobs.testing.strategies import Subject
from satobs.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

F64 = "float64"
_FP = Footprint.from_polygon(jnp.asarray([[-1.0, -1.0], [9.0, -1.0], [9.0, 9.0], [-1.0, 9.0]]), 4)
_MODEL = RigidFootprint(jnp.zeros(3), _FP, ConstantHistory())
_GEOM = ConstantGeometry(jnp.asarray(0.6), jnp.asarray(0.3), "right")
_PX = jnp.asarray([[1.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 2.0]])
_PARAMS = jnp.asarray([0.1, -0.2, 0.3, 0.001, 0.002, -0.001])
_PRED = eqx.filter_jit(lambda op, p, spec: op.predict(p, spec))


def _spec(mask=None, **kw):
    return fo.build_spec(_PX, [0.0, 1.0, 2.0], mask, los_sign=kw.pop("los_sign", "toward_satellite"), **kw)


def test_enu_field_matches_model_and_copies_spec_fields():
    """enu_field is the model displacement at (pixel, 0) with the mask and references of the spec, SYNTHETIC."""
    spec = _spec(reference_pixel=2, reference_epoch=1)
    field = enu_field(_MODEL, _PARAMS, spec)
    pts = jnp.concatenate([_PX, jnp.zeros((4, 1))], axis=1)
    assert_array_roundoff(
        field.values, _MODEL.displacement(_PARAMS, pts, spec.epochs), n_ops=8, dtype=F64, label="enu_field"
    )
    assert (field.reference_pixel, field.reference_epoch) == (2, 1)
    assert field.provenance.tags == (ProvenanceTag.SYNTHETIC,)
    assert field.provenance.source == "forward:forward.rigid_body"


def test_enu_field_masked_entries_are_exactly_zero_and_substitute_is_first_valid():
    """Masked entries are 0; a pixel masked in every epoch is evaluated at the first valid pixel's coordinates."""
    mask = jnp.asarray([[False, True, True, True], [False, False, True, True], [False, True, True, False]])

    field = enu_field(_MODEL, _PARAMS, _spec(mask))
    assert np.array_equal(np.asarray(field.values)[~np.asarray(mask)], np.zeros((int((~mask).sum()), 3)))
    # pixel 0 is masked in all epochs: the model sees pixel 1's coordinates there (index of the first valid pixel)
    seen = {}

    class _Spy(AbstractForwardModel):
        metadata: ClassVar[ModelMetadata] = _MODEL.metadata  # pyright: ignore[reportIncompatibleVariableOverride]

        def displacement(self, params, points, times):
            seen["points"] = points
            return jnp.zeros((times.shape[0], points.shape[0], 3))

    enu_field(_Spy(), _PARAMS, _spec(mask))
    assert np.array_equal(np.asarray(seen["points"])[0, :2], np.asarray(_PX)[1])
    assert np.array_equal(np.asarray(seen["points"])[2:, :2], np.asarray(_PX)[2:])


def test_enu_field_param_provenance_shows_a_mix():
    """With MEASURED parameter provenance the field provenance is mixed, never MEASURED alone."""
    field = enu_field(_MODEL, _PARAMS, _spec(), param_provenance=tagged_provenance(ProvenanceTag.MEASURED))
    assert field.provenance.is_mixed
    assert set(field.provenance.tags) == {ProvenanceTag.SYNTHETIC, ProvenanceTag.MEASURED}


@pytest.mark.parametrize("sign", ["toward_satellite", "away_from_satellite"])
def test_project_enu_is_the_phase01_projection(sign):
    """project_enu returns exactly LosProjection(geometry, sign)(field)."""
    field = enu_field(_MODEL, _PARAMS, _spec(los_sign=sign))
    a, b = project_enu(field, _GEOM, sign), LosProjection(_GEOM, sign)(field)
    assert np.array_equal(np.asarray(a.values), np.asarray(b.values))
    assert a.spec.los_sign == sign and a.provenance == field.provenance


def test_check_spec_finite_rejects_nonfinite_pixels_and_epochs():
    """Non-finite pixel coordinates or epochs raise; finite ones pass; traced arrays are skipped."""
    check_spec_finite(_spec())
    bad_px = StackSpec(_PX.at[1, 0].set(jnp.nan), jnp.arange(3.0), jnp.ones((3, 4), bool), "toward_satellite", -1, -1)
    with pytest.raises(ValueError, match="pixels"):
        check_spec_finite(bad_px)
    bad_ep = StackSpec(_PX, jnp.asarray([0.0, jnp.inf, 2.0]), jnp.ones((3, 4), bool), "toward_satellite", -1, -1)
    with pytest.raises(ValueError, match="epochs"):
        check_spec_finite(bad_ep)
    jax.jit(lambda s: (check_spec_finite(s), s.pixels)[1])(bad_px)  # traced: documented contract, no raise


def test_operator_fields_positional_and_keyword():
    """Construction works positionally and by keyword (no defaulted field precedes a required one)."""
    a = SurfaceObservationOperator(_MODEL, _GEOM, fo.CRS)
    b = SurfaceObservationOperator(model=_MODEL, geometry=_GEOM, crs=fo.CRS, los_sign=None, downsample=None)
    c = SurfaceObservationOperator(_MODEL, _GEOM, fo.CRS, "toward_satellite", None)
    assert a.los_sign is None and b.downsample is None and c.los_sign == "toward_satellite"
    with pytest.raises(ValueError, match="los_sign"):
        SurfaceObservationOperator(_MODEL, _GEOM, fo.CRS, los_sign="sideways")


def test_operator_metadata_derives_from_model():
    """Operator ad_modes and non_smooth are the model's plus the masked-pixel string; key and invariants as designed."""
    meta = SurfaceObservationOperator(_MODEL, _GEOM, fo.CRS).metadata
    assert meta.key == OPERATOR_KEY
    assert meta.ad_modes == _MODEL.metadata.ad_modes
    assert meta.non_smooth == (*_MODEL.metadata.non_smooth, MASKED_PIXELS)
    assert set(meta.invariants) == {"projection_linearity", "reference_invariance", "provenance_propagation"}
    for key in ("param_order", "strength_params", "depth_sign", "error_terms", "los_sign", "reference_point"):
        assert key in meta.conventions
    assert meta.conventions["strength_params"] == _MODEL.metadata.conventions["strength_params"]
    generic = operator_metadata(None)
    assert generic.key == OPERATOR_KEY and generic.non_smooth == (MASKED_PIXELS,)


def test_registry_entries_kind_and_target():
    """registry_entries returns observation_operator entries targeting the operator class."""
    (entry,) = registry_entries()
    assert isinstance(entry, ModelEntry) and entry.kind == "observation_operator"
    assert entry.target is SurfaceObservationOperator and entry.metadata.key == OPERATOR_KEY
    (per_model,) = registry_entries([RigidFootprint])
    assert per_model.metadata.non_smooth == (*RigidFootprint.metadata.non_smooth, MASKED_PIXELS)


def test_output_spec_matches_predict_stack_spec():
    """output_spec equals the spec of predict_stack (pixels, mask, reference after referencing and downsampling)."""
    grid = fo.grid_from_points(np.asarray(_PX))
    mask = jnp.ones((3, fo.NX * fo.NY), bool).at[1, 3].set(False)
    spec = fo.build_spec(grid.centres(), [0.0, 1.0, 2.0], mask, los_sign="away_from_satellite", reference_pixel=5)
    op = SurfaceObservationOperator(_MODEL, _GEOM, fo.CRS, downsample=BlockMean(grid, (2, 2)))
    stack = op.predict_stack(_PARAMS, spec)
    out = op.output_spec(spec)
    assert np.array_equal(np.asarray(out.mask), np.asarray(stack.spec.mask))
    assert np.array_equal(np.asarray(out.pixels), np.asarray(stack.spec.pixels))
    assert (out.reference_pixel, out.reference_epoch, out.los_sign) == (
        stack.spec.reference_pixel,
        stack.spec.reference_epoch,
        stack.spec.los_sign,
    )
    assert_array_roundoff(_PRED(op, _PARAMS, spec), stack.values, n_ops=64, dtype=F64, label="jit vs eager predict")
    assert stack.values.shape == (3, (fo.NX // 2) * (fo.NY // 2))


def test_fixture_exports_and_scene_validation():
    """FIXTURE is complete; operator_scene rejects an unknown kind; the entry factory builds the generic entry."""
    assert fo.FIXTURE.entry_factory().metadata.key == OPERATOR_KEY
    assert "projection_linearity" in fo.FIXTURE.invariant_checks and MASKED_PIXELS in fo.FIXTURE.non_smooth_predicates
    assert fo.FIXTURE.ad_margin(MASKED_PIXELS, 2) == 0.0
    grid = fo.grid_from_points(np.asarray(_PX))
    with pytest.raises(ValueError, match="kind"):
        fo.operator_scene(
            grid.centres(),
            jnp.asarray([0.0, 1.0]),
            jnp.ones((2, fo.NX * fo.NY), bool),
            kind="bogus",
            rate=0.0,
            slope=(0.0, 0.0),
            incidence=0.5,
            heading=0.1,
            look_side="right",
            los_sign="toward_satellite",
            footprint=_FP,
        )
    with pytest.raises(ValueError, match="no checker"):
        fo.check_reference_invariance_operator(
            Subject(fr.entry_factory(), _MODEL, {"spec": _spec()}, None)  # wrong key: rigid entry
        )


def _subject(spec: StackSpec) -> Subject:
    op = SurfaceObservationOperator(_MODEL, _GEOM, fo.CRS)
    inputs = {
        "params": _PARAMS,
        "params2": _PARAMS * 0.5,
        "spec": spec,
        "points": jnp.concatenate([_PX, jnp.zeros((4, 1))], axis=1),
        "a": 0.7,
        "b": -0.3,
    }
    return Subject(fo.entry_factory(), op, inputs, None)


@pytest.mark.parametrize("checker", sorted(fo.FIXTURE.invariant_checks))
def test_checkers_pass_on_a_valid_subject(checker):
    """Each operator invariant checker passes on a hand-built rigid-body subject with references set."""
    spec = _spec(reference_pixel=1, reference_epoch=1)
    out = fo.FIXTURE.invariant_checks[checker](_subject(spec))
    assert out["max_defect"] >= 0.0


class _WrongRow:
    """Planted fault: subtracts the reference of the next pixel instead of the stated one."""

    def __init__(self, real):
        self.real = real
        self.model = real.model
        self.geometry = real.geometry
        self.crs = real.crs
        self.metadata = real.metadata

    def predict(self, params, spec):
        base = self.real.predict(params, fo._respec(spec, reference_pixel=-1, reference_epoch=-1))
        if spec.reference_pixel >= 0:
            q = (spec.reference_pixel + 1) % base.shape[1]
            base = base - base[:, q : q + 1]
        return base


def test_reference_invariance_checker_fails_on_planted_wrong_row():
    """A predict that subtracts the wrong pixel violates the exactly-zero reference column and is caught."""
    spec = _spec(reference_pixel=1)
    subject = _subject(spec)
    bad = Subject(subject.entry, _WrongRow(subject.instance_or_fn), subject.inputs, None)
    with pytest.raises(AssertionError, match="reference pixel column"):
        fo.check_reference_invariance_operator(bad)
