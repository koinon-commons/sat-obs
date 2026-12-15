"""Unit tests for satobs.testing.invariants: each Phase 01 checker passes on real subjects and fails on a broken one.

Laws: design phase-01 section 5 (unit norm, D2 sign and projection, D4 exact negation, D4' referencing, section 6
provenance). No registry reference key; tolerances come from satobs.testing.tolerances.
"""

import dataclasses
import math

import jax.numpy as jnp
import pytest
from hypothesis import given

from satobs.registry import ALL, select
from satobs.testing import invariants as inv
from satobs.testing import strategies as S
from satobs.testing.scenes import relabel_provenance
from satobs.testing.tolerances import ToleranceError

pytestmark = pytest.mark.unit

IMPLEMENTED = (
    "provenance_propagation",
    "los_unit_norm",
    "los_sign_roundtrip",
    "projection_linearity",
    "reference_invariance",
)
CASES = [(n, e) for n in IMPLEMENTED for e in select(invariant=n)]


def _entry(key):
    return next(e for e in ALL if e.metadata.key == key)


@pytest.mark.parametrize(("name", "entry"), CASES, ids=[f"{n}-{e.metadata.key}" for n, e in CASES])
def test_checker_passes_and_returns_magnitudes(name, entry):
    """Each implemented checker passes on every entry that claims it and returns finite absolute magnitudes."""

    @given(sub=S.subjects(entry))
    def inner(sub):
        out = inv.CATALOG[name](sub)
        assert out and all(isinstance(v, float) and math.isfinite(v) for v in out.values())

    inner()


def test_every_implemented_name_is_claimed_by_some_entry():
    """Every implemented invariant name is claimed by at least one registry entry."""
    for n in IMPLEMENTED:
        assert select(invariant=n)


def test_other_catalog_names_stay_pending():
    """The ten other catalog names still raise NotImplementedError."""
    pending = [n for n in inv.NAMES if n not in IMPLEMENTED]
    assert len(pending) == 10
    for n in pending:
        with pytest.raises(NotImplementedError):
            inv.CATALOG[n](None)


def test_unsupported_key_raises():
    """A checker given a subject of a key it does not handle raises ValueError."""

    @given(sub=S.subjects(_entry("geometry.los_inverse")))
    def inner(sub):
        for name in ("los_unit_norm", "los_sign_roundtrip", "projection_linearity", "reference_invariance"):
            with pytest.raises(ValueError, match=r".+"):
                inv.CATALOG[name](sub)

    inner()


# ---- broken subjects: every checker must fail on a deliberately wrong implementation


class _BadGeometry:
    """Geometry whose LOS vectors have norm 1 + 1e-6."""

    def __init__(self, inner):
        self.inner = inner
        self.incidence, self.heading = inner.incidence, inner.heading

    def los(self, pixels):
        return (1.0 + 1e-6) * self.inner.los(pixels)


def test_unit_norm_fails_on_bad_geometry():
    """los_unit_norm raises ToleranceError when |g| != 1."""

    @given(sub=S.subjects(_entry("geometry.constant")))
    def inner(sub):
        bad = dataclasses.replace(sub, instance_or_fn=_BadGeometry(sub.instance_or_fn))
        with pytest.raises(ToleranceError):
            inv.check_los_unit_norm(bad)

    inner()


def test_sign_roundtrip_fails_on_inexact_conversion():
    """los_sign_roundtrip requires the double conversion to be exact (n_ops=0): a 1e-12 relative error fails."""
    from satobs.geometry.conventions import convert_los_sign

    def bad(v, a, b):
        return convert_los_sign(v, a, b) * (1.0 + 1e-12)

    @given(sub=S.subjects(_entry("geometry.sign_conversion")))
    def inner(sub):
        if float(jnp.max(jnp.abs(sub.inputs["values"]))) == 0.0:
            return
        with pytest.raises(ToleranceError):
            inv.check_los_sign_roundtrip(dataclasses.replace(sub, instance_or_fn=bad))

    inner()


def test_sign_roundtrip_fails_on_wrong_east_sign():
    """los_sign_roundtrip fails on a geometry whose LOS has the wrong east sign (D2 pure-east value)."""

    class Flipped(_BadGeometry):
        def los(self, pixels):
            return self.inner.los(pixels) * jnp.asarray([-1.0, 1.0, 1.0])

    @given(sub=S.subjects(_entry("geometry.constant")))
    def inner(sub):
        g = sub.instance_or_fn
        if abs(float(jnp.sin(g.incidence) * jnp.cos(g.heading))) < 1e-3:
            return  # east component too small to distinguish from round-off
        with pytest.raises(ToleranceError):
            inv.check_los_sign_roundtrip(dataclasses.replace(sub, instance_or_fn=Flipped(g)))

    inner()


class _Out:
    def __init__(self, values):
        self.values = values


class _NonlinearProjection:
    """Projection that is correct on the matrix but nonlinear in the field."""

    def __init__(self, real):
        self.real, self.los_sign = real, real.los_sign

    def __call__(self, field):
        return _Out(jnp.tanh(self.real(field).values))

    def matrix(self, spec):
        return self.real.matrix(spec)


def test_projection_linearity_fails_on_nonlinear_map():
    """projection_linearity fails when the projection is nonlinear (apply != matrix @ vec and non-additive)."""

    @given(sub=S.subjects(_entry("obs.los_projection")))
    def inner(sub):
        real = sub.instance_or_fn
        if float(jnp.max(jnp.abs(real(sub.inputs["operands"][0]).values))) < 0.5:
            return  # tanh is indistinguishable from the identity for tiny outputs
        bad = dataclasses.replace(sub, instance_or_fn=_NonlinearProjection(real))
        with pytest.raises(ToleranceError):
            inv.check_projection_linearity(bad)

    inner()


class _OffsetReference:
    """ReferencePoint look-alike that leaves a nonzero value at the reference pixel."""

    def __init__(self, real):
        self.real, self.pixel = real, real.pixel
        self.spec = None

    def __call__(self, stack):
        out = self.real(stack)
        return dataclasses.replace(out, values=out.values.at[:, self.pixel].add(1e-3))

    def matrix(self, spec):
        return self.real.matrix(spec)


def test_reference_invariance_fails_on_nonzero_reference():
    """reference_invariance fails when the referenced value is not exactly 0."""

    @given(sub=S.subjects(_entry("obs.reference_point")))
    def inner(sub):
        bad = dataclasses.replace(sub, instance_or_fn=_OffsetReference(sub.instance_or_fn))
        with pytest.raises(ToleranceError):
            inv.check_reference_invariance(bad)

    inner()


class _Relabel:
    """Transform that drops the input provenance in favour of a fixed label."""

    def __init__(self, real, label):
        self.real, self.label = real, label

    def __call__(self, *stacks):
        out = self.real(*stacks)
        return relabel_provenance(out, self.label)


def test_provenance_propagation_fails_on_relabelled_output():
    """provenance_propagation raises when the output provenance differs from propagate(*inputs)."""
    from satobs.testing.scenes import synthetic_provenance

    label = synthetic_provenance("relabelled")

    @given(sub=S.subjects(_entry("obs.apply_mask")))
    def inner(sub):
        if sub.inputs["operands"][0].provenance.source == label.source:
            return
        bad = dataclasses.replace(sub, instance_or_fn=_Relabel(sub.instance_or_fn, label))
        with pytest.raises(AssertionError):
            inv.check_provenance_propagation(bad)

    inner()
