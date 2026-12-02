"""P01-C01 verification of satobs.geometry.los and sensors (design 1, 2.3, 2.7, 7).

Hand-solvable values come from exact special-angle identities, independent of the D1 code path.
Registry values are read through reference(); nothing physical is typed here.
"""

import itertools
import math

import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from jax.test_util import check_grads

from satobs.geometry import conventions as cv
from satobs.geometry import los
from satobs.geometry.sensors import SensorSpec
from satobs.registry import select
from satobs.testing.provenance import reference
from satobs.testing.strategies import (
    FD_STEP,
    NON_SMOOTH,
    NON_SMOOTH_AT_MARGIN,
    NON_SMOOTH_MARGIN,
    NON_SMOOTH_ON_SET,
    ad_margin,
    subjects,
)
from satobs.testing.tolerances import (
    assert_array_roundoff,
    assert_roundoff,
    assert_within_band,
    roundoff_atol,
    unit_roundoff,
)

F64 = "float64"
R3 = math.sqrt(3.0)
R2 = math.sqrt(2.0)
# (theta, sin theta, cos theta): exact special-angle values.
THETAS = [(0.0, 0.0, 1.0), (math.pi / 6, 0.5, R3 / 2), (math.pi / 4, R2 / 2, R2 / 2), (math.pi / 3, R3 / 2, 0.5)]
# (alpha, cos alpha, sin alpha, name): ascending alpha=0, descending alpha=pi.
ALPHAS = [
    (0.0, 1.0, 0.0, "asc"),
    (math.pi / 2, 0.0, 1.0, "east"),
    (math.pi, -1.0, 0.0, "desc"),
    (3 * math.pi / 2, 0.0, -1.0, "west"),
]
SIDES = [("right", 1.0), ("left", -1.0)]
THETA_NOPS = 2 * math.ceil(
    1 / math.sin(100 * unit_roundoff("float64") ** (1 / 3))
)  # arccos conditioning 1/sin(theta) at the margin
MARGIN = 100 * unit_roundoff(F64) ** (1 / 3)  # = NON_SMOOTH_MARGIN[1]; FD_STEP[1] = u^(1/3)


@pytest.mark.verification
@pytest.mark.parametrize(("side", "s"), SIDES)
@pytest.mark.parametrize(("theta", "st_", "ct"), THETAS)
@pytest.mark.parametrize(("alpha", "ca", "sa", "_name"), ALPHAS)
def test_los_hand_solvable(theta, st_, ct, alpha, ca, sa, _name, side, s):
    """D1 against special-angle identities, g = (-s sin t cos a, s sin t sin a, cos t); also D2 up and east."""
    g = los.los_unit_vector(jnp.asarray(theta), jnp.asarray(alpha), side)
    want = np.array([-s * st_ * ca, s * st_ * sa, ct])
    assert_array_roundoff(g, want, n_ops=4, dtype=F64, label=f"g {side} t={theta:.3f} a={alpha:.3f}")
    # D2: pure up gives sigma cos t; pure east gives -sigma s sin t cos a.
    for los_sign in cv.LOS_SIGNS:
        sig = 1.0 if los_sign == "toward_satellite" else -1.0
        up = sig * float(g[2])
        east = sig * float(g[0])
        assert_roundoff(up - sig * ct, scale=1.0, n_ops=4, dtype=F64, label="up proj")
        assert_roundoff(east - (-sig * s * st_ * ca), scale=1.0, n_ops=4, dtype=F64, label="east proj")


@pytest.mark.verification
@pytest.mark.parametrize("side", ["right", "left"])
def test_los_unit_norm_table(side):
    """|g| = 1 over the special-angle table."""
    th = jnp.asarray([t for t, _, _ in THETAS])[:, None] * jnp.ones((1, len(ALPHAS)))
    al = jnp.ones((len(THETAS), 1)) * jnp.asarray([a for a, _, _, _ in ALPHAS])[None, :]
    g = los.los_unit_vector(th, al, side)
    assert g.shape == (len(THETAS), len(ALPHAS), 3)
    assert_array_roundoff(jnp.linalg.norm(g, axis=-1), np.ones(th.shape), n_ops=8, dtype=F64, label="norm")


@pytest.mark.verification
@pytest.mark.parametrize(("side", "s"), SIDES)
def test_ascending_descending_east_sign(side, s):
    """Right-looking ascending: satellite west of target, g_e < 0; descending flips it; left flips both."""
    theta = jnp.asarray(math.pi / 4)
    asc = los.los_unit_vector(theta, jnp.asarray(0.0), side)
    desc = los.los_unit_vector(theta, jnp.asarray(math.pi), side)
    assert float(asc[0]) * s < 0 and float(desc[0]) * s > 0
    assert los.orbit_direction(0.0) == "ascending" and los.orbit_direction(math.pi) == "descending"


@given(
    theta=st.floats(MARGIN, math.pi / 2 - MARGIN),
    heading=st.one_of(
        st.floats(-4 * math.pi, 4 * math.pi),
        st.sampled_from([math.pi, -math.pi]).flatmap(lambda p: st.floats(-1e-3, 1e-3).map(lambda e: p + e)),
    ),
    side=st.sampled_from(["right", "left"]),
)
@pytest.mark.verification
def test_incidence_heading_inverse_roundtrip(theta, heading, side):
    """D3: inverse recovers theta and heading modulo 2 pi (wrapped difference), away from g_u=+-1."""
    g = los.los_unit_vector(jnp.asarray(theta), jnp.asarray(heading), side)
    th2, al2 = los.incidence_heading_from_los(g, side)
    assert_roundoff(float(th2) - theta, scale=math.pi / 2, n_ops=THETA_NOPS, dtype=F64, label="theta roundtrip")
    d = float(al2) - heading
    wrapped = math.atan2(math.sin(d), math.cos(d))
    assert_roundoff(wrapped, scale=math.pi, n_ops=32, dtype=F64, label="heading roundtrip")


@pytest.mark.verification
@pytest.mark.parametrize("key", ["sentinel1_cband", "nisar_lband"])
def test_sensor_look_side_from_registry(key):
    """Registry look_side_sign maps to look_side; east sign at alpha=0 and pi follows D1 with s from the registry."""
    spec = SensorSpec.from_reference(key)
    s = reference(key + ".look_side_sign").value
    assert spec.look_side == cv.look_side_from_sign(float(s))
    theta = jnp.asarray(math.pi / 6)
    g0 = los.los_unit_vector(theta, jnp.asarray(0.0), spec.look_side)
    g1 = los.los_unit_vector(theta, jnp.asarray(math.pi), spec.look_side)
    assert float(g0[0]) * float(s) < 0
    assert float(g1[0]) * float(s) > 0


@pytest.mark.verification
@pytest.mark.parametrize("key", ["sentinel1_cband", "nisar_lband"])
def test_sensor_wavelength_matches_registry(key):
    """wavelength() equals the registry wavelength_m within its band plus round-off."""
    ref = reference(key + ".wavelength_m")
    spec = SensorSpec.from_reference(key)
    band = ref.band + roundoff_atol(1, float(ref.value), F64)
    assert_within_band(spec.wavelength(), ref=float(ref.value), band=band, label=ref.key, band_kind=ref.band_kind)


@pytest.mark.verification
@given(u=st.floats(0.0, 1.0))
def test_s1_incidence_within_registry_range(u):
    """Incidences drawn inside the registry range build a geometry; ones outside raise ValueError."""
    spec = SensorSpec.from_reference("sentinel1_cband")
    lo = math.radians(float(reference("sentinel1_cband.incidence_min_deg").value))
    hi = math.radians(float(reference("sentinel1_cband.incidence_max_deg").value))
    assert spec.incidence_range is not None
    assert_roundoff(spec.incidence_range[0] - lo, scale=hi, n_ops=4, dtype=F64, label="range lo")
    assert_roundoff(spec.incidence_range[1] - hi, scale=hi, n_ops=4, dtype=F64, label="range hi")
    inside = spec.incidence_range[0] + u * (spec.incidence_range[1] - spec.incidence_range[0])
    geo = spec.geometry(jnp.asarray(inside), jnp.asarray(0.0))
    assert float(geo.incidence) == inside
    for bad in (lo - 0.01, hi + 0.01):
        with pytest.raises(ValueError, match="incidence"):
            spec.geometry(jnp.asarray(bad), jnp.asarray(0.0))


@pytest.mark.verification
def test_table_covers_all_combinations():
    """Guard: the hand table spans 4 thetas x 4 alphas x 2 sides (a verification-tier helper, not a model test)."""
    assert len(list(itertools.product(THETAS, ALPHAS, SIDES))) == 32


@pytest.mark.verification
def test_metadata_conventions():
    """Every registry entry carries the nine convention keys from geometry.conventions (design 7, C01)."""
    from satobs.registry.entries import ALL
    from satobs.testing.invariants import CATALOG
    from satobs.testing.strategies import NON_SMOOTH

    shared = {
        "frame": cv.FRAME,
        "los_vector": cv.LOS_VECTOR,
        "los_sign": cv.LOS_SIGN,
        "look_side": cv.LOOK_SIDE,
        "incidence": cv.INCIDENCE,
        "heading": cv.HEADING,
        "angle_units": cv.ANGLE_UNITS,
    }
    keys = [e.metadata.key for e in ALL]
    assert len(keys) == len(set(keys))
    for e in ALL:
        m = e.metadata
        for k in cv.REQUIRED_CONVENTION_KEYS:
            assert m.conventions.get(k), (m.key, k)
        for k, v in shared.items():
            assert m.conventions[k] == v, (m.key, k)
        ref = {"reference_point": cv.REFERENCE_POINT, "reference_date": cv.REFERENCE_DATE}
        for k, v in ref.items():
            if e.kind == "stack_transform":
                assert m.conventions[k] == v, (m.key, k)
            else:
                assert m.conventions[k] == v or m.conventions[k].startswith("n/a: "), (m.key, k)
        assert set(m.invariants) <= set(CATALOG), m.key
        for s in m.non_smooth:
            assert s in NON_SMOOTH, (m.key, s)


# ---- AD (design 4, 7) ------------------------------------------------------------------------------------------------

# (mode, derivative order k, check_grads modes): jvp is forward, vjp and hvp are reverse.
AD_MODES = {"jvp": (1, ("fwd",)), "vjp": (1, ("rev",)), "hvp": (2, ("rev",))}
LOS_KEYS = frozenset({"geometry.constant", "geometry.per_pixel", "geometry.sign_conversion", "geometry.los_inverse"})
AD_CASES = [(m, e) for m in AD_MODES for e in select(ad_mode=m) if e.metadata.key in LOS_KEYS]
AD_IDS = [f"{m}-{e.metadata.key}" for m, e in AD_CASES]
SELF_CASES = [(m, e, s) for m, e in AD_CASES for s in e.metadata.non_smooth]
SELF_IDS = [f"{m}-{e.metadata.key}-{s.split(':')[0]}" for m, e, s in SELF_CASES]


def _grads(fn, args, mode):
    k, modes = AD_MODES[mode]
    # check_grads feeds NumPy arrays to its finite differences; convert so the jaxtyping hooks see jax arrays.
    check_grads(lambda *a: fn(*map(jnp.asarray, a)), args, order=k, modes=modes, eps=FD_STEP[k])


@pytest.mark.ad
@pytest.mark.parametrize(("mode", "entry"), AD_CASES, ids=AD_IDS)
@given(data=st.data())
def test_ad_geometry(mode, entry, data):
    """check_grads (order k, eps = u^(1/(k+2))) of the LOS entries; the inverse keeps its margin from the cuts."""
    subject = data.draw(subjects(entry, ad=True))
    assert subject.ad is not None
    fn, args = subject.ad
    _grads(fn, args, mode)


@pytest.mark.ad
@pytest.mark.parametrize(("mode", "entry", "non_smooth"), SELF_CASES, ids=SELF_IDS)
def test_ad_margin_self_test(mode, entry, non_smooth):
    """(a) check_grads passes at exactly the margin from the set; (b) the predicate is True on the set, False at it."""
    k = AD_MODES[mode][0]
    d = ad_margin(non_smooth, k)
    assert d >= NON_SMOOTH_MARGIN[k]
    at = NON_SMOOTH_AT_MARGIN[non_smooth](d)
    assert not NON_SMOOTH[non_smooth](at, d)
    side = at["look_side"]
    _grads(lambda g: jnp.stack(los.incidence_heading_from_los(g, side), axis=-1), (at["g"],), mode)
    assert NON_SMOOTH[non_smooth](NON_SMOOTH_ON_SET[non_smooth](), d)
