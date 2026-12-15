"""reference() refuses anything not VERIFIED with provenance (criterion P00-C04)."""

import hashlib
import math
import tomllib

import numpy as np
import pytest

from satobs.testing import provenance

pytestmark = pytest.mark.unit

GOOD = """
[ok]
value = 2.5
band = 0.1
band_kind = "published"
units = "m/s"
source = "Primary source"
locator = "Table 1"
quote = "u = 2.5 m/s"
status = "VERIFIED"

[unverified]
value = 2.5
source = "Primary source"
locator = "Table 1"
quote = "u = 2.5 m/s"
status = "UNVERIFIED"

[conflict]
value = 2.5
source = "A; B"
locator = "Table 1; Table 3"
quote = "2.5; 2.6"
status = "CONFLICT"

[noquote]
value = 2.5
source = "Primary source"
locator = "Table 1"
quote = ""
status = "VERIFIED"

[nolocator]
value = 2.5
source = "Primary source"
locator = ""
quote = "u = 2.5"
status = "VERIFIED"

[nanvalue]
value = nan
source = "Primary source"
locator = "Table 1"
quote = "u = 2.5"
status = "VERIFIED"

[nested.inner]
value = 1.0
source = "Primary source"
locator = "eq. 4"
quote = "x = 1"
status = "VERIFIED"

[table]
data = "data/table.csv"
sha256 = "SHA"
source = "Primary source"
locator = "Table II"
quote = "see table"
status = "VERIFIED"

[badtable]
data = "data/table.csv"
sha256 = "0000"
source = "Primary source"
locator = "Table II"
quote = "see table"
status = "VERIFIED"
"""


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """Point provenance at a temporary registry with one CSV table."""
    (tmp_path / "references" / "data").mkdir(parents=True)
    csv = tmp_path / "references" / "data" / "table.csv"
    csv.write_bytes(b"# provenance: test\n0.0,1.0\n0.5,2.0\n")
    reg = tmp_path / "references" / "registry.toml"
    reg.write_text(GOOD.replace("SHA", hashlib.sha256(csv.read_bytes()).hexdigest()), encoding="utf-8")
    monkeypatch.setattr(provenance, "PKG", tmp_path)
    monkeypatch.setattr(provenance, "REGISTRY", reg)
    provenance._load.cache_clear()
    yield reg
    provenance._load.cache_clear()


def test_verified_scalar(registry):
    """A VERIFIED entry with quote and locator returns its value, band and provenance."""
    r = provenance.reference("ok")
    assert (r.value, r.band, r.units, r.locator, r.quote) == (2.5, 0.1, "m/s", "Table 1", "u = 2.5 m/s")


def test_dotted_key(registry):
    """Nested tables are addressed by dotted keys."""
    assert provenance.reference("nested.inner").value == 1.0


@pytest.mark.parametrize("key", ["unverified", "conflict", "noquote", "nolocator", "missing", "nested.missing"])
def test_refuses_incomplete(registry, key):
    """UNVERIFIED, CONFLICT, missing quote or locator, and missing keys all raise."""
    with pytest.raises(provenance.UnverifiedReference):
        provenance.reference(key)


def test_refuses_nan_value(registry):
    """A VERIFIED status with a nan value raises: the value was never filled."""
    with pytest.raises(provenance.UnverifiedReference, match="nan"):
        provenance.reference("nanvalue")


def test_table_sha_checked(registry):
    """Tabular data loads only when its sha256 matches the registry entry."""
    r = provenance.reference("table")
    assert isinstance(r.value, np.ndarray)
    assert r.value.shape == (2, 2)
    with pytest.raises(provenance.UnverifiedReference, match="sha256 mismatch"):
        provenance.reference("badtable")


# The 20 leaf keys of the Phase 0 seed (KICKOFF Appendix G).
SEED_KEYS = frozenset(
    {
        "speed_of_light",
        "wgs84",
        "sentinel1_cband",
        "nisar_lband",
        "opera_disp_s1_spec",
        "opera_disp_s1_static_spec",
        "mogi1958",
        "okada1985",
        "terzaghi_consolidation",
        "thermal_expansion_steel_concrete",
        "hanssen2001",
        "emardson2003",
        "lohman_simons2005",
        "bamler_hartl1998",
        "rodriguez_martin1992",
        "berardino2002",
        "wright2004",
        "fielding2005",
        "yun2015",
        "talts2018_sbc",
    }
)
# Leaves that left the seed state, with method (docs/decisions/gates.md rules 1-2). Starts empty.
VERIFIED_KEYS: dict[str, str] = {
    "speed_of_light": "tabulated",
    "wgs84.a": "tabulated",
    "wgs84.inv_f": "tabulated",
    "sentinel1_cband.frequency_hz": "tabulated",
    "sentinel1_cband.wavelength_m": "derived",
    "sentinel1_cband.incidence_min_deg": "tabulated",
    "sentinel1_cband.incidence_max_deg": "tabulated",
    "sentinel1_cband.look_side_sign": "tabulated",
    "nisar_lband.frequency_hz": "tabulated",
    "nisar_lband.wavelength_m": "derived",
    "nisar_lband.look_side_sign": "tabulated",
    "opera_disp_s1_spec.displacement_sign_toward_platform": "tabulated",
    "opera_disp_s1_spec.short_wavelength_displacement_sign_toward_platform": "tabulated",
    "opera_disp_s1_spec.correction_application_coefficient": "tabulated",
    "opera_disp_s1_spec.posting_m": "tabulated",
    "opera_disp_s1_static_spec.los_unit_vector_points_to_satellite": "tabulated",
    "opera_disp_s1_static_spec.posting_m": "tabulated",
    "opera_disp_s1_static_spec.layover_shadow_mask_fill_value": "tabulated",
    "thermal_expansion_steel_concrete.steel_per_k": "tabulated",
    "thermal_expansion_steel_concrete.steel_in_composite_per_k": "tabulated",
    "thermal_expansion_steel_concrete.concrete_per_k": "tabulated",
    "mogi1958": "derived",
    "terzaghi_consolidation": "derived",
    "okada1985.checklist.strike_slip": "tabulated",
    "okada1985.checklist.dip_slip": "tabulated",
    "okada1985.checklist.tensile": "tabulated",
    "okada1985.limits": "derived",
    "wright2004_case1": "tabulated",
    "wright2004_table1": "tabulated",
    "wright2004": "tabulated",
    "talts2018_sbc": "tabulated",
    "hanssen2001": "tabulated",
    "emardson2003": "tabulated",
    "rodriguez_martin1992": "tabulated",
    "fielding2005": "tabulated",
    "yun2015": "tabulated",
    "berardino2002": "derived",
    "lohman_simons2005": "derived",
}
# Dotted leaf keys added after the seed.
ADDED_KEYS: frozenset[str] = frozenset(
    {
        "wgs84.a",
        "wgs84.inv_f",
        "sentinel1_cband.frequency_hz",
        "sentinel1_cband.wavelength_m",
        "sentinel1_cband.incidence_min_deg",
        "sentinel1_cband.incidence_max_deg",
        "sentinel1_cband.look_side_sign",
        "nisar_lband.frequency_hz",
        "nisar_lband.wavelength_m",
        "nisar_lband.look_side_sign",
        "opera_disp_s1_spec.displacement_sign_toward_platform",
        "opera_disp_s1_spec.short_wavelength_displacement_sign_toward_platform",
        "opera_disp_s1_spec.correction_application_coefficient",
        "opera_disp_s1_spec.posting_m",
        "opera_disp_s1_static_spec.los_unit_vector_points_to_satellite",
        "opera_disp_s1_static_spec.posting_m",
        "opera_disp_s1_static_spec.layover_shadow_mask_fill_value",
        "thermal_expansion_steel_concrete.steel_per_k",
        "thermal_expansion_steel_concrete.steel_in_composite_per_k",
        "thermal_expansion_steel_concrete.concrete_per_k",
        "okada1985.checklist.strike_slip",
        "okada1985.checklist.dip_slip",
        "okada1985.checklist.tensile",
        "okada1985.limits",
        "wright2004_case1",
        "wright2004_table1",
        "touzi1999",
    }
)
# Seed leaves turned into containers of sub-keys.
SPLIT_KEYS: frozenset[str] = frozenset(
    {
        "wgs84",
        "sentinel1_cband",
        "nisar_lband",
        "opera_disp_s1_spec",
        "opera_disp_s1_static_spec",
        "thermal_expansion_steel_concrete",
        "okada1985",
    }
)


def _leaves(node: dict, prefix: str = "") -> dict[str, dict]:
    """Registry leaves (tables with a status) by dotted key."""
    out: dict[str, dict] = {}
    for k, v in node.items():
        if isinstance(v, dict):
            key = f"{prefix}.{k}" if prefix else k
            out.update({key: v} if "status" in v else _leaves(v, key))
    return out


def test_shipped_registry_seed_is_unverified():
    """Phase 0 seed (KICKOFF Appendix G): every shipped key is UNVERIFIED with nan value and empty quote.

    Exceptions (human standing rules 1-2, docs/decisions/gates.md): the leaf key set is exactly the seed minus
    SPLIT_KEYS plus ADDED_KEYS, and only keys listed in VERIFIED_KEYS may be VERIFIED. Each listed key is checked
    in full: method, a derivation quote and finite value (derived), or a non-empty quote and a finite value or a
    sha256-checked data table (tabulated); reference() returns it. Every other leaf stays in the seed state.
    """
    provenance._load.cache_clear()
    data = _leaves(tomllib.loads(provenance.REGISTRY.read_text(encoding="utf-8")))
    assert set(data) == (SEED_KEYS - SPLIT_KEYS) | ADDED_KEYS
    assert set(VERIFIED_KEYS) <= set(data)
    for key, node in data.items():
        assert node["source"], key
        assert node["locator"], key
        method = VERIFIED_KEYS.get(key)
        if method is not None:
            assert node["status"] == "VERIFIED", key
            assert node["method"] == method, key
            assert node["quote"], key
            if method == "derived":
                assert math.isfinite(node["value"]), key
                assert "Derivation" in node["quote"], key
            else:
                assert method == "tabulated", key
                assert "data" in node or math.isfinite(node["value"]), key
            ref = provenance.reference(key)
            if "data" not in node:
                assert ref.value == node["value"], key
            continue
        assert node["status"] == "UNVERIFIED", key
        assert math.isnan(node["value"]), key
        assert node["quote"] == "", key
        with pytest.raises(provenance.UnverifiedReference):
            provenance.reference(key)
