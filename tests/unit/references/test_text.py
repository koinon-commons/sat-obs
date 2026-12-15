"""Text-valued spec facts: reference_text() enforces status, quote, locator and document_version (phase-02 CP-02e)."""

import pathlib
import re
import tomllib
from collections.abc import Iterator

import pytest

from satobs.references import text
from satobs.testing import provenance

pytestmark = pytest.mark.unit

GOOD = """
[spec.ok]
status = "VERIFIED"
value = "HDF5"
quote = "distributed as a Hierarchical Data Format version 5 (HDF5) file"
locator = "printed p12 (PDF p13), Section 2.2"
source = "Some PSD"
document_version = "JPL D-1 v1.0.0"
read_date = "2026-12-11"

[spec.gap_not_stated]
status = "NOT_STATED"
notes = "searched pages 1-34 for 'seconds since'; absent"

[spec.empty_quote]
status = "VERIFIED"
value = "x"
quote = ""
locator = "p1"
source = "s"
document_version = "v"

[spec.no_locator]
status = "VERIFIED"
value = "x"
quote = "q"
source = "s"
document_version = "v"

[spec.no_docver]
status = "VERIFIED"
value = "x"
quote = "q"
locator = "p1"
source = "s"
document_version = ""

[spec.no_value]
status = "VERIFIED"
quote = "q"
locator = "p1"
source = "s"
document_version = "v"

[spec.unverified]
status = "UNVERIFIED"
value = "x"
quote = "q"
locator = "p1"
source = "s"
document_version = "v"
"""

EXPECTED_NOT_STATED = (
    "opera_disp_s1_spec.crs_attributes_not_stated",
    "opera_disp_s1_spec.epochs_per_file_not_stated",
    "opera_disp_s1_spec.fill_value_not_stated",
    "opera_disp_s1_spec.supported_product_versions_not_stated",
    "opera_disp_s1_spec.time_origin_not_stated",
    "opera_disp_s1_static_spec.crs_tag_storage_not_stated",
    "opera_disp_s1_static_spec.per_layer_dtype_units_nodata_not_stated",
)


@pytest.fixture
def facts(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[pathlib.Path]:
    """Point the text-fact loader at a temporary file."""
    path = tmp_path / "text_facts.toml"
    path.write_text(GOOD, encoding="utf-8")
    monkeypatch.setattr(text, "TEXT_FACTS", path)
    text._load.cache_clear()
    yield path
    text._load.cache_clear()


def test_verified_returns_value_string(facts):
    """Verified returns value string."""
    assert text.reference_text("spec.ok") == "HDF5"


def test_unknown_key_raises(facts):
    """Unknown key raises."""
    with pytest.raises(provenance.UnverifiedReference, match="not in text facts"):
        text.reference_text("spec.nope")
    with pytest.raises(provenance.UnverifiedReference, match="not in text facts"):
        text.reference_text("nothing.here.at.all")


def test_not_stated_raises_with_notes(facts):
    """Not stated raises with notes."""
    with pytest.raises(provenance.UnverifiedReference, match="NOT_STATED") as info:
        text.reference_text("spec.gap_not_stated")
    assert "seconds since" in str(info.value)


@pytest.mark.parametrize("key", ["spec.empty_quote", "spec.no_locator", "spec.no_docver", "spec.no_value"])
def test_incomplete_verified_raises(facts, key):
    """Incomplete verified raises."""
    with pytest.raises(provenance.UnverifiedReference, match="incomplete"):
        text.reference_text(key)


def test_unverified_status_raises(facts):
    """Unverified status raises."""
    with pytest.raises(provenance.UnverifiedReference, match="status=UNVERIFIED"):
        text.reference_text("spec.unverified")


def test_group_node_is_not_a_fact(facts):
    """Group node is not a fact."""
    with pytest.raises(provenance.UnverifiedReference, match="not a text fact"):
        text.reference_text("spec")


def test_status_and_keys_helpers(facts):
    """Status and keys helpers."""
    assert text.text_status("spec.ok") == "VERIFIED"
    assert text.text_status("spec.gap_not_stated") == "NOT_STATED"
    assert text.text_status("spec.unverified") == "UNVERIFIED"
    assert text.text_keys()[0] == "spec.empty_quote"
    assert set(text.text_keys()) == {
        "spec.ok",
        "spec.gap_not_stated",
        "spec.empty_quote",
        "spec.no_locator",
        "spec.no_docver",
        "spec.no_value",
        "spec.unverified",
    }
    assert text.text_keys(status="NOT_STATED") == ("spec.gap_not_stated",)
    with pytest.raises(provenance.UnverifiedReference):
        text.text_status("spec.nope")


def test_load_is_cached(facts):
    """Load is cached."""
    assert text.reference_text("spec.ok") == "HDF5"
    facts.write_text(GOOD.replace('value = "HDF5"', 'value = "CHANGED"'), encoding="utf-8")
    assert text.reference_text("spec.ok") == "HDF5"
    text._load.cache_clear()
    assert text.reference_text("spec.ok") == "CHANGED"


# ---- the shipped file ----


def test_every_shipped_entry_is_well_formed():
    """Every shipped entry is well formed."""
    keys = text.text_keys()
    assert len(keys) >= 20
    for key in keys:
        status = text.text_status(key)
        assert status in ("VERIFIED", "NOT_STATED"), key
        if status == "VERIFIED":
            assert isinstance(text.reference_text(key), str) and text.reference_text(key), key
        else:
            with pytest.raises(provenance.UnverifiedReference):
                text.reference_text(key)


def test_shipped_verified_entries_carry_full_provenance():
    """Shipped verified entries carry full provenance."""
    raw = tomllib.loads(text.TEXT_FACTS.read_text(encoding="utf-8"))
    for key in text.text_keys(status="VERIFIED"):
        node = raw
        for part in key.split("."):
            node = node[part]
        for field in ("quote", "locator", "source", "document_version", "read_date", "value"):
            assert isinstance(node.get(field), str) and node[field].strip(), f"{key}: {field}"
        assert "PDF p" in node["locator"], key


def test_shipped_not_stated_entries_carry_notes_and_no_value():
    """Shipped not stated entries carry notes and no value."""
    raw = tomllib.loads(text.TEXT_FACTS.read_text(encoding="utf-8"))
    for key in text.text_keys(status="NOT_STATED"):
        node = raw
        for part in key.split("."):
            node = node[part]
        assert "value" not in node, key
        assert len(node["notes"].strip()) > 40, key
        assert key.rsplit(".", 1)[1].endswith("_not_stated"), key


_GLUE = {"a", "an", "the", "is", "are", "of", "and", "to", "in", "by", "as", "with", "for", "from", "that", "this"}


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", s.lower().replace("“", " ").replace("”", " ")))


def test_every_verified_value_is_covered_by_its_quote():
    """Each word of a VERIFIED value (bar a few glue words) occurs in its verbatim quote: no unsupported claims."""
    raw = tomllib.loads(text.TEXT_FACTS.read_text(encoding="utf-8"))
    for key in text.text_keys(status="VERIFIED"):
        node = raw
        for part in key.split("."):
            node = node[part]
        extra = _tokens(node["value"]) - _tokens(node["quote"]) - _GLUE
        assert not extra, f"{key}: value words not in quote: {sorted(extra)}"


def test_value_coverage_check_detects_unsupported_claim():
    """The coverage rule flags a value that adds a word absent from its quote."""
    quote = "temporal_coherence float32 2D unitless Temporal coherence of phase inversion"
    assert not (_tokens("temporal_coherence: float32 2D unitless") - _tokens(quote) - _GLUE)
    assert _tokens("temporal_coherence plus phase_similarity") - _tokens(quote) - _GLUE == {"plus", "phase_similarity"}


def _registry_leaves() -> dict[str, dict]:
    def walk(node: dict, prefix: str = "") -> dict[str, dict]:
        out: dict[str, dict] = {}
        for name, sub in node.items():
            path = f"{prefix}{name}"
            if "status" in sub:
                out[path] = sub
            else:
                out.update(walk(sub, path + "."))
        return out

    return walk(tomllib.loads(provenance.REGISTRY.read_text(encoding="utf-8")))


def test_text_keys_do_not_collide_with_registry():
    """No text fact key equals a registry leaf, or sits above or below one (the groups may share a prefix)."""
    registry = set(_registry_leaves())
    assert registry
    for key in text.text_keys():
        for other in registry:
            assert key != other, f"{key} collides with registry.toml"
            assert not key.startswith(other + "."), f"{key} nests under registry leaf {other}"
            assert not other.startswith(key + "."), f"registry leaf {other} nests under text fact {key}"


def test_registry_has_no_text_facts():
    """The numeric registry stays numeric: no registry leaf carries a string value."""
    for key, node in _registry_leaves().items():
        assert not isinstance(node.get("value"), str), key


def test_missing_spec_facts_listing(capsys):
    """Gate-time listing: exactly which OPERA spec facts the PSDs do not state (each blocks the code that needs it)."""
    missing = text.text_keys(status="NOT_STATED")
    with capsys.disabled():
        print("\nNOT_STATED text facts (code needing these must stay blocked):")
        for key in missing:
            print(f"  {key}")
    assert missing == EXPECTED_NOT_STATED
