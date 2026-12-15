"""Phase 0 harness checks (test_tables.py)."""

import hashlib
import pathlib
import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))


def _git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=False).stdout


def test_tables_have_matching_sha_and_log():
    """P00-C15: every reference table has a registry sha256 and a matching log line."""
    data = ROOT / "src" / "satobs" / "references" / "data"
    reg = (ROOT / "src" / "satobs" / "references" / "registry.toml").read_text(encoding="utf-8")
    log = ROOT / "docs" / "decisions" / "write_table.log"
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    for f in data.glob("*.csv"):
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        assert digest in reg, f.name
        last = [ln for ln in lines if ln.startswith(f.stem + " ")][-1]
        assert last.split()[2] == digest, f.name


def test_write_table_compare(tmp_path):
    """P00-C15: --compare reports every differing cell and exits 1."""
    import write_table as w

    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("# source: s\n1,2\n3,4\n")
    b.write_text("# source: s\n1,2\n3,5\n")
    assert w.compare(a, a) == 0
    assert w.compare(a, b) == 1
