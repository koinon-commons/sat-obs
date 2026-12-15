"""Phase 0 harness checks (test_harness_import.py)."""

import hashlib
import pathlib
import re
import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))


def _git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=False).stdout


def test_harness_import_hashes():
    """P00-C10: every file recorded in docs/decisions/harness.md has its recorded sha256 in the tree."""
    text = (ROOT / "docs" / "decisions" / "harness.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| `([^`]+)` \| `[^`]+` \| `([0-9a-f]{7,40})` \| `([0-9a-f]{64})` \|", text, re.M)
    assert len(rows) >= 20, rows
    for dest, _sha, digest in rows:
        data = (ROOT / dest).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == digest, dest
