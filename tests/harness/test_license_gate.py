"""Phase 0 harness checks (test_license_gate.py)."""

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


def test_license_gate_selftest_and_closure():
    """P00-C12: license gate self-test passes; default closure has no GPL-family license; src imports no InSAR code."""
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "license_gate.py"), "--self-test"], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stdout + r.stderr
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "license_gate.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    bad = re.compile(r"^\s*(import|from)\s+(mintpy|isce2?|isce3|gmtsar|pygmtsar|dolphin|snaphu|aria_tools)\b", re.M)
    for f in (ROOT / "src" / "satobs").rglob("*.py"):
        assert not bad.search(f.read_text(encoding="utf-8")), f


def test_fast_tier_needs_no_extras():
    """P00-C12: the package imports without optional extras."""
    r = subprocess.run(
        [sys.executable, "-c", "import satobs, satobs.core.interfaces, satobs.registry, satobs.testing.provenance"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
