"""Phase 0 harness checks (test_no_credentials.py)."""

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


def test_no_credentials_in_tree_or_history():
    """P00-C17: no credential pattern in tracked files or in history."""
    pat = re.compile(
        r"(machine\s+urs\.earthdata\.nasa\.gov|EARTHDATA_(PASSWORD|TOKEN)\s*=\s*\S|eyJ[A-Za-z0-9_-]{30,}\.[A-Za-z0-9_-]{20,}|"
        r"AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{30,})"
    )
    files = _git("ls-files").splitlines()
    for f in files:
        if f.endswith((".lock", ".png", ".svg")) or f.startswith(("tests/harness/test_no_credentials.py", "KICKOFF")):
            continue
        p = ROOT / f
        if p.is_file():
            assert not pat.search(p.read_text(encoding="utf-8", errors="ignore")), f
    hist = _git(
        "log", "-p", "--all", "--", ".", ":(exclude)tests/harness/test_no_credentials.py", ":(exclude)KICKOFF_FULL.md"
    )
    assert not pat.search(hist)
    assert ".netrc" not in files
