"""Phase 0 harness checks (test_commit_messages.py)."""

import os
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


def test_no_git_remote():
    """P00-C13: agents never add a remote."""
    urls = _git("remote", "-v")
    # GitHub Actions checks out with an `origin` that is the repository itself; that one remote is allowed there
    # and only there. Locally, and for any other remote, every network remote is a violation.
    repo = os.environ.get("GITHUB_REPOSITORY")
    if os.environ.get("GITHUB_ACTIONS") == "true" and repo:
        own = re.escape(f"https://github.com/{repo}")
        own_origin = re.compile(rf"origin\s+{own}(\.git)?\s+\((fetch|push)\)")
        urls = "\n".join(ln for ln in urls.splitlines() if not own_origin.fullmatch(ln.strip()))
    # A fresh test clone has a local-path origin; any network remote is a violation.
    assert not re.search(r"(https?://|ssh://|git@|git://)", urls), urls


def test_commit_messages_have_no_trailers():
    """P00-C13: no commit message in history carries a trailer or session link."""
    import check_commit_msg as c

    for msg in _git("log", "--format=%B%x00").split("\x00"):
        assert not c.check(msg), msg
