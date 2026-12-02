"""Phase 0 harness checks (test_protect_commit.py)."""

import pathlib
import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))


def _git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=False).stdout


def test_commit_msg_checker_rejects():
    """P00-C16: check_commit_msg rejects trailers and session links, accepts plain messages."""
    import check_commit_msg as c

    assert c.check("x\n\nCo-Authored-By: A <a@b>")
    assert c.check("see https://claude.ai/code/session_abc")
    assert not c.check("phase/mod: did a thing | tests: 3 passed")


def test_protect_commit():
    """P00-C16: protected staged paths rejected; tolerances need approval; ordinary files pass."""
    import protect_commit as p

    assert p.main(["phase_gates.json"]) == 1
    assert p.main(["src/satobs/references/data/okada1985_checks.csv"]) == 1
    assert p.main(["tests/regression/_golden/a.npz"]) == 1
    assert p.main(["src/satobs/forward/okada.py", "tests/unit/forward/test_okada.py"]) == 0
    assert p.main([p.TOL], tol_approved=False) == 1
    assert p.main([p.TOL], tol_approved=True) == 0


def test_agent_files_agree():
    """P00-C16: AGENTS.md and GEMINI.md exist and point at KICKOFF.md rules."""
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "KICKOFF.md" in agents
    assert (ROOT / "GEMINI.md").read_text(encoding="utf-8").strip() == "Read AGENTS.md and follow it."
