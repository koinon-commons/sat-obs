"""export_public.sh excludes private paths and writes one trailer-free snapshot commit (P00-C14)."""

import pathlib
import shutil
import subprocess

import pytest
from _bash import find_bash

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _g(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout


def test_export_public_on_throwaway_clone(tmp_path):
    """Throwaway repo with excluded paths: the public branch has one commit and none of them."""
    repo = tmp_path / "r"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "export_public.sh", repo / "scripts" / "export_public.sh")
    for rel, txt in {
        "README.md": "x\n",
        "CLAUDE.md": "private\n",
        ".claude/settings.json": "{}\n",
        "data_external/a.txt": "d\n",
        "artifacts/gates/00.json": "{}\n",
        "artifacts/secret.txt": "s\n",
        ".gitignore": "artifacts/*\n!artifacts/gates/\n!artifacts/gates/**\n",
    }.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt)
    _g(repo, "init", "-q", "-b", "main")
    _g(repo, "config", "user.email", "t@example.invalid")
    _g(repo, "config", "user.name", "t")
    _g(repo, "add", "-A", "-f")
    _g(repo, "commit", "-q", "-m", "init")
    r = subprocess.run(
        [find_bash(), "scripts/export_public.sh", "--allow-partial"], cwd=repo, capture_output=True, text=True
    )
    assert r.returncode == 0, r.stdout + r.stderr
    files = _g(repo, "ls-tree", "-r", "--name-only", "public").split()
    assert "README.md" in files and "artifacts/gates/00.json" in files
    assert not [f for f in files if f.startswith((".claude", "data_external", "CLAUDE.md", "artifacts/secret"))], files
    assert _g(repo, "rev-list", "--count", "public").strip() == "1"
    msg = _g(repo, "log", "-1", "--format=%B", "public")
    assert msg.startswith("sat-obs: snapshot of main at ") and "Co-Authored" not in msg
    assert _g(repo, "remote").strip() == ""
