#!/usr/bin/env bash
# Human-run only. Writes a one-commit public snapshot on branch `public`; never pushes. (KICKOFF A21)
set -euo pipefail
ALLOW=0; [ "${1:-}" = "--allow-partial" ] && ALLOW=1
git diff --quiet && git diff --cached --quiet || { echo "dirty tree" >&2; exit 1; }
if [ "$ALLOW" = 0 ]; then
  uv run python scripts/gate.py --status | grep -Ei "in_progress|failed" && { echo "non-terminal phase; use --allow-partial" >&2; exit 1; } || true
fi
SHORT=$(git rev-parse --short HEAD)
TAG=$(git tag --list 'gate-*' --sort=-creatordate | head -1 || true)
WT=$(mktemp -d)
git worktree add --detach "$WT" HEAD >/dev/null
trap 'git worktree remove --force "$WT" >/dev/null 2>&1 || true' EXIT
(
  cd "$WT"
  rm -rf .claude CLAUDE.md data_external
  if [ -d artifacts ]; then find artifacts -mindepth 1 -maxdepth 1 ! -name gates -exec rm -rf {} +; fi
  git rm -rq --cached --ignore-unmatch .claude CLAUDE.md data_external
  git ls-files artifacts | grep -v '^artifacts/gates/' | while read -r f; do git rm -q --cached -- "$f"; done
  git ls-files | grep -E '^(\.claude/|CLAUDE\.md$|data_external/)' && { echo "excluded path still tracked" >&2; exit 1; } || true
  if git ls-files -ci --exclude-standard | grep -q .; then echo "tracked file matches .gitignore" >&2; exit 1; fi
  if grep -rIl "claude.ai/code/session_" . --exclude-dir=.git --exclude=export_public.sh --exclude=check_commit_msg.py --exclude=test_no_credentials.py --exclude=test_protect_commit.py 2>/dev/null | grep -v '^./KICKOFF' | grep -q .; then echo "session URL found" >&2; exit 1; fi
  git checkout -q --orphan public-tmp
  git add -A
  git rm -r -q --cached --ignore-unmatch .claude CLAUDE.md data_external >/dev/null
  git -c user.name="${GIT_AUTHOR_NAME:-sat-obs}" -c user.email="${GIT_AUTHOR_EMAIL:-noreply@example.invalid}" \
    commit -q -m "sat-obs: snapshot of main at $SHORT (${TAG:-no gate tag})"
  git branch -f public HEAD 2>/dev/null || true
)
git -C "$WT" rev-parse HEAD >/dev/null
git branch -f public "$(git -C "$WT" rev-parse HEAD)"
echo "Branch 'public' written. To publish, run yourself:"
echo "  git push <remote-url> public:main"
