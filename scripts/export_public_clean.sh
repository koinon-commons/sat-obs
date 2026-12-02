#!/usr/bin/env bash
# Human-run only. Writes a one-commit clean public snapshot to a local branch; never pushes.
# Usage: scripts/export_public_clean.sh [SOURCE_REF] [--branch NAME]
#   SOURCE_REF  commit-ish to snapshot (default HEAD)
#   --branch    target branch name (default: public)
# Fixed variant of scripts/export_public.sh: tolerates an empty grep under pipefail, removes
# all agent and process files, sets author and committer explicitly, and verifies the result.
set -euo pipefail

REF=HEAD
BRANCH=public
while [ $# -gt 0 ]; do
  case "$1" in
    --branch) BRANCH="${2:?--branch needs a name}"; shift 2 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    -*) echo "unknown flag: $1" >&2; exit 2 ;;
    *) REF="$1"; shift ;;
  esac
done

NAME='vratnasw'
EMAIL='21269712+vratnasw@users.noreply.github.com'
export GIT_AUTHOR_NAME="$NAME" GIT_AUTHOR_EMAIL="$EMAIL"
export GIT_COMMITTER_NAME="$NAME" GIT_COMMITTER_EMAIL="$EMAIL"

# Paths removed from the public tree (artifacts/ is handled separately; artifacts/gates/ stays).
EXCLUDE=(.claude CLAUDE.md data_external AGENTS.md GEMINI.md KICKOFF.md KICKOFF_FULL.md
         PROGRESS.md BLOCKERS.md init.sh harness_patch GATE_READY)
# Regex matching every excluded path in `git ls-tree -r --name-only` output.
EXCL_RE='^(\.claude/|CLAUDE\.md$|data_external/|AGENTS\.md$|GEMINI\.md$|KICKOFF\.md$|KICKOFF_FULL\.md$|PROGRESS\.md$|BLOCKERS\.md$|init\.sh$|harness_patch(/|$)|GATE_READY$|artifacts/)'

SHA=$(git rev-parse --verify "${REF}^{commit}")
SHORT=$(git rev-parse --short "$SHA")
TAG=$(git tag --list 'gate-*' --sort=-creatordate | head -1 || true)
MSG="sat-obs: snapshot of ${REF} at ${SHORT} (${TAG:-no gate tag})"

WT=$(mktemp -d)
git worktree add --detach "$WT" "$SHA" >/dev/null
trap 'git worktree remove --force "$WT" >/dev/null 2>&1 || true' EXIT

(
  cd "$WT"
  rm -rf "${EXCLUDE[@]}"
  if [ -d artifacts ]; then
    find artifacts -mindepth 1 -maxdepth 1 ! -name gates -exec rm -rf {} +
  fi
  git rm -rq --cached --ignore-unmatch -- "${EXCLUDE[@]}"
  # grep -v exits 1 when nothing is left; that is fine, so guard it against pipefail.
  { git ls-files artifacts | grep -v '^artifacts/gates/' || true; } \
    | while read -r f; do git rm -q --cached -- "$f"; done
  if git ls-files | grep -E "$EXCL_RE" | grep -v '^artifacts/gates/' | grep -q .; then
    echo "excluded path still tracked" >&2; exit 1
  fi
  git checkout -q --orphan "export-tmp-$$"
  git add -A
  git rm -rq --cached --ignore-unmatch -- "${EXCLUDE[@]}"
  { git ls-files artifacts | grep -v '^artifacts/gates/' || true; } \
    | while read -r f; do git rm -q --cached -- "$f"; done
  if git ls-files -ci --exclude-standard | grep -q .; then
    echo "tracked file matches .gitignore" >&2; exit 1
  fi
  git commit -q --no-verify -m "$MSG"
  git branch -f "$BRANCH" HEAD
  git checkout -q --detach
  git branch -D "export-tmp-$$" >/dev/null
)

# ---- verification (reads the written branch, not the working tree) ----
fail=0
bad=$(git ls-tree -r --name-only "$BRANCH" | grep -E "$EXCL_RE" | grep -v '^artifacts/gates/' || true)
if [ -n "$bad" ]; then echo "FAIL excluded paths present:"; echo "$bad"; fail=1
else echo "PASS no excluded paths in tree"; fi

PAT='claude.ai/code/ses''sion_'
hits=$(git grep -I -l -e "$PAT" "$BRANCH" -- . \
  ':(exclude)scripts/export_public.sh' ':(exclude)scripts/export_public_clean.sh' \
  ':(exclude)scripts/check_commit_msg.py' ':(exclude)tests/harness/test_no_credentials.py' \
  ':(exclude)tests/harness/test_protect_commit.py' ':(exclude)KICKOFF*' || true)
if [ -n "$hits" ]; then echo "FAIL session URL in:"; echo "$hits"; fail=1
else echo "PASS no session URLs in tree"; fi

full=$(git log -1 --format=%B "$BRANCH")
trl=$(git log -1 --format='%(trailers)' "$BRANCH")
if printf '%s\n%s\n' "$full" "$trl" | grep -Eqi 'Co-Authored-By|Generated with'; then
  echo "FAIL forbidden text in message or trailers"; fail=1
else echo "PASS message and trailers clean: $full"; fi

ident=$(git log -1 --format='%an <%ae>|%cn <%ce>' "$BRANCH")
if [ "$ident" = "$NAME <$EMAIL>|$NAME <$EMAIL>" ]; then echo "PASS author and committer: $NAME <$EMAIL>"
else echo "FAIL identity: $ident"; fail=1; fi

n=$(git rev-list --count "$BRANCH")
[ "$n" = 1 ] && echo "PASS single orphan commit" || { echo "FAIL $n commits on $BRANCH"; fail=1; }

[ "$fail" = 0 ] || { echo "verification FAILED" >&2; exit 1; }
echo "Branch '$BRANCH' written from $SHORT. Nothing was pushed. To publish, run yourself:"
echo "  git push <remote-url> $BRANCH:main"
