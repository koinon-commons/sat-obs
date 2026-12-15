#!/usr/bin/env bash
# relay.sh: keep one repo moving by alternating Claude Code and Antigravity CLI (agy).
# Run from the repo root, in WSL or any bash, inside the VS Code terminal.
# UNTESTED against live tools: check the two agent commands below on your machine first.
#
# Stops when: all CPU gates are resolved, a file named STOP exists, a gate is ready for
# your sign-off (file GATE_READY), the tree is dirty after a session, or both agents are
# out of quota (then it sleeps until Claude's window should have reset).
set -uo pipefail

PROMPT='Read AGENTS.md and KICKOFF.md. Follow the session start protocol. Continue the lowest unlocked phase until "gate.py --check NN" passes or a blocker is recorded. Do not mark or tag a gate: when a gate check passes, create a file GATE_READY containing the phase id and stop. Before stopping, append a PROGRESS.md entry naming which agent you are, and commit with no trailers.'

CLAUDE_LIMIT_RE='hit your .*limit|usage limit reached'
AGY_LIMIT_RE='quota|rate.?limit|resource.?exhausted|limit reached'
CLAUDE_WINDOW_S="${CLAUDE_WINDOW_S:-18000}"   # 5 hours
MAX_SESSIONS="${RELAY_MAX:-40}"

mkdir -p artifacts/sessions
agent="${RELAY_START:-claude}"
claude_back=0

run_claude() { claude -p "$PROMPT" --permission-mode acceptEdits --max-turns 300; }
run_agy()    { agy -p "$PROMPT" --mode accept-edits; }

for i in $(seq 1 "$MAX_SESSIONS"); do
  [ -f STOP ] && { echo "STOP file present"; break; }
  [ -f GATE_READY ] && { echo "Gate $(cat GATE_READY) ready for your sign-off"; break; }
  if uv run python scripts/gate.py --all-cpu-resolved >/dev/null 2>&1; then
    echo "All CPU gates resolved"; break
  fi
  if [ -n "$(git status --porcelain)" ]; then
    echo "Uncommitted changes left by the last session; stopping so you can look"; break
  fi

  now=$(date +%s)
  [ "$agent" = agy ] && [ "$now" -ge "$claude_back" ] && agent=claude

  log="artifacts/sessions/$(date +%Y%m%d-%H%M%S)-$i-$agent.log"
  echo "session $i: $agent -> $log"
  if [ "$agent" = claude ]; then
    run_claude >"$log" 2>&1; rc=$?
    if grep -Eqi "$CLAUDE_LIMIT_RE" "$log"; then
      echo "Claude limit reached; switching to agy"
      claude_back=$(( $(date +%s) + CLAUDE_WINDOW_S )); agent=agy; continue
    fi
  else
    run_agy >"$log" 2>&1; rc=$?
    if grep -Eqi "$AGY_LIMIT_RE" "$log"; then
      wait_s=$(( claude_back - $(date +%s) )); [ "$wait_s" -lt 300 ] && wait_s=300
      echo "agy limit reached; sleeping ${wait_s}s until Claude should be back"
      sleep "$wait_s"; agent=claude; continue
    fi
  fi
  if [ "$rc" -ne 0 ]; then
    echo "$agent exited with $rc and no limit message; see $log"; break
  fi
done
uv run python scripts/gate.py --status 2>/dev/null || true
