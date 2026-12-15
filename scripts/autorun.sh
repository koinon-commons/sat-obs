#!/usr/bin/env bash
set -euo pipefail
mkdir -p artifacts/sessions
TOTAL_CAP="${SATOBS_TOTAL_BUDGET_USD:-300}"
PER_SESSION="${SATOBS_SESSION_BUDGET_USD:-25}"
spent=0
for i in $(seq 1 60); do
  if uv run python scripts/gate.py --all-cpu-resolved; then echo "All CPU gates resolved"; break; fi
  claude -p "Follow KICKOFF.md: session start protocol, then continue the lowest unlocked phase until its gate passes or a blocker is recorded. Run /handoff before stopping." \
    --permission-mode bypassPermissions --max-turns 400 --max-budget-usd "$PER_SESSION" --output-format json \
    > "artifacts/sessions/session_$i.json"
  cost=$(jq -r '.total_cost_usd // empty' "artifacts/sessions/session_$i.json")
  if [ -z "$cost" ]; then echo "No cost field in session output; stopping so spend can be checked by hand."; break; fi
  spent=$(python3 -c "print(round($spent + $cost, 2))")
  echo "session $i cost $cost USD; cumulative $spent USD of $TOTAL_CAP"
  python3 -c "import sys; sys.exit(0 if $spent < $TOTAL_CAP else 1)" || { echo "Total budget reached"; break; }
done
