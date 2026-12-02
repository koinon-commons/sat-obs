#!/usr/bin/env bash
# Run a pinned Docker InSAR time-series oracle on a case directory (KICKOFF C11).
# Usage: run_oracle.sh CASE_DIR   (reads scripts/oracle/cases/<case>; writes artifacts/oracle/<case>.csv)
# The image digest and licence are recorded in docs/decisions/deps.md; none is imported by src/satobs.
set -euo pipefail
CASE="${1:?case directory required}"
command -v docker >/dev/null 2>&1 || { echo "docker unavailable" >&2; exit 2; }
IMAGE="${SATOBS_ORACLE_IMAGE:?set SATOBS_ORACLE_IMAGE to the digest-pinned image (see docs/decisions/deps.md)}"
mkdir -p artifacts/oracle
docker run --rm -v "$PWD/$CASE:/case:ro" -v "$PWD/artifacts/oracle:/out" "$IMAGE" /case /out
