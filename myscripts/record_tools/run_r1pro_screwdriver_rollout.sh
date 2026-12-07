#!/usr/bin/env bash
# Reuse native16 RTC/async/smoothing/VR; keep screwdriver data separate.
# No implicit --execute. Even dry-run connects to ROS and control services.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PROMPT="${PROMPT:-hang screwdriver on tool rack}"
export ROLLOUT_ROOT="${ROLLOUT_ROOT:-${REPO_ROOT}/datasets/r1pro_recap_screwdriver_b394_3000}"
exec bash "${REPO_ROOT}/myscripts/record_tools/run_r1pro_native16_rollout.sh" \
  --policy-id pi05-r1pro-16d-fp32-b394-3000 \
  "$@"
