#!/usr/bin/env bash
# Same collector/VR state machine, native16 wire layout and isolated raw root.
# --execute is deliberately NOT supplied here. Even dry-run loads ROS services.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PROMPT="${PROMPT:-stack the plates and cups}"
export ROLLOUT_ROOT="${ROLLOUT_ROOT:-${REPO_ROOT}/datasets/r1pro_recap_native16}"
echo "[native16] FP32 eager timing is not validated for the 4-step prefetch window; see toolkits/recap_r1pro/DUAL_INTERFACE.md. Dry-run still connects to ROS services." >&2
exec bash "${REPO_ROOT}/myscripts/record_tools/run_r1pro_recap_rollout.sh" \
  --policy-id pi05-r1pro-16d-fp32-7000 \
  --rate-hz 15 \
  --requery-steps 20 \
  --async-prefetch-steps 16 \
  --rtc-execution-horizon 10 \
  --enable-client-smoothing \
  --smooth-transition-steps 4 \
  --publish-smooth-alpha 0.36 \
  --enable-gripper-stabilizer \
  --gripper-debounce-steps 7 \
  --gripper-reversal-lock-steps 7 \
  --gripper-low-threshold 20 \
  --gripper-high-threshold 60 \
  "$@" \
  --policy-layout 16d
