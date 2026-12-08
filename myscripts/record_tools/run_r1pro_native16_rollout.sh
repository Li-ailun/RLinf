#!/usr/bin/env bash
# Same collector/VR state machine, native16 wire layout and isolated raw root.
# --execute is deliberately NOT supplied here. Even dry-run loads ROS services.
# Gripper gating is opt-in; the tuning below applies only when explicitly enabled.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PROMPT="${PROMPT:-stack the plates and cups}"
export ROLLOUT_ROOT="${ROLLOUT_ROOT:-${REPO_ROOT}/datasets/r1pro_recap_native16}"
echo "[native16] Default timing: prefetch at 15, planned handoff at 25: 10 steps (0.667 s at 15 Hz); verify live latency and effective CLI settings. Dry-run still connects to ROS services." >&2
exec bash "${REPO_ROOT}/myscripts/record_tools/run_r1pro_recap_rollout.sh" \
  --policy-id pi05-r1pro-16d-fp32-7000 \
  --rate-hz 15 \
  --requery-steps 25 \
  --async-prefetch-steps 15 \
  --rtc-max-inference-delay-steps 10 \
  --rtc-execution-horizon 10 \
  --enable-client-smoothing \
  --smooth-transition-steps 4 \
  --publish-smooth-alpha 0.36 \
  --gripper-debounce-steps 7 \
  --gripper-reversal-lock-steps 7 \
  --gripper-low-threshold 20 \
  --gripper-high-threshold 60 \
  "$@" \
  --policy-layout 16d
