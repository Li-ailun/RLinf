#!/usr/bin/env bash
# Native FP32 model; old cfg20 launcher/defaults remain available unchanged.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CHECKPOINT_DIR="${R1PRO_NATIVE_CHECKPOINT:-${REPO_ROOT}/checkpoints/openpi/pi05-r1pro-16d-fp32-7000}"
exec bash "${REPO_ROOT}/myscripts/inference_tools/run_r1pro_policy_server.sh" \
  "${CHECKPOINT_DIR}" "${CHECKPOINT_DIR}" \
  --no-torch-compile-model-components \
  "$@" \
  --backend native16
