#!/usr/bin/env bash
# Screwdriver b394-3000 task profile; reuse the native FP32 + RTC server.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export R1PRO_NATIVE_CHECKPOINT="${R1PRO_NATIVE_CHECKPOINT:-${REPO_ROOT}/checkpoints/openpi/pi05-r1pro-16d-fp32-b394-3000}"
exec bash "${REPO_ROOT}/myscripts/inference_tools/run_r1pro_native16_server.sh" \
  --norm-stats-path "${R1PRO_NATIVE_CHECKPOINT}/lixiang/hang_screwdriver_on_tool_rack_16d/norm_stats.json" \
  --default-prompt "hang screwdriver on tool rack" \
  "$@"
