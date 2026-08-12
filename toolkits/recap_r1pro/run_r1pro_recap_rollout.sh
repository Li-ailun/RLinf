#!/usr/bin/env bash
# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OPENPI_ROOT="${OPENPI_ROOT:-/home/lixiang/PROJECT/openpi}"

source /opt/ros/humble/setup.bash
export PYTHONPATH="${OPENPI_ROOT}/packages/openpi-client/src:${OPENPI_ROOT}/myscripts/server:${PYTHONPATH:-}"

exec /usr/bin/python3 \
  "${REPO_ROOT}/toolkits/recap_r1pro/r1pro_recap_rollout_node.py" \
  --openpi-root "${OPENPI_ROOT}" \
  --rollout-root "${ROLLOUT_ROOT:-${REPO_ROOT}/rollouts/r1pro_recap}" \
  --host "${HOST:-127.0.0.1}" \
  --port "${PORT:-8000}" \
  --rate-hz "${RATE_HZ:-15}" \
  --requery-steps "${REQUERY_STEPS:-10}" \
  --rtc-execution-horizon "${RTC_EXECUTION_HORIZON:-10}" \
  --async-prefetch-steps "${ASYNC_PREFETCH_STEPS:-6}" \
  --gripper-feedback-type joint_state \
  --gripper-target-type joint_state \
  --prompt "${PROMPT:-hang the wire stripper on the wall hook}" \
  "$@"
