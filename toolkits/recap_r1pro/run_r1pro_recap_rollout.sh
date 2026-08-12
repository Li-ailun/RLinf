#!/usr/bin/env bash
# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

# ROS Humble's setup script references AMENT_TRACE_SETUP_FILES while it is
# initializing. Load ROS before enabling nounset so an unset shell variable in
# that external script cannot abort this launcher.
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OPENPI_ROOT="${OPENPI_ROOT:-/home/lixiang/PROJECT/openpi}"
ROS_PYTHON="${RLINF_ROS_PYTHON:-/home/lixiang/miniconda3/envs/point-flow-sim/bin/python}"

if [[ ! -x "${ROS_PYTHON}" ]]; then
  echo "[ERROR] ROS Python not found or not executable: ${ROS_PYTHON}" >&2
  echo "        Set RLINF_ROS_PYTHON to a Python 3.10 environment with rclpy." >&2
  exit 1
fi

source /opt/ros/humble/setup.bash
set -u
export PYTHONPATH="${OPENPI_ROOT}/packages/openpi-client/src:${OPENPI_ROOT}/myscripts/server:${PYTHONPATH:-}"

exec "${ROS_PYTHON}" \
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
