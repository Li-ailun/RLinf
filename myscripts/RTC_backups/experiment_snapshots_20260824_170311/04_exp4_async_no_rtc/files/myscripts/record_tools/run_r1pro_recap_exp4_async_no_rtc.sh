#!/usr/bin/env bash
# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0

# EXP4:
#   synchronous fresh policy replanning
#   no async
#   no RTC
#   no client smoothing
#   execute exactly 10 policy actions per fresh chunk

set -eo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROS_PYTHON="${RLINF_ROS_PYTHON:-/home/lixiang/miniconda3/envs/point-flow-sim/bin/python}"

if [[ ! -x "${ROS_PYTHON}" ]]; then
  echo "[ERROR] ROS Python not found or not executable: ${ROS_PYTHON}" >&2
  exit 1
fi

source /opt/ros/humble/setup.bash

R1PRO_ROS_WS_SETUP="${REPO_ROOT}/r1pro_ros_ws/install/setup.bash"

if [[ ! -f "${R1PRO_ROS_WS_SETUP}" ]]; then
  echo "[ERROR] R1 Pro ROS workspace is not built: ${R1PRO_ROS_WS_SETUP}" >&2
  exit 1
fi

source "${R1PRO_ROS_WS_SETUP}"

set -u

export PYTHONPATH="${REPO_ROOT}/packages/openpi-client/src:${REPO_ROOT}/myscripts/inference_tools:${REPO_ROOT}/src:${REPO_ROOT}:${PYTHONPATH:-}"

echo "============================================================"
echo " EXP4: ASYNC FRESH REPLANNING + NO RTC"
echo "============================================================"
echo " rollout_root = ${ROLLOUT_ROOT:-${REPO_ROOT}/datasets/r1pro_async_no_rtc_exp4}"
echo " rate_hz      = 15"
echo " requery      = 10"
echo " async        = ON"
echo " RTC          = OFF"
echo " smoothing    = OFF"
echo "============================================================"

exec "${ROS_PYTHON}" \
  "${REPO_ROOT}/myscripts/record_tools/r1pro_recap_rollout_exp4_async_no_rtc.py" \
  "$@" \
  --rollout-root "${ROLLOUT_ROOT:-${REPO_ROOT}/datasets/r1pro_async_no_rtc_exp4}" \
  --host "${HOST:-127.0.0.1}" \
  --port "${PORT:-8000}" \
  --rate-hz 15 \
  --requery-steps 10 \
  --async-prefetch-steps "${ASYNC_PREFETCH_STEPS:-6}" \
  --disable-rtc \
  --enable-async-delay-crop-without-rtc \
  --disable-action-smoothing \
  --disable-publish-smoothing \
  --gripper-feedback-type joint_state \
  --gripper-target-type joint_state \
  --prompt "${PROMPT:-hang the wire stripper on the wall hook}"
