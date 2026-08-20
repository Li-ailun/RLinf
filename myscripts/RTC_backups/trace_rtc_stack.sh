#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/lixiang/PROJECT/RLinf"
cd "$ROOT"

echo "============================================================"
echo "RTC / ASYNC / COMPILE TRACE"
echo "============================================================"

echo
echo "===== GIT ====="
git status --short
echo "HEAD: $(git rev-parse HEAD)"

echo
echo "===== CLIENT CONFIG ====="
grep -nE \
  'rate_hz|requery_steps|async_prefetch_steps|rtc_enabled|rtc_initial|rtc_max' \
  myscripts/inference_tools/r1pro_ros_client_node.py \
  | head -80 || true

echo
echo "===== RTC DELAY ESTIMATOR ====="
sed -n '340,410p' \
  myscripts/inference_tools/r1pro_ros_client_node.py

echo
echo "===== ASYNC QUERY / PROMOTE / REAL DELAY ====="
sed -n '485,625p' \
  myscripts/inference_tools/r1pro_ros_client_node.py

echo
echo "===== CONTROL LOOP ====="
sed -n '730,770p' \
  myscripts/inference_tools/r1pro_ros_client_node.py

echo
echo "===== RTC SERVER ADAPTER ====="
sed -n '174,220p' \
  rlinf/models/embodiment/openpi_cfg/r1pro_policy_adapter.py

echo
echo "===== RTC SAMPLER ====="
sed -n '115,165p' \
  rlinf/models/embodiment/openpi_cfg/cfg_rtc_sampler.py

echo
echo "===== TORCH COMPILE SERVER ====="
grep -nE \
  'torch.compile|torch-compile|vision_tower|language_model|gemma_expert' \
  myscripts/inference_tools/serve_r1pro_policy.py || true

echo
echo "===== SERVER LAUNCHER ====="
sed -n '1,240p' \
  myscripts/inference_tools/run_r1pro_policy_server.sh

echo
echo "===== EXISTING RTC BACKUPS ====="
find \
  myscripts/inference_tools \
  rlinf/models/embodiment/openpi_cfg \
  -maxdepth 1 \
  -type f \
  \( -name '*.bak_*' -o -name '*.backup_*' \) \
  -printf '%p\n' \
  | sort

echo
echo "[PASS] RTC stack trace complete"
