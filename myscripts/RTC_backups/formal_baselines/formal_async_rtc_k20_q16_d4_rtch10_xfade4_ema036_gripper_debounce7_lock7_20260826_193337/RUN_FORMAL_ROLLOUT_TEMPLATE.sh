#!/usr/bin/env bash

# Change ROUND_ID for each new formal round.
ROUND_ID="${ROUND_ID:-6}"

cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

PROMPT="hang the wire stripper on the wall hook" \
ROLLOUT_ROOT="/home/lixiang/PROJECT/RLinf/datasets/r1pro_recap" \
bash myscripts/record_tools/run_r1pro_recap_rollout.sh \
  --execute \
  --round-id "${ROUND_ID}" \
  --policy-id pi05_r1pro_finetune_2500 \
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
  --gripper-high-threshold 60
