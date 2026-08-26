#!/usr/bin/env bash

cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

bash myscripts/inference_tools/run_r1pro_policy_server.sh \
  /home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500 \
  /home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500 \
  --guidance-scale 1.0 \
  --port 8000
