####
① 终端1：启动 π0.5 Policy Server
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

bash myscripts/inference_tools/run_r1pro_policy_server.sh \
  /home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500 \
  /home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500 \
  --guidance-scale 1.0 \
  --port 8000


####
② 终端2：正式实机推理 + RECAP 录制

当前正式控制基准必须显式给出所有关键参数：

cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

PROMPT="hang the wire stripper on the wall hook" \
ROLLOUT_ROOT="/home/lixiang/PROJECT/RLinf/datasets/r1pro_recap" \
bash myscripts/record_tools/run_r1pro_recap_rollout.sh \
  --execute \
  --round-id 6 \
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




####
③ Raw → LeRobot 转换

录制全部完成以后再执行。

cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

RAW="/home/lixiang/PROJECT/RLinf/datasets/r1pro_recap/round_004/accepted"
OUT="/home/lixiang/PROJECT/RLinf/datasets/lerobot/r1pro_recap_round_004_mixed"

python myscripts/record_tools/finalize_lerobot_dataset.py \
  --input "$RAW" \
  --output "$OUT" \
  --repo-id lixiang/r1pro_recap_round_004_mixed \
  --fps 15



####
④ 绘制 Action / State 曲线
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

LEROBOT="/home/lixiang/PROJECT/RLinf/datasets/lerobot/r1pro_recap_round_004_mixed"
PLOT_OUT="/home/lixiang/PROJECT/RLinf/analysis/recap_round_004_action_report_ema036"

rm -rf "$PLOT_OUT"

python myscripts/lerobots_tools/plot_recap_dataset_by_category.py \
  --root "$LEROBOT" \
  --out-dir "$PLOT_OUT" \
  --interactive-only \
  --interactive-default-group-size 1 \
  --interactive-group-sizes 1,5,10,20 \
  --open-html


####
⑤ 同步回放 视频 + Action + State
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

python myscripts/lerobots_tools/replay_recap_episode_visualizer.py \
  --root /home/lixiang/PROJECT/RLinf/datasets/lerobot/r1pro_recap_round_002_mixed \
  --episode-index 0 \
  --rate 1 \
  --dim 3