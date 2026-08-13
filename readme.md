#####
终端 1：推理服务端
当前使用初始 R1 Pro π0.5 权重：
cd /home/lixiang/PROJECT/RLinf

bash toolkits/recap_r1pro/run_r1pro_policy_server.sh \
  /home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500 \
  /home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500 \
  --guidance-scale 1.0 \
  --port 8000
这里：
第一个路径：模型权重
第二个路径：R1 Pro normalization assets
8000：WebSocket 端口
服务端 warmup 完成并显示类似以下信息后再启动通讯端：
Serving R1 Pro policy on ws://0.0.0.0:8000


#####
终端 2：通讯与数据采集端
###
cd /home/lixiang/PROJECT/RLinf

PROMPT="hang the wire stripper on the wall hook" \
bash toolkits/recap_r1pro/run_r1pro_recap_rollout.sh \
  --execute \
  --round-id 1 \
  --policy-id pi05_r1pro_finetune_2500
###
训练出cfg v1后更换采集指令，把数据收集到round2：
PROMPT="hang the wire stripper on the wall hook" \
bash toolkits/recap_r1pro/run_r1pro_recap_rollout.sh \
  --execute \
  --round-id 2 \
  --policy-id cfg_v1
###
WebSocket host: 127.0.0.1
WebSocket port: 8000
控制频率:       15 Hz
requery:        10 steps
RTC horizon:    10 steps
异步预取:       第 6 step

#####
键盘操作：
Enter/Space  开始当前 episode
S            保存为 success
F            保存为 failure
D            丢弃当前 episode
Esc          软件急停并丢弃当前 episode
R            双臂复位
Enter/Space  复位结束后开始下一 episode
Q            READY 状态下退出


#####
转换数据：
cd /home/lixiang/PROJECT/RLinf

.venv/bin/python \
  toolkits/recap_r1pro/finalize_lerobot_dataset.py \
  --input rollouts/r1pro_recap/round_001/accepted \
  --output rollouts/lerobot/r1pro_recap_round_001 \
  --repo-id lixiang/r1pro_recap_round_001 \
  --fps 15
  
#####
一个policy基座模型对应一个round
训练出下一个policy后进入下一个round的数据收集，处理，训练
#####
为roundx 计算return：
cd /home/lixiang/PROJECT/RLinf

.venv/bin/python \
  examples/offline_rl/advantage_labeling/recap/process/compute_returns.py \
  --config-path /home/lixiang/PROJECT/RLinf/examples/offline_rl/config \
  --config-name recap_compute_returns \
  data.train_data_paths=null \
  +data.dataset_path=/home/lixiang/PROJECT/RLinf/rollouts/lerobot/r1pro_recap_round_001 \
  data.dataset_type=rollout \
  data.gamma=1.0 \
  data.failure_reward=-300.0 \
  data.tag=round_001 \
  data.num_workers=14


#####
valu model训练：
cd /home/lixiang/PROJECT/RLinf

export RLINF_SIGLIP_PATH=/home/lixiang/PROJECT/RLinf/checkpoints/recap/siglip2-so400m-patch14-224
export RLINF_GEMMA3_PATH=/home/lixiang/PROJECT/RLinf/checkpoints/recap/gemma-3-270m

PATH=/home/lixiang/PROJECT/RLinf/.venv/bin:$PATH \
bash examples/offline_rl/advantage_labeling/recap/run_value_sft.sh \
  recap_value_model_sft_r1pro_smoke \
  data.tag=round_001 \
  data.train_data_paths.0.dataset_path=/home/lixiang/PROJECT/RLinf/rollouts/lerobot/r1pro_recap_round_001 \
  runner.logger.experiment_name=r1pro_value_sft_round_001_short20 \
  runner.max_steps=20 \
  runner.save_interval=20 \
  actor.optim.total_training_steps=20


#####
计算advantage：
cd /home/lixiang/PROJECT/RLinf

export CUDA_VISIBLE_DEVICES=0
export RLINF_SIGLIP_PATH=/home/lixiang/PROJECT/RLinf/checkpoints/recap/siglip2-so400m-patch14-224
export RLINF_GEMMA3_PATH=/home/lixiang/PROJECT/RLinf/checkpoints/recap/gemma-3-270m

CKPT=/home/lixiang/PROJECT/RLinf/logs/value_sft/recap_value_model_sft_r1pro_smoke-20260813-15:57:36/r1pro_value_sft_round_001_short20/checkpoints/global_step_20/actor/model_state_dict

PATH=/home/lixiang/PROJECT/RLinf/.venv/bin:$PATH \
bash examples/offline_rl/advantage_labeling/recap/process/run_compute_advantages.sh \
  recap_compute_advantages \
  --nproc 1 \
  advantage.value_checkpoint="$CKPT" \
  advantage.returns_tag=round_001 \
  advantage.tag=round_001_N10_ckpt20_q30 \
  advantage.positive_quantile=0.3 \
  advantage.batch_size=2 \
  advantage.num_dataloader_workers_per_gpu=0 \
  advantage.model.critic_expert_variant=gemma_1m \
  advantage.model.action_dim=32 \
  advantage.model.action_horizon=50 \
  advantage.model.siglip_path="$RLINF_SIGLIP_PATH" \
  advantage.model.gemma3_path="$RLINF_GEMMA3_PATH" \
  advantage.model.tokenizer_path="$RLINF_GEMMA3_PATH" \
  data.model_type=pi05 \
  data.train_data_paths.0.dataset_path=/home/lixiang/PROJECT/RLinf/rollouts/lerobot/r1pro_recap_round_001 \
  data.train_data_paths.0.robot_type=r1pro \
  data.train_data_paths.0.type=rollout \
  data.train_data_paths.0.weight=1.0 \
  data.advantage_lookahead_step=10 \
  data.gamma=1.0

#####
codex进度记录在：
/home/lixiang/PROJECT/RLinf/toolkits/recap_r1pro/README.md