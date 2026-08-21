可以。下面我按你**已经完成并验证的新目录结构**，把整份“指令汇总”重新整理了一版。原文中的旧 `rollouts/...`、旧 `toolkits/recap_r1pro/...` 录制/可视化路径，以及不存在的 `finalize_correction_sft_dataset.py` 都已经修正。

---

# RLinf / RECAP R1 Pro 实机采集、人为接管、数据转换、可视化与训练流程

---

## 0. 当前固定目录结构

当前项目目录统一为：

```text
/home/lixiang/PROJECT/RLinf/
│
├── myscripts/
│   │
│   ├── record_tools/
│   │   ├── run_r1pro_recap_rollout.sh
│   │   ├── r1pro_recap_rollout_node.py
│   │   ├── episode_staging_writer.py
│   │   ├── keyboard_episode_controller.py
│   │   ├── recap_intervention_core.py
│   │   ├── recap_vr_bridge.py
│   │   └── finalize_lerobot_dataset.py
│   │
│   └── lerobots_tools/
│       ├── plot_recap_dataset_by_category.py
│       └── replay_recap_episode_visualizer.py
│
├── datasets/
│   │
│   ├── r1pro_recap/
│   │   └── round_001/
│   │
│   └── lerobot/
│       └── r1pro_recap_round_001_mixed/
│
├── toolkits/
│   └── recap_r1pro/
│       ├── run_r1pro_policy_server.sh
│       ├── serve_r1pro_policy.py
│       ├── validate_recap_intervention_advantages.py
│       └── vendor/
│
└── checkpoints/
```

职责固定：

```text
myscripts/record_tools
→ 实机采集 + Raw → LeRobot 转换

myscripts/lerobots_tools
→ LeRobot 数据曲线分析 + Episode 回放

datasets/r1pro_recap
→ Raw 实机数据

datasets/lerobot
→ 正式 LeRobot 数据

toolkits/recap_r1pro
→ Policy Server + RECAP 算法辅助工具
```

---

# 1. 总体流程

```text
Task-finetuned π0.5
        │
        ▼
启动 Policy Server
        │
        ▼
R1 Pro 实机 rollout
        │
        ├── POLICY 自主执行
        ├── Mode 0 → 人工 VR 接管
        └── Mode 2 → 返回 POLICY
        │
        ▼
S / F 给出最终成功失败标签
        │
        ▼
R 重置机器人
        │
        ▼
A 接受 / D 丢弃
        │
        ▼
Raw RECAP Dataset
datasets/r1pro_recap/
        │
        ▼
finalize_lerobot_dataset.py
        │
        ▼
Mixed LeRobot Dataset
datasets/lerobot/
        │
        ├── pure POLICY success
        ├── pure POLICY failure
        ├── correction success
        └── correction failure
        │
        ├──────────────────┐
        ▼                  ▼
Action/State 曲线        Episode 回放
        │
        ▼
Compute Returns
        │
        ▼
Value Model SFT
        │
        ▼
Compute Advantages
        │
        ├── 普通 frame → advantage threshold
        └── intervention frame → 强制 positive
        │
        ▼
CFG Policy Optimization
        │
        ▼
CFG v1
        │
        ▼
Round 2 实机采集
```

正式 RECAP 主训练数据：

```text
Mixed RECAP Dataset
```

即同时包含：

```text
pure success
pure failure
correction success
correction failure
```

Correction episode 保留完整：

```text
POLICY → INTERVENTION → POLICY
```

---

# 2. 启动 R1 Pro Policy Server

Round 1 rollout policy：

```text
/home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500
```

启动：

```bash
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

bash myscripts/inference_tools/run_r1pro_policy_server.sh \
  /home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500 \
  /home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500 \
  --guidance-scale 1.0 \
  --port 8000
```

两个路径当前相同：

```text
第一个路径
→ Policy 权重

第二个路径
→ norm stats / assets
```

Round 身份：

```text
round_001 → task-ft π0.5
round_002 → CFG v1
round_003 → CFG v2
...
```

规则：

```text
同一 round 内不得更换 rollout policy。

policy 更新
→ 必须进入新的 round。
```

当前：

```text
round_id  = 1
policy_id = pi05_r1pro_finetune_2500
```

---

# 3. 启动 RECAP R1 Pro 实机采集

先加载 ROS：

```bash
source /opt/ros/humble/setup.bash
source /home/lixiang/PROJECT/SetFlow/r1pro_ros_ws/install/setup.bash
```

然后：

```bash
cd /home/lixiang/PROJECT/RLinf

PROMPT="hang the wire stripper on the wall hook" \
bash myscripts/record_tools/run_r1pro_recap_rollout.sh \
  --execute \
  --round-id 1 \
  --policy-id pi05_r1pro_finetune_2500
```

参数：

```text
--execute
→ 允许真实机器人执行

--round-id
→ 当前 RECAP round

--policy-id
→ 当前 round 固定 rollout policy 身份
```

Raw 数据默认保存到：

```text
/home/lixiang/PROJECT/RLinf/datasets/r1pro_recap
```

Round 1：

```text
/home/lixiang/PROJECT/RLinf/datasets/r1pro_recap/round_001
```

CFG v1 正式训练、验收和部署完成前：

```text
不要开始 round_002
```

---

# 4. Episode 正式操作流程

```text
READY
  │
  │ Enter / Space
  ▼
RUNNING
  │
  ├── POLICY
  ├── Mode 0 → INTERVENTION
  ├── Mode 2 → POLICY
  └── ...
  │
  │ S / F
  ▼
PAUSED
  │
  │ R
  ▼
RESETTING
约 3 秒
  │
  ▼
AWAITING DISPOSITION
  │
  ├── A → Accept
  ├── D → Discard
  └── Q → Discard + Quit
```

S/F 是真实 episode 结束边界。

之后的：

```text
机器人 reset
```

不写入训练轨迹。

---

# 5. Episode 按键

```text
Enter / Space
→ 开始 episode

S
→ Success

F
→ Failure

R
→ S/F 后执行机器人 reset

A
→ Accept 当前 episode

D
→ Discard 当前 episode

Q
→ Discard 并退出

Esc
→ Emergency Stop
```

Reset 双臂默认：

```text
[0.25, 0, 0, -2.018, 0, 0, 0]
```

左右臂相同。

Reset 数据：

```text
不进入训练 episode
```

---

# 6. 人工接管：POLICY → INTERVENTION

使用 VR：

```text
Mode 0
```

Mode 0 后：

```text
POLICY 立即停止
        ↓
invalidate old chunk / RTC / async inference
        ↓
等待 Mode 0 ACK
        ↓
等待完整的新 intervention_action
        ↓
开始记录 INTERVENTION
```

等待阶段：

```text
不保存 image
不保存 state
不保存 action
不增加 logical control tick
```

`intervention_action` 是完整 R1 Pro 20D absolute target：

```text
0:7      right_arm
7        right_gripper

8:15     left_arm
15       left_gripper

16:20    torso
```

---

# 7. 人工接管：INTERVENTION → POLICY

使用：

```text
Mode 2
```

流程：

```text
停止 INTERVENTION
        ↓
invalidate old POLICY / RTC
        ↓
读取最新 observation
        ↓
fresh policy inference
        ↓
等待第一条新 policy action ready
        ↓
恢复 POLICY 15 Hz 记录
```

因此真实过程可能是：

```text
P P P P
      │
      Mode 0

      等待

V V V V V
        │
        Mode 2

        等待 inference

P P P P
```

最终 LeRobot 时间轴：

```text
P P P P | V V V V V | P P P P
```

等待阶段被压缩掉。

没有：

```text
dummy frame
handoff frame
插值 frame
```

---

# 8. Episode 分类

```text
pure POLICY + S
→ success

pure POLICY + F
→ failure

有 intervention + S
→ correction / success

有 intervention + F
→ correction / failure
```

Raw 位置：

```text
datasets/r1pro_recap/round_001/accepted/
```

典型结构：

```text
accepted/
├── success/
├── failure/
└── correction/
    ├── success/
    └── failure/
```

Correction episode 保留：

```text
POLICY
→ INTERVENTION
→ POLICY
→ INTERVENTION
→ POLICY
```

而不是只保存人工控制部分。

---

# 9. Raw 数据位置

当前：

```text
/home/lixiang/PROJECT/RLinf/datasets/r1pro_recap
```

Round 1：

```text
/home/lixiang/PROJECT/RLinf/datasets/r1pro_recap/round_001
```

主要内容：

```text
round_001/
├── round_manifest.json
├── accepted/
├── discarded/
└── .partial/
```

Raw accepted 是正式原始数据证据：

```text
不要手动修改
不要重新采样
不要离线平滑覆盖
```

需要重新生成 LeRobot 时，从 Raw accepted 重新转换。

---

# 10. 正式 Mixed RECAP LeRobot 转换

转换脚本现在位于：

```text
myscripts/record_tools/finalize_lerobot_dataset.py
```

Round 1：

```bash
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

python myscripts/record_tools/finalize_lerobot_dataset.py \
  --input /home/lixiang/PROJECT/RLinf/datasets/r1pro_recap/round_001/accepted \
  --output /home/lixiang/PROJECT/RLinf/datasets/lerobot/r1pro_recap_round_001_mixed \
  --repo-id lixiang/r1pro_recap_round_001_mixed \
  --fps 15
```

不要使用：

```text
--allow-dry-run
```

最终：

```text
/home/lixiang/PROJECT/RLinf/datasets/lerobot/r1pro_recap_round_001_mixed
```

当前 Round 1：

```text
18 episodes
3988 frames
15 Hz

2966 POLICY
1022 INTERVENTION
```

分类：

```text
4 pure-policy success
6 pure-policy failure

4 correction success
4 correction failure
```

---

# 11. Mixed Dataset 时间语义

```text
fps = 15
action_horizon = 50

timeline_semantics
=
active_control_segments_concat
```

同一 active-control segment：

```text
Δt ≈ 66.667 ms
```

Mode 0 / Mode 2 等待：

```text
不作为训练 frame
```

LeRobot：

```text
frame_index = 0,1,2,...

timestamp
=
frame_index / 15
```

保存：

```text
intervention_flag
action_source
source_segment_index
```

语义：

```text
action_source = 0
→ POLICY

action_source = 1
→ INTERVENTION
```

---

# 12. 绘制 Action / State 曲线

当前脚本：

```text
myscripts/lerobots_tools/plot_recap_dataset_by_category.py
```

推荐使用交互式网页：

```bash
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

python myscripts/lerobots_tools/plot_recap_dataset_by_category.py \
  --root /home/lixiang/PROJECT/RLinf/datasets/lerobot/r1pro_recap_round_001_mixed \
  --out-dir /home/lixiang/PROJECT/RLinf/analysis/recap_round_001_action_report \
  --interactive-only \
  --interactive-default-group-size 1 \
  --interactive-group-sizes 1,5,10,20 \
  --open-html
```

当前已经验证：

```text
18 episodes
3988 frames

success:
4 episodes / 832 frames

failure:
6 episodes / 735 frames

correction:
8 episodes / 2421 frames

correction success = 4
correction failure = 4
```

可以查看：

```text
Success
Failure
Correction

Correction Success
Correction Failure

20D Action
20D State

单 episode
多 episode

Action / State overlay
```

输出：

```text
analysis/recap_round_001_action_report/
├── episode_manifest.csv
└── plots/
    └── interactive_recap_categories.html
```

---

# 13. Episode 三相机 + Action / State 同步回放

脚本：

```text
myscripts/lerobots_tools/replay_recap_episode_visualizer.py
```

运行：

```bash
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

python myscripts/lerobots_tools/replay_recap_episode_visualizer.py \
  --root /home/lixiang/PROJECT/RLinf/datasets/lerobot/r1pro_recap_round_001_rtc_new \
  --episode-index 4 \
  --rate 1 \
  --dim 3
```

当前已验证可以正常识别并播放：

```text
episode_000004
Correction / Success

episode_000005
Correction / Success

...
```

界面显示：

```text
cam_high
cam_left_wrist
cam_right_wrist

episode index
episode category

POLICY / INTERVENTION

frame
time
rate

Action
State

右下角完整 Action / State 曲线
POLICY / INTERVENTION timeline
当前 frame 游标
```

颜色：

```text
橙黄
→ Action

绿色
→ State

粉紫色背景
→ INTERVENTION 区域

底部 POLICY 区域
→ POLICY

底部粉紫色
→ INTERVENTION

白色竖线
→ 当前 frame
```

### Terminal 命令

```text
h
→ help

ls
→ episode list

p
→ pause/resume

n
→ next episode

b
→ previous episode

g 6
→ episode_index=6

i 6
→ list index=6

rate 0.5
rate 1
rate 2

dim 3

dim right_arm_j3

seek 550

r
→ replay

s
→ stop

q
→ quit
```

窗口快捷键：

```text
P / Space → pause
J / K     → previous / next frame
[ / ]     → previous / next dimension
N / B     → next / previous episode
R         → replay
S         → stop
Q / Esc   → quit
```

---

# 14. Correction-only SFT 当前状态

当前仓库已经全局检查：

```text
finalize_correction_sft_dataset.py
```

**不存在。**

因此目前不要再执行旧文档里的：

```text
python toolkits/recap_r1pro/finalize_correction_sft_dataset.py
```

这不是当前可执行流程。

如果后续需要：

```text
Correction SFT baseline
Human intervention BC baseline
```

再单独实现 converter。

当前正式 RECAP：

```text
不需要 correction-only dataset。
```

---

# 15. Training Step 1：Compute Returns

正式 dataset：

```text
/home/lixiang/PROJECT/RLinf/datasets/lerobot/r1pro_recap_round_001_mixed
```

奖励：

```text
普通 step
reward = -1

Success terminal
reward = 0

Failure terminal
reward = -300

gamma = 1.0
```

正式 tag：

```text
round_001_mixed
```

运行模板：

```bash
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

bash examples/offline_rl/advantage_labeling/recap/process/run_compute_returns.sh \
  recap_compute_returns \
  data.tag=round_001_mixed \
  data.failure_reward=-300.0 \
  data.gamma=1.0 \
  data.train_data_paths.0.dataset_path=/home/lixiang/PROJECT/RLinf/datasets/lerobot/r1pro_recap_round_001_mixed \
  data.train_data_paths.0.type=rollout \
  data.train_data_paths.0.weight=1.0
```

输出应位于 dataset：

```text
meta/
└── returns_round_001_mixed.parquet
```

注意：

```text
之前 14 episode autonomous-only 数据的 returns
不再作为正式 Round 1 mixed 训练结果。
```

---

# 16. Training Step 2：Value Model SFT

流程：

```text
image + state + prompt
        ↓
Value Model
        ↓
V(o_t)
        ↓
拟合 return
```

当前 R1 Pro：

```text
robot_type = r1pro
model_type = pi05

action_horizon = 50
action_dim = 32
```

Value：

```text
freeze VLM
训练 Value Expert
```

环境：

```bash
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=0

export RLINF_SIGLIP_PATH=/home/lixiang/PROJECT/RLinf/checkpoints/recap/siglip2-so400m-patch14-224

export RLINF_GEMMA3_PATH=/home/lixiang/PROJECT/RLinf/checkpoints/recap/gemma-3-270m
```

训练模板：

```bash
bash examples/offline_rl/advantage_labeling/recap/run_value_sft.sh \
  <R1PRO_VALUE_CONFIG> \
  data.tag=round_001_mixed \
  data.train_data_paths.0.dataset_path=/home/lixiang/PROJECT/RLinf/datasets/lerobot/r1pro_recap_round_001_mixed \
  runner.logger.experiment_name=r1pro_value_sft_round_001_mixed \
  runner.max_steps=<VALUE_TRAIN_STEPS> \
  runner.save_interval=<VALUE_SAVE_INTERVAL> \
  actor.optim.total_training_steps=<VALUE_TRAIN_STEPS>
```

正式训练前需要冻结：

```text
VALUE_TRAIN_STEPS
VALUE_SAVE_INTERVAL
batch size
learning rate
```

之前：

```text
20-step Value Model
```

仅属于 smoke test。

---

# 17. Training Step 3：Compute Advantages

当前：

```text
N = 10
gamma = 1.0
positive_quantile = 0.3
```

流程：

```text
Return
+
Value Model
+
N-step bootstrap
        ↓
advantage_continuous
        ↓
quantile threshold
        ↓
threshold_positive
```

R1 Pro intervention 额外规则：

```text
final_advantage
=
threshold_positive
OR
intervention_flag
```

也就是：

```text
intervention frame
→ binary advantage 强制 True
```

但是：

```text
advantage_continuous
```

保持原始 Value/TD 计算结果，不进行伪造修改。

Tag：

```text
round_001_mixed_N10_q30
```

运行：

```bash
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=0

export RLINF_SIGLIP_PATH=/home/lixiang/PROJECT/RLinf/checkpoints/recap/siglip2-so400m-patch14-224

export RLINF_GEMMA3_PATH=/home/lixiang/PROJECT/RLinf/checkpoints/recap/gemma-3-270m

VALUE_CKPT=<正式 Value Model checkpoint>

bash examples/offline_rl/advantage_labeling/recap/process/run_compute_advantages.sh \
  recap_compute_advantages \
  --nproc 1 \
  advantage.value_checkpoint="$VALUE_CKPT" \
  advantage.returns_tag=round_001_mixed \
  advantage.tag=round_001_mixed_N10_q30 \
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
  data.train_data_paths.0.dataset_path=/home/lixiang/PROJECT/RLinf/datasets/lerobot/r1pro_recap_round_001_mixed \
  data.train_data_paths.0.robot_type=r1pro \
  data.train_data_paths.0.type=rollout \
  data.train_data_paths.0.weight=1.0 \
  data.advantage_lookahead_step=10 \
  data.gamma=1.0
```

---

# 18. Advantage 正式检查

CFG 训练前：

```bash
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

python myscripts/training_tools/validate_recap_intervention_advantages.py \
  --dataset /home/lixiang/PROJECT/RLinf/datasets/lerobot/r1pro_recap_round_001_mixed \
  --advantage-tag round_001_mixed_N10_q30 \
  --dataset-type rollout
```

必须满足：

```text
intervention_flag=True
        ↓
advantage=True
```

以及：

```text
intervention_negative_frames = 0
```

同时：

```text
advantage_continuous
```

不能被 forced-positive 覆盖。

---

# 19. Training Step 4：CFG Policy Optimization

CFG actor 起点：

```text
/home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500
```

当前配置：

```text
config_name = pi05_r1pro

train_expert_only = true

cfgrl_guidance_scale = 1.0

unconditional_prob = 0.1

guidance_type = positive

positive_only_conditional = true
```

即：

```text
PaliGemma VLM
→ freeze

Action Expert
→ train
```

环境：

```bash
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=0

export PYTHONDONTWRITEBYTECODE=1

export PYTHONPATH="/home/lixiang/PROJECT/RLinf/myscripts/vendor${PYTHONPATH:+:$PYTHONPATH}"

export XDG_CACHE_HOME=/home/lixiang/PROJECT/RLinf/.cache
export HF_HOME=/home/lixiang/PROJECT/RLinf/.cache/huggingface
export TRANSFORMERS_CACHE=/home/lixiang/PROJECT/RLinf/.cache/transformers
```

训练模板：

```bash
bash examples/offline_rl/policy_optimization/cfg_rl/run_cfg_rl.sh \
  cfg_rl_openpi \
  runner.max_epochs=1 \
  runner.max_steps=<CFG_TRAIN_STEPS> \
  runner.val_check_interval=-1 \
  runner.save_interval=<CFG_SAVE_INTERVAL> \
  data.num_workers=0 \
  data.advantage_tag=round_001_mixed_N10_q30 \
  data.balance_dataset_weights=true \
  data.train_data_paths.0.dataset_path=/home/lixiang/PROJECT/RLinf/datasets/lerobot/r1pro_recap_round_001_mixed \
  data.train_data_paths.0.type=rollout \
  data.train_data_paths.0.weight=1.0 \
  actor.micro_batch_size=<MICRO_BATCH> \
  actor.global_batch_size=<GLOBAL_BATCH> \
  actor.model.model_path=/home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500 \
  actor.model.openpi.config_name=pi05_r1pro \
  actor.model.openpi.train_expert_only=true \
  actor.model.openpi.cfgrl_guidance_scale=1.0 \
  actor.model.openpi.unconditional_prob=0.1 \
  actor.model.openpi.guidance_type=positive \
  actor.model.openpi.positive_only_conditional=true \
  actor.fsdp_config.use_orig_params=true \
  actor.optim.lr_warmup_steps=<WARMUP_STEPS> \
  actor.optim.total_training_steps=<CFG_TRAIN_STEPS>
```

正式实验还需要冻结：

```text
CFG_TRAIN_STEPS
CFG_SAVE_INTERVAL
MICRO_BATCH
GLOBAL_BATCH
WARMUP_STEPS
learning rate
```

---

# 20. CFG v1 → Round 2

```text
Round 1 mixed dataset
        ↓
Returns
        ↓
Value SFT
        ↓
Advantages
        ↓
CFG Training
        ↓
CFG v1
        ↓
Checkpoint validation
        ↓
Policy Server 加载 CFG v1
        ↓
Round 2
```

Round 2 采集命令形式：

```bash
cd /home/lixiang/PROJECT/RLinf

PROMPT="hang the wire stripper on the wall hook" \
bash myscripts/record_tools/run_r1pro_recap_rollout.sh \
  --execute \
  --round-id 2 \
  --policy-id cfg_v1
```

必须先完成：

```text
CFG v1 training
→ checkpoint 验收
→ Policy Server 加载成功
→ 实机 inference smoke
```

之后再开始 Round 2。

---

# 21. 当前 Round 1 正式数据状态

Raw：

```text
/home/lixiang/PROJECT/RLinf/datasets/r1pro_recap/round_001
```

正式 LeRobot：

```text
/home/lixiang/PROJECT/RLinf/datasets/lerobot/r1pro_recap_round_001_mixed
```

当前：

```text
18 episodes
3988 frames

4 pure-policy success
6 pure-policy failure

4 correction success
4 correction failure

success total = 8
failure total = 10

POLICY       = 2966
INTERVENTION = 1022
```

Temporal：

```text
formal_conversion_passed = true

fps = 15

action_horizon = 50

missing_control_ticks = 0

timeline_semantics
=
active_control_segments_concat
```

---

# 22. 当前关键源码位置

## Policy Server

```text
myscripts/inference_tools/run_r1pro_policy_server.sh
myscripts/inference_tools/serve_r1pro_policy.py
```

## 实机采集

```text
myscripts/record_tools/run_r1pro_recap_rollout.sh

myscripts/record_tools/r1pro_recap_rollout_node.py

myscripts/record_tools/episode_staging_writer.py

myscripts/record_tools/keyboard_episode_controller.py

myscripts/record_tools/recap_intervention_core.py

myscripts/record_tools/recap_vr_bridge.py
```

## Raw → LeRobot

```text
myscripts/record_tools/finalize_lerobot_dataset.py
```

## LeRobot 可视化

```text
myscripts/lerobots_tools/plot_recap_dataset_by_category.py

myscripts/lerobots_tools/replay_recap_episode_visualizer.py
```

## Advantage validation

```text
myscripts/training_tools/validate_recap_intervention_advantages.py
```

---

# 23. RECAP 训练关键源码

## Returns

```text
examples/offline_rl/advantage_labeling/recap/process/run_compute_returns.sh

examples/offline_rl/advantage_labeling/recap/process/compute_returns.py

examples/offline_rl/config/recap_compute_returns.yaml
```

## Value

```text
examples/offline_rl/advantage_labeling/recap/run_value_sft.sh

examples/offline_rl/advantage_labeling/recap/train_value.py

examples/offline_rl/config/recap_value_model_sft.yaml

rlinf/data/datasets/recap/value_dataset.py

rlinf/models/embodiment/value_model/recap/
```

## Advantages

```text
examples/offline_rl/advantage_labeling/recap/process/run_compute_advantages.sh

examples/offline_rl/advantage_labeling/recap/process/compute_advantages.py

examples/offline_rl/advantage_labeling/recap/process/relabel_advantages.py

examples/offline_rl/config/recap_compute_advantages.yaml

rlinf/algorithms/offline/process/recap_intervention.py
```

## CFG

```text
examples/offline_rl/policy_optimization/cfg_rl/run_cfg_rl.sh

examples/offline_rl/policy_optimization/cfg_rl/train_cfg.py

examples/offline_rl/config/cfg_rl_openpi.yaml

rlinf/data/datasets/recap/cfg_model.py

rlinf/workers/sft/fsdp_cfg_worker.py

rlinf/models/embodiment/openpi_cfg/openpi_cfg_action_model.py

rlinf/models/embodiment/openpi_cfg/r1pro_policy_adapter.py

rlinf/models/embodiment/openpi_cfg/cfg_rtc_sampler.py
```

---

# 24. 当前必须遵守的实验规则

```text
1. 同一个 round 内不能更换 rollout policy。

2. Policy 更新后必须开始新的 round。

3. Raw accepted 数据不可手工修改。

4. Raw 数据统一放：
   datasets/r1pro_recap/

5. LeRobot 数据统一放：
   datasets/lerobot/

6. 正式 RECAP 使用 mixed dataset。

7. Correction episode 保留完整：
   POLICY → INTERVENTION → POLICY。

8. Mode 0 / Mode 2 等待阶段不进入 dataset。

9. intervention_action 是完整真实 20D absolute target。

10. intervention frame：
    intervention_flag=True
    action_source=1

11. POLICY frame：
    intervention_flag=False
    action_source=0

12. intervention frame：
    binary advantage 强制 positive。

13. advantage_continuous：
    不因为 forced-positive 而修改。

14. S/F 是 ground-truth outcome。

15. Advantage 不能修改 S/F。

16. H50 可以跨 POLICY / INTERVENTION source boundary。

17. 当前不存在正式 correction-only SFT converter。

18. 旧 autonomous-only 14 episode 结果
    不作为当前 Round 1 mixed 正式结果。

19. 之前 20-step Value / CFG
    仅为 pipeline smoke test。

20. 正式 Value / CFG 超参数
    必须在训练前重新冻结。
```

---

# 25. 当前主线

以后直接按这条主线理解：

```text
实机采集
        ↓
datasets/r1pro_recap
        ↓
Mixed LeRobot 转换
        ↓
datasets/lerobot
        ↓
曲线检查 + Episode 回放
        ↓
Compute Returns
        ↓
Value Model
        ↓
Compute Advantages
        ↓
intervention forced-positive
        ↓
CFG Training
        ↓
CFG v1
        ↓
Round 2
```

目前**采集、目录迁移、Mixed conversion、Action/State 绘图、Episode 三相机同步播放都已经验证正常**。下一阶段真正开始正式训练前，主要还需要锁定的是：

```text
Value:
- training steps
- batch size
- learning rate
- save interval

CFG:
- training steps
- micro batch
- global batch
- learning rate
- warmup
- save interval
```

这版可以直接替换你现在 `readme/steps.md` 中对应的 RECAP R1 Pro 指令汇总。
