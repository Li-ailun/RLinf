当前正式路径是把 pure-policy success/failure 和 correction success/failure 全部转换成一个 **mixed RECAP LeRobot dataset**；correction episode 保留完整的 `POLICY → INTERVENTION → POLICY` 轨迹。当前 Round 1 已按这个协议完成转换并通过 temporal audit。

---

# RLinf / RECAP R1 Pro 实机采集、人为接管、数据可视化与训练流程

---

## 0. 总体流程

当前 R1 Pro RECAP 的正式流程：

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
        │
        ├── Mode 0 → 人工 VR 接管
        │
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
        │
        ▼
finalize_lerobot_dataset.py
        │
        ▼
Mixed LeRobot Dataset
        │
        ├── pure POLICY success
        ├── pure POLICY failure
        ├── correction success
        └── correction failure
        │
        ├───────────────┐
        ▼               ▼
Action/State曲线      Episode视频回放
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
        ├── 普通 frame：按 advantage threshold
        └── intervention frame：强制 positive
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

RECAP 正式训练主数据是 **mixed dataset**，而不是 correction-only SFT dataset。Correction-only SFT 目前保留为可选的 BC/SFT 基线或辅助实验。

---

# 1. 启动 R1 Pro Policy Server

Round 1 初始 rollout policy：

```text
/home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500
```

启动：

```bash
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

bash toolkits/recap_r1pro/run_r1pro_policy_server.sh \
  /home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500 \
  /home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500 \
  --guidance-scale 1.0 \
  --port 8000
```

两个 checkpoint 路径当前相同：

```text
第一个路径
→ policy 权重

第二个路径
→ assets / norm stats
```

当前 Round 1：

```text
policy_id = pi05_r1pro_finetune_2500
```

后续：

```text
round_001 → task-ft π0.5
round_002 → CFG v1
round_003 → CFG v2
...
```

**一个 round 内 policy 身份必须固定。** 当前代码会记录并检查 `round_id / policy_id / prompt` provenance；policy 改变后应该进入新的 round。

---

# 2. 启动 RECAP R1 Pro 实机采集客户端

ROS 环境：

```bash
source /opt/ros/humble/setup.bash
source /home/lixiang/PROJECT/SetFlow/r1pro_ros_ws/install/setup.bash
```

启动 Round 1：

```bash
cd /home/lixiang/PROJECT/RLinf

PROMPT="hang the wire stripper on the wall hook" \
bash toolkits/recap_r1pro/run_r1pro_recap_rollout.sh \
  --execute \
  --round-id 1 \
  --policy-id pi05_r1pro_finetune_2500
```

参数：

```text
--execute
    允许向真实机器人发送控制指令。

--round-id
    当前 RECAP rollout 轮次。

--policy-id
    当前 round 固定使用的 rollout policy 身份。
```

正式 CFG v1 没有完成训练、验收和部署前：

```text
不要开始 round_002
```

---

# 3. Episode 操作流程

一个 episode 的正式生命周期：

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
  ├── Mode 0 → INTERVENTION
  └── ...
  │
  │ S / F
  ▼
PAUSED
  │
  │ R
  ▼
RESETTING ≈ 3 s
  │
  ▼
AWAITING DISPOSITION
  │
  ├── A → Accept
  ├── D → Discard
  └── Q → Discard + Quit
```

其中 **S/F 是真正的 episode 边界**。按下后停止继续记录新的 behavior frame，之后的物理 reset 不进入训练轨迹。

### Episode 按键

```text
Enter / Space
    开始新的 episode

S
    当前 episode 最终判定为 Success

F
    当前 episode 最终判定为 Failure

R
    S/F 后执行机器人 reset，约 3 秒

A
    reset 后接受当前 episode

D
    reset 后丢弃当前 episode

Q
    reset 后丢弃当前 episode，并退出采集

Esc
    Emergency Stop
```

Reset 默认双臂目标：

```text
[0.25, 0, 0, -2.018, 0, 0, 0]
```

左右臂相同，同时复位夹爪；reset 数据**不进入训练 episode**。

---

# 4. 人工接管操作

RECAP correction 使用现有 R1 Pro VR 控制模式。

### POLICY → 人工接管

切换：

```text
Mode 0
```

发生 Mode 0 后：

```text
POLICY 控制立即停止
        ↓
旧 RTC / action chunk / async inference 失效
        ↓
等待 Mode 0 ACK
        ↓
等待完整且新鲜的 20D intervention_action
        ↓
开始记录 INTERVENTION frame
```

等待 VR target 的过程中：

```text
不保存 image
不保存 state
不保存 action
不增加 logical control tick
```

`intervention_action` 是完整的 R1 Pro 20D absolute target：

```text
0:7      right_arm
7        right_gripper
8:15     left_arm
15       left_gripper
16:20    torso
```

### 人工接管 → POLICY

切换：

```text
Mode 2
```

流程：

```text
停止 INTERVENTION recorder
        ↓
清空旧 policy / RTC 状态
        ↓
基于最新 observation 请求 fresh policy inference
        ↓
等待新 POLICY action ready
        ↓
重新开始 POLICY 15 Hz 记录
```

因此最终逻辑轨迹可能是：

```text
P P P P P
        │
        └── Mode 0

            等待，不记录

V V V V V V
          │
          └── Mode 2

              等待，不记录

P P P P P
```

最终训练时间轴压缩成：

```text
P P P P P | V V V V V V | P P P P P
```

没有 dummy frame，也没有 controller handoff frame。

---

# 5. Episode 分类规则

Raw accepted 数据最终分为四类：

```text
pure POLICY + S
→ accepted/success

pure POLICY + F
→ accepted/failure

存在至少一个 intervention segment + S
→ accepted/correction/success

存在至少一个 intervention segment + F
→ accepted/correction/failure
```

Correction episode **保留整个 episode**：

```text
POLICY
  ↓
INTERVENTION
  ↓
POLICY
  ↓
INTERVENTION
  ↓
POLICY
```

而不是只保留人工接管部分。

---

# 6. Raw 数据位置

Round 1：

```text
/home/lixiang/PROJECT/RLinf/rollouts/r1pro_recap/round_001/
```

主要结构：

```text
round_001/
├── round_manifest.json
├── accepted/
│   ├── success/
│   ├── failure/
│   └── correction/
│       ├── success/
│       └── failure/
├── discarded/
└── ...
```

Correction episode 内包含：

```text
episodeXXX/
├── manifest.json
├── frames.jsonl
├── timeline.jsonl
├── images/
└── interventions/
    ├── segment_000/
    │   ├── frames.jsonl
    │   └── images/
    ├── segment_001/
    └── ...
```

Raw 数据不要进行离线修改，正式 LeRobot 数据从这一层重新生成。

---

# 7. 正式 Mixed RECAP LeRobot 转换

这里要替换原文中的 **“Autonomous rollout 转换”**。

现在正式 converter 同时处理：

```text
pure success
pure failure
correction success
correction failure
```

Correction episode 会按 logical 15 Hz 将：

```text
POLICY / INTERVENTION / POLICY
```

拼成完整 active-control trajectory。

正式 Round 1：

```bash
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

python toolkits/recap_r1pro/finalize_lerobot_dataset.py \
  --input /home/lixiang/PROJECT/RLinf/rollouts/r1pro_recap/round_001/accepted \
  --output /home/lixiang/PROJECT/RLinf/rollouts/lerobot/r1pro_recap_round_001_mixed \
  --repo-id lixiang/r1pro_recap_round_001_mixed \
  --fps 15
```

正式数据不要使用：

```text
--allow-dry-run
```

当前 Round 1 已完成：

```text
18 episodes
3988 frames
15 Hz
2966 POLICY frames
1022 INTERVENTION frames
```

并且 temporal stitch 正式检查通过。

最终数据：

```text
/home/lixiang/PROJECT/RLinf/rollouts/lerobot/r1pro_recap_round_001_mixed
```

---

# 8. Mixed Dataset 时间语义

最终 dataset 使用：

```text
timeline_semantics = active_control_segments_concat
fps = 15
action_horizon = 50
```

同一 POLICY 或 INTERVENTION segment 内：

```text
Δt ≈ 1 / 15
   ≈ 66.667 ms
```

控制权切换期间等待：

```text
POLICY → VR
VR → POLICY
```

只进行 audit，不作为训练 frame 保存。

最终：

```text
frame_index = 0,1,2,...
timestamp = frame_index / 15
```

同时保存：

```text
intervention_flag
action_source
source_segment_index
```

其中：

```text
action_source = 0 → POLICY
action_source = 1 → INTERVENTION
```

当前 RECAP advantage 代码也会交叉检查这些字段。

---

# 9. 绘制 Action / State 曲线

使用：

```text
toolkits/recap_r1pro/plot_recap_dataset_by_category.py
```

### 推荐：交互式网页

```bash
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

python toolkits/recap_r1pro/plot_recap_dataset_by_category.py \
  --root /home/lixiang/PROJECT/RLinf/rollouts/lerobot/r1pro_recap_round_001_mixed \
  --out-dir /home/lixiang/PROJECT/RLinf/analysis/recap_round_001_action_report \
  --interactive-only \
  --interactive-default-group-size 1 \
  --interactive-group-sizes 1,5,10,20 \
  --open-html
```

该网页可以：

```text
选择 Success / Failure / Correction
选择 Correction success / failure
选择 episode
选择 20D 维度
显示 1 / 5 / 10 / 20 个 episode
显示 Action
显示 State
Action + State 双层显示
Action / State overlay
```

颜色：

```text
POLICY Action        深色
INTERVENTION Action  浅色
State                灰色
```

### 同时生成静态图

```bash
python toolkits/recap_r1pro/plot_recap_dataset_by_category.py \
  --root /home/lixiang/PROJECT/RLinf/rollouts/lerobot/r1pro_recap_round_001_mixed \
  --out-dir /home/lixiang/PROJECT/RLinf/analysis/recap_round_001_action_report \
  --plot-mode all \
  --interactive-groups \
  --open-html
```

---

# 10. Episode 三相机画面 + Action / State 同步播放

使用：

```text
toolkits/recap_r1pro/replay_recap_episode_visualizer.py
```

例如查看 `episode_index=4`：

```bash
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

python toolkits/recap_r1pro/replay_recap_episode_visualizer.py \
  --root /home/lixiang/PROJECT/RLinf/rollouts/lerobot/r1pro_recap_round_001_mixed \
  --episode-index 4 \
  --rate 1 \
  --dim 3
```

显示：

```text
cam_high
cam_left_wrist
cam_right_wrist

episode 类型
POLICY / INTERVENTION
frame
logical time
Action
State

右下角 Action / State 曲线
POLICY / INTERVENTION 时间条
当前 frame 游标
```

颜色：

```text
黄色 / 橙色曲线
→ Action

绿色曲线
→ State

粉紫色背景
→ INTERVENTION 区域

底部蓝色
→ POLICY

底部粉紫色
→ INTERVENTION

白色竖线
→ 当前播放 frame
```

该 viewer 读取 LeRobot dataset，只做可视化，不向机器人发送控制指令。

### Terminal 控制

```text
h / help
    显示帮助

ls
    显示 episode 列表

p
    pause / resume

n
    下一 episode

b
    上一 episode

g 6
    跳到 episode_index=6

i 6
    跳到 episode list index=6

rate 0.5
rate 1
rate 2
    修改播放速度

dim 3
    查看第 3 维

dim right_arm_j3
    按名字选择维度

seek 550
    跳到 frame 550 并暂停

r
    重播当前 episode

s
    stop

q
    退出
```

窗口快捷键：

```text
P / Space  pause
J / K      前后逐帧
[ / ]      上一个/下一个维度
N / B      上一个/下一个 episode
R          replay
S          stop
Q / Esc    quit
```

---

# 11. 可选：Correction-only SFT Dataset

这一部分**不是正式 RECAP 主训练路径**，但可以保留，用作：

```text
Correction SFT baseline
Human BC baseline
辅助预训练
消融实验
```

转换：

```bash
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

python toolkits/recap_r1pro/finalize_correction_sft_dataset.py \
  --input /home/lixiang/PROJECT/RLinf/rollouts/r1pro_recap/round_001/accepted/correction \
  --output /home/lixiang/PROJECT/RLinf/rollouts/lerobot/r1pro_correction_sft_round_001 \
  --repo-id lixiang/r1pro_correction_sft_round_001 \
  --fps 15
```

规则：

```text
一个 Mode 0 intervention segment
=
一个独立 SFT episode
```

例如：

```text
真实 correction episode
├── segment_000
└── segment_001
```

最终：

```text
SFT episode A ← segment_000
SFT episode B ← segment_001
```

不会把两个 intervention segment 跨中间 POLICY 段连接。

---

# 12. RECAP Training Step 1：Compute Returns

**正式训练现在必须重新基于 `r1pro_recap_round_001_mixed` 计算，不能继续使用之前 autonomous-only 14 episode 数据生成的 returns。**

当前奖励定义：

```text
普通 step reward = -1

Success episode：
terminal reward = 0

Failure episode：
terminal reward = -300

gamma = 1.0
```

这与 RLinf 当前 RECAP `compute_returns.py` 定义一致。

建议新的正式 tag 明确写 mixed，例如：

```text
RETURNS_TAG=round_001_mixed
```

命令模板：

```bash
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

bash examples/offline_rl/advantage_labeling/recap/process/run_compute_returns.sh \
  recap_compute_returns \
  data.tag=round_001_mixed \
  data.failure_reward=-300.0 \
  data.gamma=1.0 \
  data.train_data_paths.0.dataset_path=/home/lixiang/PROJECT/RLinf/rollouts/lerobot/r1pro_recap_round_001_mixed \
  data.train_data_paths.0.type=rollout \
  data.train_data_paths.0.weight=1.0
```

目标产物：

```text
r1pro_recap_round_001_mixed/
└── meta/
    └── returns_round_001_mixed.parquet
```

---

# 13. RECAP Training Step 2：Value Model SFT

流程：

```text
image + state + prompt
        ↓
Value Model
        ↓
预测 V(o_t)
        ↓
拟合 Step 1 生成的 return
```

R1 Pro 已验证配置使用：

```text
robot_type = r1pro
model_type = pi05
action_horizon = 50
action_dim = 32
```

Value 模型当前保持：

```text
freeze vision backbone
freeze VLM
训练 Value Expert
```

之前的 20-step checkpoint 只是 pipeline/smoke 验收，不应作为新的正式 Round 1 value checkpoint。已验证 ValueDataset 通过 returns tag 加载对应 sidecar。

正式运行前需要先冻结：

```text
VALUE_TRAIN_STEPS
VALUE_SAVE_INTERVAL
batch size
```

脚本入口：

```bash
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=0

export RLINF_SIGLIP_PATH=/home/lixiang/PROJECT/RLinf/checkpoints/recap/siglip2-so400m-patch14-224
export RLINF_GEMMA3_PATH=/home/lixiang/PROJECT/RLinf/checkpoints/recap/gemma-3-270m

bash examples/offline_rl/advantage_labeling/recap/run_value_sft.sh \
  <R1PRO_VALUE_CONFIG> \
  data.tag=round_001_mixed \
  data.train_data_paths.0.dataset_path=/home/lixiang/PROJECT/RLinf/rollouts/lerobot/r1pro_recap_round_001_mixed \
  runner.logger.experiment_name=r1pro_value_sft_round_001_mixed \
  runner.max_steps=<VALUE_TRAIN_STEPS> \
  runner.save_interval=<VALUE_SAVE_INTERVAL> \
  actor.optim.total_training_steps=<VALUE_TRAIN_STEPS>
```

这里先保留 `<...>`，因为**正式训练步数还没有冻结**。不要把之前 smoke 的：

```text
20 steps
```

直接复制成正式实验参数。

---

# 14. RECAP Training Step 3：Compute Advantages

当前采用：

```text
N = 10
gamma = 1.0
positive_quantile = 0.3
```

基本思想：

```text
V(o_t)
    +
未来 N-step reward
    +
V(o_{t+N})
        ↓
advantage_continuous
```

然后根据全数据 advantage 分布取正样本阈值。

对 R1 Pro intervention 数据还有一条额外规则：

```text
threshold_positive
        OR
intervention_flag
        ↓
final boolean advantage
```

即：

```text
final_advantage =
    threshold_positive OR intervention_flag
```

**`intervention_action` frame 强制作为 positive，但不会修改其真实 `advantage_continuous` 数值。**

建议：

```text
ADV_TAG=round_001_mixed_N10_q30
```

运行模板：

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
  data.train_data_paths.0.dataset_path=/home/lixiang/PROJECT/RLinf/rollouts/lerobot/r1pro_recap_round_001_mixed \
  data.train_data_paths.0.robot_type=r1pro \
  data.train_data_paths.0.type=rollout \
  data.train_data_paths.0.weight=1.0 \
  data.advantage_lookahead_step=10 \
  data.gamma=1.0
```

输出：

```text
meta/
├── advantages_round_001_mixed_N10_q30.parquet
├── advantage_intervention_audit_....json
└── mixture_config...
```

---

# 15. Advantage 标签正式检查

CFG 训练前建议强制执行：

```bash
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

python toolkits/recap_r1pro/validate_recap_intervention_advantages.py \
  --dataset /home/lixiang/PROJECT/RLinf/rollouts/lerobot/r1pro_recap_round_001_mixed \
  --advantage-tag round_001_mixed_N10_q30 \
  --dataset-type rollout
```

重点保证：

```text
每个 intervention_flag=True
    ↓
最终 advantage=True

intervention_negative_frames = 0

advantage_continuous
    ↓
保持 Value / TD 真实计算结果
```

该验证工具就是为 R1 Pro intervention-aware RECAP advantage 增加的。

---

# 16. 可选：Advantage 分布可视化

使用 RLinf 自带：

```text
examples/offline_rl/advantage_labeling/recap/process/visualize_advantage_dataset.py
```

Step 3 完成后再执行，用于检查：

```text
advantage_continuous 分布
positive threshold
positive / negative 比例
episode 内 advantage 变化
```

RLinf RECAP 官方流程本身也把这一脚本放在 Compute Advantages 之后。

---

# 17. RECAP Training Step 4：CFG Policy Optimization

CFG actor 从原 Round 1 task-ft policy 开始：

```text
/home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500
```

当前 R1 Pro CFG 约定：

```text
config_name = pi05_r1pro

train_expert_only = true

cfgrl_guidance_scale = 1.0

unconditional_prob = 0.1

guidance_type = positive

positive_only_conditional = true
```

也就是当前正式比较仍保持：

```text
PaliGemma VLM
    ↓
冻结

Action Expert
    ↓
训练
```

CFG loader 会通过 `advantage_tag` 加载：

```text
meta/advantages_<TAG>.parquet
```

进行 advantage-conditioned training。

正式命令模板：

```bash
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=0

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="/home/lixiang/PROJECT/RLinf/toolkits/recap_r1pro/vendor${PYTHONPATH:+:$PYTHONPATH}"

export XDG_CACHE_HOME=/home/lixiang/PROJECT/RLinf/.cache
export HF_HOME=/home/lixiang/PROJECT/RLinf/.cache/huggingface
export TRANSFORMERS_CACHE=/home/lixiang/PROJECT/RLinf/.cache/transformers

bash examples/offline_rl/policy_optimization/cfg_rl/run_cfg_rl.sh \
  cfg_rl_openpi \
  runner.max_epochs=1 \
  runner.max_steps=<CFG_TRAIN_STEPS> \
  runner.val_check_interval=-1 \
  runner.save_interval=<CFG_SAVE_INTERVAL> \
  data.num_workers=0 \
  data.advantage_tag=round_001_mixed_N10_q30 \
  data.balance_dataset_weights=true \
  data.train_data_paths.0.dataset_path=/home/lixiang/PROJECT/RLinf/rollouts/lerobot/r1pro_recap_round_001_mixed \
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

这里同样暂时不写死：

```text
CFG_TRAIN_STEPS
CFG_SAVE_INTERVAL
MICRO_BATCH
GLOBAL_BATCH
WARMUP_STEPS
```

因为我们之前完成的是 **CFG pipeline smoke test**，还没有冻结 Round 1 的正式训练超参数。

---

# 18. CFG v1 → Round 2

CFG v1 完成后：

```text
Round 1 mixed data
        ↓
Returns
        ↓
Value SFT
        ↓
Advantages
        ↓
CFG Training
        ↓
CFG v1 checkpoint
        ↓
checkpoint 验收 / 导出
        ↓
Policy Server 改为 CFG v1
        ↓
round_id = 2
policy_id = cfg_v1
        ↓
Round 2 rollout
```

Round 2 客户端原则上变为：

```bash
PROMPT="hang the wire stripper on the wall hook" \
bash toolkits/recap_r1pro/run_r1pro_recap_rollout.sh \
  --execute \
  --round-id 2 \
  --policy-id cfg_v1
```

但必须等：

```text
CFG v1
→ 正式 checkpoint 训练完成
→ checkpoint 格式验收
→ server 实际加载测试通过
```

之后才能开始 Round 2。

---

# 19. 当前 Round 1 正式数据状态

当前已经完成：

```text
Raw:
rollouts/r1pro_recap/round_001/accepted

Final LeRobot:
rollouts/lerobot/r1pro_recap_round_001_mixed
```

统计：

```text
18 episodes

4  pure-policy success
6  pure-policy failure

4  correction success
4  correction failure

总 success = 8
总 failure = 10

总 frames = 3988

POLICY       = 2966
INTERVENTION = 1022
```

当前 temporal report：

```text
formal_conversion_passed = true
fps = 15
action_horizon = 50
missing_control_ticks = 0
timeline = active_control_segments_concat
```



因此接下来真正进入训练时，应以：

```text
r1pro_recap_round_001_mixed
```

为 Round 1 正式 RECAP 数据，而不是之前的 autonomous-only：

```text
r1pro_recap_round_001
```

---

# 20. 当前关键采集与数据源码

### Policy Server

```text
toolkits/recap_r1pro/run_r1pro_policy_server.sh
toolkits/recap_r1pro/serve_r1pro_policy.py
```

### R1 Pro rollout

```text
toolkits/recap_r1pro/run_r1pro_recap_rollout.sh
toolkits/recap_r1pro/r1pro_recap_rollout_node.py
```

### Episode / intervention

```text
toolkits/recap_r1pro/episode_staging_writer.py
toolkits/recap_r1pro/keyboard_episode_controller.py
toolkits/recap_r1pro/recap_intervention_core.py
toolkits/recap_r1pro/recap_vr_bridge.py
```

### 数据转换

```text
toolkits/recap_r1pro/finalize_lerobot_dataset.py
toolkits/recap_r1pro/finalize_correction_sft_dataset.py
```

### 数据分析

```text
toolkits/recap_r1pro/plot_recap_dataset_by_category.py
toolkits/recap_r1pro/replay_recap_episode_visualizer.py
toolkits/recap_r1pro/validate_recap_intervention_advantages.py
```

---

# 21. RECAP 训练关键源码

### Step 1 — Returns

```text
examples/offline_rl/advantage_labeling/recap/process/run_compute_returns.sh
examples/offline_rl/advantage_labeling/recap/process/compute_returns.py
examples/offline_rl/config/recap_compute_returns.yaml
```

### Step 2 — Value Model

```text
examples/offline_rl/advantage_labeling/recap/run_value_sft.sh
examples/offline_rl/advantage_labeling/recap/train_value.py
examples/offline_rl/config/recap_value_model_sft.yaml

rlinf/data/datasets/recap/value_dataset.py
rlinf/models/embodiment/value_model/recap/
```

### Step 3 — Advantages

```text
examples/offline_rl/advantage_labeling/recap/process/run_compute_advantages.sh
examples/offline_rl/advantage_labeling/recap/process/compute_advantages.py
examples/offline_rl/advantage_labeling/recap/process/relabel_advantages.py
examples/offline_rl/config/recap_compute_advantages.yaml

rlinf/algorithms/offline/process/recap_intervention.py
```

### Step 4 — CFG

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

RLinf 仓库中 Returns → Value SFT → Advantages → CFG 的脚本入口也与这一流程一致。

---

# 22. 最重要的实验规则

```text
1. 同一个 round 内绝对不能更换 rollout policy。

2. policy 更新后必须开启新的 round。

3. Raw accepted 数据作为原始证据，不进行手工修改。

4. 正式 RECAP 使用 mixed dataset：
   pure success
   pure failure
   correction success
   correction failure

5. Correction episode 保留完整
   POLICY → INTERVENTION → POLICY
   轨迹。

6. Mode 0 / Mode 2 等待过程不进入训练 dataset。

7. intervention_action 是真实 20D absolute robot-facing target。

8. intervention frame：
   intervention_flag=True
   action_source=1

9. POLICY frame：
   intervention_flag=False
   action_source=0

10. intervention frame 只强制 binary advantage 为 positive，
    不修改 advantage_continuous。

11. S/F 是 ground-truth task outcome；
    Advantage 不能反过来修改 S/F。

12. H50 允许跨 POLICY / INTERVENTION source boundary。

13. Correction-only SFT 是可选 baseline，
    不是正式 RECAP 主训练数据。

14. 旧 14-episode autonomous-only Round1 returns/value/advantage
    不再作为当前 mixed Round1 的正式训练结果。

15. 之前 20-step Value/CFG 均属于 smoke / pipeline 验收，
    不能当作正式实验训练参数。
```

这样整个主线就已经很清楚了：

```text
实机采集
→ Mixed LeRobot
→ 数据曲线/视频检查
→ Returns
→ Value
→ Advantages + intervention forced-positive
→ CFG
→ CFG v1
→ Round 2
```

其中目前唯一还需要在真正开始正式训练前锁定的，就是 **Value Model 和 CFG 的正式训练步数、batch size、learning rate / warmup、checkpoint 保存间隔**；数据采集、接管、15 Hz 拼接、mixed conversion、曲线可视化和 episode 播放这几部分已经可以按照上面的命令作为固定流程使用。
