# RLinf / RECAP R1 Pro 实机采集与人为接管操作步骤





---

## 6. 启动 R1 Pro Policy Server


/home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500
启动服务器：

cd /home/lixiang/PROJECT/RLinf

bash toolkits/recap_r1pro/run_r1pro_policy_server.sh \
  /home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500 \
  /home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500 \
  --guidance-scale 1.0 \
  --port 8000


说明：

- 第一个路径：实际 policy 权重。
- 第二个路径：norm stats / assets。
- 当前初始 rollout policy 是 task-finetuned π0.5。
- 后续新的 RECAP round 需要把服务器 policy 换成上一轮正式 CFG checkpoint。



## 7. 启动 RECAP R1 Pro 实机采集客户端

另开终端。

首先 source ROS2 与 VR workspace：


source /opt/ros/humble/setup.bash
source /home/lixiang/PROJECT/SetFlow/r1pro_ros_ws/install/setup.bash

cd /home/lixiang/PROJECT/RLinf

PROMPT="hang the wire stripper on the wall hook" \
bash toolkits/recap_r1pro/run_r1pro_recap_rollout.sh \
  --execute \
  --round-id 1 \
  --policy-id pi05_r1pro_finetune_2500


注意：

- `--execute`：真实机器人执行。
- `--round-id`：当前 RECAP 数据采集轮次。
- `--policy-id`：这一轮固定的 rollout policy 身份。
- 同一 round 内不能更换 policy。
- 更换 policy 后必须进入新的 round。

后续示例：

```text
round_001 -> task-ft π0.5
round_002 -> CFG v1
round_003 -> CFG v2
...
```

在正式 CFG v1 还没有训练出来之前，不要提前开始 `round_002`。

---

## 8. POLICY / HUMAN 控制逻辑

### 8.1 POLICY 模式

默认状态：

```text
POLICY
  ->
π0.5 + RTC
  ->
机器人执行 action chunk
```

此时正常记录 autonomous rollout 数据。

### 8.2 人工接管：Mode 0

当 VR controller 报告：

```text
control_mode = 0
```

进入人工接管：

```text
POLICY
  ->
VR takeover
  ->
立即废弃旧 action chunk / RTC / async policy result
  ->
调用 /switch_control_mode_vr
  ->
等待 VR mode ACK
  ->
HUMAN / Mode 0
```

Mode 0 下：

```text
机器人由 VR 控制
+
持续记录：
- 三路图像
- state20
- A+ human target20
- timestamp
- control_generation
```

Mode 0 下：

```text
不运行 π0.5 inference
不记录 A-
不记录 policy action
```

### 8.3 人退出接管

当 `/vr_pose.control_mode` 回到 POLICY：

```text
HUMAN
  ->
POLICY mode request
  ->
再次清空旧 policy state
  ->
等待 POLICY ACK
  ->
使用 ACK 后的新 observation
  ->
fresh π0.5 inference
  ->
新的 H50
  ->
继续 POLICY
```

绝不会继续执行接管前剩余的旧 action chunk。

---

## 9. Episode 键盘协议

### 9.1 无人工接管的 autonomous episode

必须有最终任务结果：

```text
S = success
F = failure
```

`S/F` 只负责标记任务最终结果。

然后：

```text
R = 结束本次 attempt，并执行机器人 reset
```

reset 完成后：

```text
A = accept
D = discard
Q = discard 当前 attempt 并退出采集
```

典型自主成功：

```text
S
R
A
```

保存到：

```text
accepted/success/episodeXXX
```

典型自主失败：

```text
F
R
A
```

保存到：

```text
accepted/failure/episodeXXX
```

不想保留：

```text
S/F
R
D
```

进入：

```text
discarded/episodeXXX
```

---

## 10. 有人工接管的 correction episode

只要一个 episode 中发生过一次有效 Mode 0：

```text
has_intervention = true
```

该 episode 就不再作为 autonomous success/failure rollout。

此时 `S/F` 不是 RECAP rollout 训练所必须的。

核心操作：

```text
人工接管并完成纠错
R
A
```

进入：

```text
accepted/correction/episodeXXX
```

如果这次纠错质量不好：

```text
人工接管
R
D
```

则整个 attempt 进入：

```text
discarded/episodeXXX
```

注意：

- correction episode 即使最终任务成功，也不计入 autonomous success。
- correction episode 即使最终任务失败，也不会作为 autonomous failure rollout。
- `A` 表示认可本次 correction 数据质量。
- `D` 表示整次 attempt 丢弃。

---

## 11. R reset 行为

按：

```text
R
```

后：

```text
立即禁止 policy publish
清空旧 policy chunk / RTC / async 状态
```

然后机器人进行约 3 秒 reset。

当前 reset 目标：

```text
left arm:
[0.25, 0, 0, -2.018, 0, 0, 0]

right arm:
[0.25, 0, 0, -2.018, 0, 0, 0]

left gripper:
100

right gripper:
100
```

reset 发布频率：

```text
20 Hz
```

持续时间：

```text
3 s
```

reset 期间不进行 policy inference 和正式 episode recording。

reset 完成后仍保持 policy blocked，等待：

```text
A / D / Q
```

完成 disposition 后再回到 READY。

---

## 12. Raw 数据目录结构

每个 round：

```text
/home/lixiang/PROJECT/RLinf/rollouts/r1pro_recap/round_XXX/
```

目录：

```text
round_XXX/
├── round_manifest.json
│
├── accepted/
│   ├── success/
│   │   ├── episode000/
│   │   ├── episode001/
│   │   └── ...
│   │
│   ├── failure/
│   │   ├── episode000/
│   │   ├── episode001/
│   │   └── ...
│   │
│   └── correction/
│       ├── episode000/
│       ├── episode001/
│       └── ...
│
└── discarded/
    ├── episode000/
    ├── episode001/
    └── ...
```

四个目录分别独立编号。

例如：

```text
success/episode000
success/episode001

failure/episode000

correction/episode000
correction/episode001
correction/episode002
```

下一条分别为：

```text
success     -> episode002
failure     -> episode001
correction  -> episode003
```

---

## 13. Autonomous rollout 数据分流

只有：

```text
has_intervention = false
```

的 episode 才允许成为正式 autonomous rollout。

因此：

```text
accepted/success
+
accepted/failure
```

转换后：

```text
r1pro_recap_round_XXX
```

作为：

```yaml
type: rollout
```

使用。

后续：

```text
Compute Returns
  ->
Value Model SFT
  ->
Compute Advantages
  ->
CFG Policy Optimization
```

---

## 14. Correction SFT 数据分流

有人工 intervention 且按 `A` 的 episode：

```text
accepted/correction
```

只读取其中 Mode 0 的 human correction segment。

每个 correction segment 作为一个独立 SFT trajectory。

训练数据：

```text
observation:
- cam_high
- cam_left_wrist
- cam_right_wrist
- state20

action:
- A+ absolute target20
```

不包含：

```text
A-
policy action
shadow inference
```

后续转换成：

```text
r1pro_correction_sft_round_XXX
```

并作为：

```yaml
type: sft
```

使用。

Correction snippet 不进入：

```text
Compute Returns
Value Model
Advantage
```

因为它不是一个完整 autonomous task trajectory。

---

## 15. Autonomous rollout 转换

示例 Round 1：

```bash
cd /home/lixiang/PROJECT/RLinf
```

正式转换时输入当前 round 的：

```text
rollouts/r1pro_recap/round_001/accepted
```

使用：

```bash
python3 toolkits/recap_r1pro/finalize_lerobot_dataset.py \
  --input /home/lixiang/PROJECT/RLinf/rollouts/r1pro_recap/round_001/accepted \
  --output /home/lixiang/PROJECT/RLinf/rollouts/lerobot/r1pro_recap_round_001 \
  --repo-id lixiang/r1pro_recap_round_001 \
  --fps 15
```

正式转换默认拒绝：

```text
dry-run episode
has_intervention = true 的 episode
```

不要在正式数据转换中使用：

```text
--allow-dry-run
```

---

## 16. Correction SFT 转换

使用专用 converter：

```bash
cd /home/lixiang/PROJECT/RLinf
```

示例：

```bash
python3 toolkits/recap_r1pro/finalize_correction_sft_dataset.py \
  --input /home/lixiang/PROJECT/RLinf/rollouts/r1pro_recap/round_001/accepted/correction \
  --output /home/lixiang/PROJECT/RLinf/rollouts/lerobot/r1pro_correction_sft_round_001 \
  --repo-id lixiang/r1pro_correction_sft_round_001 \
  --fps 15
```

转换原则：

```text
一个 Mode 0 correction segment
=
最终 SFT dataset 中的一个 episode
```

如果同一个真实 episode 有两次人工接管：

```text
segment_000
segment_001
```

则最终生成两个独立 SFT episode，不能跨 POLICY 段拼接。

---

## 17. 当前 Round 管理规则

Round 由 rollout policy 版本定义，而不是由程序启动次数定义。

因此：

```text
多次启动采集程序
+
使用同一个 policy checkpoint
=
仍属于同一个 round
```

只有 policy 更新后才进入下一轮：

```text
Round 1 data
  ->
Value / Advantage / CFG
  ->
CFG v1
  ->
Round 2 rollout
  ->
CFG v2
  ->
Round 3 rollout
```

同一个 round 的 `round_manifest.json` 固定：

```text
round_id
policy_id
prompt
```

如果同一 round 中修改 policy/prompt，应停止并使用新的 round ID。

---

## 18. 当前正式 RECAP 数据流

```text
                R1 Pro Round N
                     |
              current policy
                     |
        +------------+------------+
        |                         |
pure autonomous             human intervention
        |                         |
S/F -> R -> A              Mode 0 -> R -> A
        |                         |
        v                         v
accepted/success|failure    accepted/correction
        |                         |
        v                         v
rollout LeRobot             correction SFT
        |                         |
Return -> Value -> Adv            |
        |                         |
        +------------+------------+
                     |
                CFG training
                     |
                new policy
                     |
                  Round N+1
```

---

## 19. 当前关键源码

```text
/home/lixiang/PROJECT/RLinf/toolkits/recap_r1pro/r1pro_recap_rollout_node.py

/home/lixiang/PROJECT/RLinf/toolkits/recap_r1pro/episode_staging_writer.py

/home/lixiang/PROJECT/RLinf/toolkits/recap_r1pro/keyboard_episode_controller.py

/home/lixiang/PROJECT/RLinf/toolkits/recap_r1pro/recap_intervention_core.py

/home/lixiang/PROJECT/RLinf/toolkits/recap_r1pro/recap_vr_bridge.py

/home/lixiang/PROJECT/RLinf/toolkits/recap_r1pro/finalize_lerobot_dataset.py

/home/lixiang/PROJECT/RLinf/toolkits/recap_r1pro/finalize_correction_sft_dataset.py
```

---

## 20. 当前注意事项

1. 使用真实 R1 Pro + VR 人工接管前，必须 source：

```bash
source /opt/ros/humble/setup.bash
source /home/lixiang/PROJECT/SetFlow/r1pro_ros_ws/install/setup.bash
```

2. Mode 0 下只保存 A+，不运行 shadow π0.5。

3. 有 intervention 的 episode 不允许进入 autonomous Return / Advantage 数据。

4. `A` 是“接受数据”，不是 success。

5. `S/F` 是 autonomous rollout 的任务结果。

6. `D` 表示整次 attempt 丢弃。

7. `R` 表示结束当前 attempt 并做 3 秒物理 reset。

8. 当前代码第一次实机使用前，应先进行一轮短 smoke test：

```text
POLICY
 ->
Mode 0 HUMAN
 ->
POLICY
 ->
R
 ->
A/D
```

确认：

```text
- policy 在 Mode 0 下完全停止 publish
- A+ 能稳定组成合法 20D
- Mode 0 期间不触发 policy inference
- 人退出后重新 fresh inference
- reset 同时作用于双臂和双夹爪
- A/D 分流目录正确
- episode000/001 编号正确
```
