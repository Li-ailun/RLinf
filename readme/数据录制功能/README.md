# R1 Pro 数据录制指令

本目录只整理推理客户端的 RECAP 录制命令；先在另一个终端启动对应模型服务，等待 `Serving R1 Pro policy`，再启动录制。服务端权重、任务 prompt、16D/20D 布局和录制目录必须对应。

## 选择模型

- [2500 旧版 20D：挂剥线钳](01_pi05_r1pro_finetune_2500_20d.md)
- [7000 FP32 16D：叠盘子和杯子](02_pi05_r1pro_fp32_7000_16d.md)
- [b394-3000 FP32 16D：挂螺丝刀（当前实验）](03_pi05_r1pro_fp32_b394_3000_16d.md)

三个命令均显式关闭夹爪门控，保留现有 RTC、异步推理、交叉淡化、EMA、VR 接管和录制流程。录制端使用既有 ROS Python 与本仓库 `r1pro_ros_ws`，不需要激活 OpenPI 的虚拟环境。

## 开始前

- 使用可接收键盘输入的交互终端，确认三路相机、关节反馈和控制服务就绪。
- 文档中的 `--execute` 会向真机发布控制目标，复位也会控制机器人；现场确认安全并准备好硬件急停后再执行。
- 去掉 `--execute` 仍会连接 ROS、调用模式切换服务，不能当作纯离线或绝对无运动测试。试录须另设带 `_trial` 的 `ROLLOUT_ROOT`，不得混入正式训练数据。
- 客户端与服务端的 `--host` / `--port` 必须一致；同一机器人不要同时启动多个录制控制端。

## 键盘保存流程

1. `READY` 时按 `Enter` 或 `Space` 开始 episode。
2. 运行中按 `S` 标记成功，或按 `F` 标记失败；这一步立即封存并暂停，**还没有放进 accepted**。
3. 按 `R` 复位，等待终端显示处置提示。
4. 按 `A` 保留，按 `D` 丢弃；此时按 `Q` 是**丢弃本条并退出**。
5. A/D 后回到 `READY`，再次按 `Enter` / `Space` 才开始下一条；在 `READY` 按 `Q` 退出，不会丢弃已经 accepted 的回合。

记忆顺序：成功保留是 **S → R → A**；失败保留是 **F → R → A**。`Esc` 是软件紧急停止，不代替硬件急停；按提示复位后丢弃该条。不要用 Ctrl+C 代替正常保留流程。

复位结束提示表示既定发送周期完成，不是机械到位保证；下一条前仍需现场确认。

## VR 人工介入

先开始 episode，并让 POLICY 正常记录至少一帧，再按既有 VR 流程进入 Mode 0 接管、Mode 2 回交。接管期间停止策略推理与动作发布；只有满足 ACK 和新鲜度条件的实际 VR 目标会被录制，切换等待区间不录入。

整条仍按最终结果标 S/F：人工纠正后成功就标 S，不因发生过接管而强行标 F。若请求过接管却没有收到有效 intervention_action 帧，程序会拒绝 A 保留；应检查目标话题和控制状态，而不是绕过检查。

## 续录与下一轮

- 同一模型、同一任务继续收这一轮：重复原命令，保持 `ROLLOUT_ROOT`、`--round-id`、`--policy-id` 和 `PROMPT` 不变，保留的新 episode 会追加，不用删除旧目录。
- `--round-id 1` 对应 `round_001`，2 对应 `round_002`；这是采集批次标识，不会自动启动或限定一次训练。
- 已有轮次的 policy-id 和 prompt 受 `round_manifest.json` 校验，不能换模型后继续冒用原轮次。更换采集策略应使用新 round-id；更换任务还应使用独立数据根目录。
- 下一轮用 CFG 时，先在服务端显式加载实际 CFG checkpoint，再连接它并更新 `--policy-id`。只改 policy-id 不会切换权重，也不会自动寻找“最新模型”。16D CFG 服务入口与命令见 [NATIVE_CFG.md](../../toolkits/recap_r1pro/NATIVE_CFG.md)。

## 数据存放与转换

原始数据写到 `<ROLLOUT_ROOT>/round_NNN/`，不是直接生成 LeRobot，也不是 rosbag：

```text
round_001/
├── round_manifest.json
├── accepted/
│   ├── success/episode000/
│   ├── failure/episode000/
│   └── correction/
│       ├── success/episode000/
│       └── failure/episode000/
└── discarded/
```

上图是目录组织示例，各分类分别编号；实际是否有 episode 取决于录制结果。单条使用 `manifest.json`、`frames.jsonl`、`timeline.jsonl`、图像与介入审计文件保存原始 staging；D/Q 的丢弃回合进入 `discarded`，不是直接物理删除。

训练前从该轮整个 `accepted`（包含 correction 子目录）转换为 LeRobot v2.1，各模型文档附有对应转换链接。详细参数见[控制、录制与诊断](../推理端显式指令的功能/03_控制录制与诊断.md)和[夹爪门控说明](../推理端显式指令的功能/01_夹爪门控.md)。
