# 2500 剥线钳：录制数据转换为 LeRobot v2.1（20D）

对应模型 `pi05_r1pro_finetune_2500`，任务 `hang the wire stripper on the wall hook`。

输入目录对应[2500 推理与录制说明](../推理功能.md/01_pi05_r1pro_finetune_2500_20d.md)中显式设置的 `ROLLOUT_ROOT`。输出动作/状态顺序为右臂 7、右夹爪 1、左臂 7、左夹爪 1、腰部 4。

## 第 1 轮转换指令

停止录制后执行。首次运行创建数据集；在同一采集轮、同一 policy 下补录后，仍运行原命令，不加新参数、不换输出目录。兼容的既有数据集只追加新的 accepted episode，原编号和媒体不变；无新增时不改动数据集。

```bash
cd /home/lixiang/PROJECT/RLinf

.venv/bin/python myscripts/record_tools/finalize_lerobot_dataset.py \
  --input datasets/r1pro_recap_2500_20d/round_001/accepted \
  --output datasets/lerobot/r1pro_recap_2500_20d_round_001 \
  --repo-id lixiang/r1pro_recap_2500_20d_round_001 \
  --action-layout 20d \
  --image-storage video \
  --fps 15 \
  --image-writer-threads 8
```

## 注意事项

- 在训练工作站执行，不是在机器人 SSH 终端。先完成最后一条 episode 的 S/F、R 复位、A 保留并结束采集。无需启动 ROS、模型服务或激活 OpenPI 环境。
- input 指向整轮 `accepted/`，读取普通 `success/`、`failure/` 和 `correction/success/`、`correction/failure/`；不包含 `discarded/` 及未完成的 `.partial/`。
- `--round-id 1` 是采集端首轮约定，对应 `round_001`，不是训练次数。第一次训练可用这轮的数据；算 returns、训练 Value 或算 advantages 前先冻结该轮。若下一轮改用训练出的 CFGv1 采集，使用 `--round-id 2` 和新的 `--policy-id`，同步修改 input、output、repo-id 中的 `001`。
- 自定义过 `ROLLOUT_ROOT` 时，input 指向实际目录；续转必须保持同一原始目录、repo-id、布局、存储模式、FPS、H50 和质量阈值。不同 ROOT 不会自动合并。请保留已导出的原始 episode：续转会读原文件校验 SHA-256，但不会重编码旧媒体。
- `--image-storage video` 导出轻量化 LeRobot v2.1：三路图像存为 AV1 MP4，数值和标签存入 Parquet。视频压缩有损，但不量化 state/action，也不删除原始 JPEG＋JSONL；不传此参数则默认 image 存储。
- 保留 task、`is_success`、`done`、`intervention_flag`、`action_source` 和 episode/frame 时序索引。模型输出/训练 horizon 仍为 50，不等于实机每轮消费长度。
- 转换时停止训练和回放。失败不会公布半成品或覆盖旧成品，排除问题后可用原命令重试。未知或不完整的既有输出会被拒绝；不要删除旧成品来尝试续转。
- 已有 returns/advantages 等派生标签时，有新增也不允许追加；确需纳入新数据，请用新 output 和 repo-id 重新导出并重算标签。见[增量校验与发布说明](../../toolkits/recap_r1pro/DUAL_INTERFACE.md#导出lerobot-v21)。
- 正式转换不要添加 `--allow-dry-run` 或 `--allow-temporal-gaps`。若校验失败，保留完整日志排查，不绕过数据质量检查。
- `--repo-id` 是本地数据集标识；命令不上传数据，也不自动计算 returns/advantages 或训练模型。
- 转换后按[LeRobot 数据集可视化说明](../lerobot数据集可视化功能.md/01_pi05_r1pro_finetune_2500_20d.md)查看动作、状态、VR 接管及视频。

2026-12-07：从原合并说明拆分；本次仅整理文档，未执行转换。

2026-12-08：补充同轮增量转换与训练前冻结说明；未对正式数据执行转换。
