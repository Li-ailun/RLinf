# 2500 剥线钳：录制数据转换为 LeRobot v2.1（20D）

对应模型 `pi05_r1pro_finetune_2500`，任务 `hang the wire stripper on the wall hook`。

输入目录对应[2500 推理与录制说明](../推理功能.md/01_pi05_r1pro_finetune_2500_20d.md)中显式设置的 `ROLLOUT_ROOT`。输出动作/状态顺序为右臂 7、右夹爪 1、左臂 7、左夹爪 1、腰部 4。

## 第 1 轮转换指令

仅在录制完成且输出目录尚不存在时执行。如果已经转换成功，直接使用现有输出进行可视化，不要重复转换到同一目录。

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
- 其他轮次同步修改 input、output、repo-id 中的 `001`；自定义过 `ROLLOUT_ROOT` 时，input 改为实际目录。不要将不同模型/任务混为同一数据集。
- `--image-storage video` 导出轻量化 LeRobot v2.1：三路图像存为 AV1 MP4，数值和标签存入 Parquet。视频压缩有损，但不量化 state/action，也不删除原始 JPEG＋JSONL；不传此参数则默认 image 存储。
- 保留 task、`is_success`、`done`、`intervention_flag`、`action_source` 和 episode/frame 时序索引。模型输出/训练 horizon 仍为 50，不等于实机每轮消费长度。
- 输出目录必须尚不存在；脚本拒绝覆盖，包括失败转换留下的不完整输出。重试使用新的 output 和 repo-id，不要直接删除原始采集数据。
- 正式转换不要添加 `--allow-dry-run` 或 `--allow-temporal-gaps`。若校验失败，保留完整日志排查，不绕过数据质量检查。
- `--repo-id` 是本地数据集标识；命令不上传数据，也不自动计算 returns/advantages 或训练模型。
- 转换后按[LeRobot 数据集可视化说明](../lerobot数据集可视化功能.md/01_pi05_r1pro_finetune_2500_20d.md)查看动作、状态、VR 接管及视频。

2026-12-07：从原合并说明拆分；本次仅整理文档，未执行转换。
