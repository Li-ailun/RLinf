# 2500 剥线钳：录制数据转换为 LeRobot v2.1（20D）

对应模型 `pi05_r1pro_finetune_2500`，任务 `hang the wire stripper on the wall hook`。

输入目录对应[2500 推理与录制说明](../推理功能.md/01_pi05_r1pro_finetune_2500_20d.md)中显式设置的 `ROLLOUT_ROOT`。输出动作/状态顺序为右臂 7、右夹爪 1、左臂 7、左夹爪 1、腰部 4。

## 第 1 轮转换指令

停止录制后执行。首次运行创建数据集；在同一采集轮、同一 policy 下补录后，仍运行原命令，不加新参数、不换输出目录。兼容的既有数据集只追加新的 accepted episode，原编号和媒体不变；无新增时不改动数据集。

下面的命令默认启用永久删源。要保留所有原始回合，请在运行前追加 `--on-temporal-jitter error`。

```bash
cd /home/lixiang/PROJECT/RLinf

.venv/bin/python myscripts/record_tools/finalize_lerobot_dataset.py \
  --input datasets/r1pro_recap_2500_20d/round_001/accepted \
  --output datasets/lerobot/r1pro_recap_2500_20d_round_001 \
  --repo-id lixiang/r1pro_recap_2500_20d_round_001 \
  --action-layout 20d \
  --image-storage video \
  --fps 15 \
  --image-writer-threads 8 \
  --image-queue-size 16
```

## 注意事项

- 在训练工作站执行，不是在机器人 SSH 终端。先完成最后一条 episode 的 S/F、R 复位、A 保留并结束采集。无需启动 ROS、模型服务或激活 OpenPI 环境。
- input 指向整轮 `accepted/`，读取普通 `success/`、`failure/` 和 `correction/success/`、`correction/failure/`；不包含 `discarded/` 及未完成的 `.partial/`。
- `--round-id 1` 是采集端首轮约定，对应 `round_001`，不是训练次数。第一次训练可用这轮的数据；算 returns、训练 Value 或算 advantages 前先冻结该轮。若下一轮改用训练出的 CFGv1 采集，使用 `--round-id 2` 和新的 `--policy-id`，同步修改 input、output、repo-id 中的 `001`。
- 自定义过 `ROLLOUT_ROOT` 时，input 指向实际目录；续转必须保持同一原始目录、repo-id、布局、存储模式、FPS、H50 和质量阈值。不同 ROOT 不会自动合并。请保留已导出的原始 episode：续转会读原文件校验 SHA-256，但不会重编码旧媒体。
- `--image-storage video` 导出轻量化 LeRobot v2.1：三路图像存为 AV1 MP4，数值和标签存入 Parquet。视频压缩有损，不量化 state/action；合格原始 JPEG＋JSONL 保留，不传此参数则默认 image 存储。
- **导出尺寸沿用 OpenPI。** 头部相机固定为 640×360，左、右腕相机各为 640×480（宽×高）。导出时按 RGB 处理图像；先检查原图尺寸，已匹配的帧不缩放，只有宽高比一致、尺寸不同的帧才用 Pillow LANCZOS 等比例缩放。保留完整视野和物体的相对位置、形状，不裁剪、不补边、不拉伸。头部不是 16:9 或腕部不是 4:3 时，预检报错并保留原始数据。16D、20D 以及 `image`、`video` 均适用；缩放只影响导出，不改写原始 JPEG 或 JSONL。
- 若输入比目标尺寸更小，也会等比放大到固定尺寸，但不会增加真实细节；当前头部 1920×1080 输入则是等比缩小。
- 已有输出的三路尺寸须符合上述规格；即使没有新增回合，尺寸不符也会报错。转换器不会覆盖或自动重编码旧数据集；需要固定尺寸版本时，从保留的原始数据重新导出到新的 `--output`。
- 保留 task、`is_success`、`done`、`intervention_flag`、`action_source` 和 episode/frame 时序索引。模型输出/训练 horizon 仍为 50，不等于实机每轮消费长度。
- 转换时停止录制、训练和回放。逐 episode 保存，看到 `[COMMITTED]` 就已提交；后面出错不清理前面成果。重跑原命令只转换未提交项，不重排已有 LeRobot 编号；未知或不完整的旧输出仍拒绝续转。
- **先预检，再删源。** 对所有新回合检查数据和时序，用 Pillow 完整解码每张原图，核对所有待删目录的身份和内容指纹后，才开始删除。原图尺寸与目标尺寸不同不是删源理由。有待删项时，续转 video 还会检查既有 MP4 的视频头、帧数和分辨率，不会逐帧扫描既有视频的内容损坏。
- **默认只永久删除符合条件的未导出真实执行回合。** 15 Hz 同源实际间隔减去约 66.667 ms 的目标周期，所得正向偏差须同时大于 35 ms 和 `--temporal-max-jitter-ms` 校验阈值；所有超限间隔都必须符合此条件。将阈值调到 35 ms 以下不会扩大删除范围：仅超过较严阈值、但未超过 35 ms 的回合报错并保留原件。切换等待、过短间隔、坏图、标签、磁盘或编码错误不授权删源。删除整个源目录，其他源编号不改，LeRobot 连续编号；输出同级 `.<输出目录名>.rejected_episodes.jsonl` 留下审计，但不能恢复原件。
- CLI 串行逐回合启动新工作进程；图片队列默认最多等待 16 张，满时阻塞，写图默认 8 线程（`0` 为同步）。每条成功写出会打印工作进程 PID 和峰值 RSS。AV1 保留 `yuv420p / CRF30 / GOP2`，SVT 的 `lp=2` 是编码并行级别，并非两条操作系统线程。队列上限不是整个进程的内存配额；超长回合、编码缓存、磁盘不足或系统故障仍可能导致失败。
- 已有 returns/advantages 等派生标签时，有新增也不允许追加；确需纳入新数据，请用新 output 和 repo-id 重新导出并重算标签。见[增量校验与发布说明](../../toolkits/recap_r1pro/DUAL_INTERFACE.md#导出lerobot-v21)。
- 正式转换不要添加 `--allow-dry-run` 或 `--allow-temporal-gaps`。若校验失败，保留完整日志排查，不绕过数据质量检查。
- `--repo-id` 是本地数据集标识；命令不上传数据，也不自动计算 returns/advantages 或训练模型。
- 转换后按[LeRobot 数据集可视化说明](../lerobot数据集可视化功能.md/01_pi05_r1pro_finetune_2500_20d.md)查看动作、状态、VR 接管及视频。

2026-12-07：从原合并说明拆分；本次仅整理文档，未执行转换。

2026-12-08：补充同轮增量转换与训练前冻结说明；未对正式数据执行转换。

2026-12-10：逐 episode 提交/续转、默认永久剔除超长间隔源 episode、有界队列与独立工作进程；本次代码测试未转换或删除正式数据。
