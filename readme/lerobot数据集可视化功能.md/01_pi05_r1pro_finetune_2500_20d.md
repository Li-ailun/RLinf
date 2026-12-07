# 2500 剥线钳（20D）：LeRobot 数据集可视化

在训练工作站 `/home/lixiang/PROJECT/RLinf` 执行，使用 RLinf 的 `.venv`。无需启动 ROS、模型服务或连接机器人；输入必须是转换后的 LeRobot 目录，不是原始 `accepted/`。

- 数据集：`datasets/lerobot/r1pro_recap_2500_20d_round_001`。
- 对应[数据转换说明](../数据转换功能.md/01_pi05_r1pro_finetune_2500_20d.md)。
- 2026-12-07 核对时，下列输出目录尚未生成；先完成数据转换再使用本页命令。

以下命令不包含转换、训练或上传操作。其他轮次同步修改输入、repo-id、报告目录及回放文件名中的 `001`。

## 一、动作 / 状态曲线与 POLICY / VR 分类

使用 `myscripts/lerobots_tools/plot_recap_dataset_by_category.py`。它从 `meta/info.json` 读取维度和关节名称，兼容当前导出的 16D、20D 及视频存储数据集。

- Action 与 State 双层同步曲线，可按关节、episode 切换和对比。
- POLICY 深色、VR intervention 浅色，查看接管边界。
- 按 Success / Failure / Correction 分类；Correction 内保留成功/失败结果。
- 这是动作与反馈数据图，不是三路相机回放，也不是 reward/advantage 图。

下面的 `--open-html` 会尝试打开浏览器；SSH / 无桌面时去掉它，生成后在有桌面的电脑打开 HTML。

```bash
cd /home/lixiang/PROJECT/RLinf

.venv/bin/python myscripts/lerobots_tools/plot_recap_dataset_by_category.py \
  --root datasets/lerobot/r1pro_recap_2500_20d_round_001 \
  --out-dir datasets/analysis/r1pro_recap_2500_20d_round_001 \
  --interactive-only \
  --open-html
```

### 输出在哪里、如何离线看图

每个 `--out-dir` 下生成：

- `plots/interactive_recap_categories.html`：交互网页。
- `episode_manifest.csv`：每条 episode 的分类、结果、帧数和 POLICY/VR 帧数。

交互页面使用 Plotly CDN，浏览器需要能访问该 CDN。去掉 `--interactive-only` 后还会生成静态 PNG，路径为 `plots/success/`、`plots/failure/`、`plots/correction/`，包括 action、state、两者叠加以及动作跳变（|Δaction|）四类图，并生成可完全离线打开的 `plots/index.html`。

重复使用同一个 `--out-dir` 会重写同名报告；要保留旧报告请更换输出目录。不会修改输入 LeRobot 数据集。不同轮次同步调整输入与报告路径里的 `001`。

## 二、三路视频 + 动作 / 状态同步回放

使用当前 RLinf 环境中 LeRobot 自带的 Rerun 查看器。需要图形桌面，会打开独立查看窗口；不控制机器人。它可同步查看相机、action 和 state，但没有上面分类网页的 POLICY/VR 着色。查看界面中的时间轴可直接拖动；`--episode-index 0` 指转换后的第 0 条，按需修改，范围以 `meta/info.json` 的 episode 数量为准。

下面通过 `HF_HUB_OFFLINE=1` 禁止回退到 Hugging Face 下载；本地数据集必须完整。如果缺少文件，应先检查转换结果和路径。

```bash
cd /home/lixiang/PROJECT/RLinf

HF_HUB_OFFLINE=1 .venv/bin/python -m lerobot.scripts.visualize_dataset \
  --repo-id lixiang/r1pro_recap_2500_20d_round_001 \
  --root datasets/lerobot/r1pro_recap_2500_20d_round_001 \
  --episode-index 0 \
  --num-workers 0
```

### 无桌面时先保存回放文件

下面保存本数据集的 Rerun `.rrd` 文件，不打开窗口。

```bash
cd /home/lixiang/PROJECT/RLinf

HF_HUB_OFFLINE=1 .venv/bin/python -m lerobot.scripts.visualize_dataset \
  --repo-id lixiang/r1pro_recap_2500_20d_round_001 \
  --root datasets/lerobot/r1pro_recap_2500_20d_round_001 \
  --episode-index 0 \
  --num-workers 0 \
  --save 1 \
  --output-dir datasets/analysis/r1pro_recap_2500_20d_round_001/rerun
```

在有桌面的工作站打开保存文件：

```bash
cd /home/lixiang/PROJECT/RLinf

.venv/bin/rerun datasets/analysis/r1pro_recap_2500_20d_round_001/rerun/lixiang_r1pro_recap_2500_20d_round_001_episode_0.rrd
```

只想看相机画面时，也可以直接用视频播放器打开转换后 `videos/chunk-000/observation.images.cam_high/`、`observation.images.cam_left_wrist/`、`observation.images.cam_right_wrist/` 下对应 episode 的 MP4；较大数据集按 `meta/info.json` 中的 video_path 查找后续 chunk。

旧 `replay_recap_episode_visualizer.py` 和 `plot_recap_action_sources.py` 仍有固定 20D / 旧图片存储方式的限制；本文使用上述支持当前 LeRobot 视频存储格式的入口。

## 三、训练曲线（与数据集回放分开）

Value / CFG 开始训练并写入日志后，在单独终端运行：

```bash
cd /home/lixiang/PROJECT/RLinf

.venv/bin/tensorboard --logdir logs --host 127.0.0.1 --port 6006
```

同一工作站的浏览器访问 `http://127.0.0.1:6006`，查看 loss、梯度范数、学习率以及相应模型记录的指标。通过 `run_native16_recap.sh` 启动的 Value / CFG 默认日志位于 `logs/native16_recap/` 下的独立运行目录；上面的 `--logdir logs` 可同时覆盖其他训练入口的日志。没有对应训练日志就没有曲线；用 Ctrl+C 停止 TensorBoard。

return / advantage 不是采集时自动产生的实时指标。先执行相应计算流程；生成 `meta/advantages_*.parquet` 后，另有 [RECAP 优势可视化脚本](../../examples/offline_rl/advantage_labeling/recap/process/visualize_advantage_dataset.py)。本文的动作分类工具不会计算或绘制这些优势标签。

2026-12-07：从原合并说明拆分，保留已核对的 CLI 参数；本次仅整理文档，没有生成报告、读取真实视频、启动 GUI 或服务。
