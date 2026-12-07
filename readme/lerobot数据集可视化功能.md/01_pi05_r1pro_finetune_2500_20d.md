# 2500 剥线钳（20D）：LeRobot 数据集可视化

在训练工作站 `/home/lixiang/PROJECT/RLinf` 执行，使用 RLinf 的 `.venv`。无需启动 ROS、模型服务或连接机器人；输入必须是转换后的 LeRobot 目录，不是原始 `accepted/`。

- 数据集：`datasets/lerobot/r1pro_recap_2500_20d_round_001`。
- 对应[数据转换说明](../数据转换功能.md/01_pi05_r1pro_finetune_2500_20d.md)。
- 请先按上述说明将原始数据转换到本页的数据集目录，再运行下列命令。

以下命令不包含转换、训练或上传操作。查看其他轮次时，修改数据集路径和报告目录中的 `001`。

## 一、OpenCV 键盘回放：三路相机与动作 / 状态

界面显示高位相机、左右腕相机和当前帧信息，并同步叠加左右夹爪、左右臂 joint0 和腰部 joint0 共 5 组 action/state 曲线。曲线游标与相机画面对应同一帧，信息区显示当前帧的 POLICY / VR 和 episode 的成功 / 失败（S / F）；缺少对应标签时显示未知。

回放器按 `meta/info.json` 区分 16D 左臂优先、20D 右臂优先的关节布局。支持嵌入 parquet 的图像和由 PyAV 解码的 MP4。常规模式需要图形桌面，由本地 OpenCV 显示；不依赖 Rerun、Hugging Face、ROS 或 OpenPI，也不会下载数据、修改数据集或训练标签。

```bash
cd /home/lixiang/PROJECT/RLinf

.venv/bin/python myscripts/lerobots_tools/replay_r1pro_lerobot_keyboard.py \
  --root datasets/lerobot/r1pro_recap_2500_20d_round_001 \
  --episode-index 0 \
  --rate 1 \
  --window-scale 0.8
```

`--episode-index 0` 选择转换后编号为 0 的 episode；`--rate 1` 按原速播放，`--window-scale 0.8` 缩放窗口。播放到末尾停在最后一帧；添加 `--loop` 可循环当前 episode。

- 窗口聚焦时：`p` 或空格暂停/继续，`n` / `b` 切换下一条/上一条，`r` 重播，`s` 停止，`,` / `.` 单帧后退/前进并暂停，`q` 或 `Esc` 退出。
- 启动终端中，输入命令后回车：`h` 查看帮助，`ls` 列出 episode，`p` 暂停/继续，`n` / `b` 切换，`g N` 按 episode 编号跳转，`i N` 按列表序号跳转，`rate R` 设置倍速，`seek N` 定位到帧 N 并暂停，`r` 重播，`s` 停止，`q` 退出。

### 无桌面时验证解码

加上 `--headless --max-frames 3`，只读解码并渲染最多 3 帧，不打开窗口，也不写回放文件：

```bash
cd /home/lixiang/PROJECT/RLinf

.venv/bin/python myscripts/lerobots_tools/replay_r1pro_lerobot_keyboard.py \
  --root datasets/lerobot/r1pro_recap_2500_20d_round_001 \
  --episode-index 0 \
  --headless \
  --max-frames 3
```

## 二、动作 / 状态曲线与 POLICY / VR 分类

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

## 三、训练曲线（与数据集回放分开）

Value / CFG 开始训练并写入日志后，在单独终端运行：

```bash
cd /home/lixiang/PROJECT/RLinf

.venv/bin/tensorboard --logdir logs --host 127.0.0.1 --port 6006
```

同一工作站的浏览器访问 `http://127.0.0.1:6006`，查看 loss、梯度范数、学习率以及相应模型记录的指标。通过 `run_native16_recap.sh` 启动的 Value / CFG 默认日志位于 `logs/native16_recap/` 下的独立运行目录；上面的 `--logdir logs` 可同时覆盖其他训练入口的日志。没有对应训练日志就没有曲线；用 Ctrl+C 停止 TensorBoard。

return / advantage 不是采集时自动产生的实时指标。先执行相应计算流程；生成 `meta/advantages_*.parquet` 后，另有 [RECAP 优势可视化脚本](../../examples/offline_rl/advantage_labeling/recap/process/visualize_advantage_dataset.py)。本文的动作分类工具不会计算或绘制这些优势标签。
