# π0.5 R1 Pro 2500：旧版 20D 推理与 RECAP 录制

这份命令只对应 `pi05_r1pro_finetune_2500`，任务是 `hang the wire stripper on the wall hook`。

- 权重：`checkpoints/torch/pi05_r1pro_finetune_2500/model.safetensors`（旧 Hugging Face / PyTorch BF16 路径）。
- 归一化：`checkpoints/torch/pi05_r1pro_finetune_2500/lixiang/hang_wire_stripper_on_wall_hook_20d/norm_stats.json`。服务端第二个位置参数传该 checkpoint 根目录，由 `pi05_r1pro` 配置选取这份统计。
- 服务后端：`cfg20`（`openpi_cfg`），launcher 默认启用模型组件级 `torch.compile`（`max-autotune`）。这是基础 SFT 权重；通过旧 CFG 兼容后端启动并设 `--guidance-scale 1.0`，不代表该 checkpoint 做过 CFG 训练。
- 20D 接口：右臂 7、右夹爪 1、左臂 7、左夹爪 1、腰 4；模型内部为 H50 × 32，并非每次执行 50 步。

## 终端 1：启动模型服务

使用仓库已有 `.venv` 和 CUDA。下面仅绑定本机；不要与另一套模型同时占用 `8000`。换端口时同步修改两端，且权重、归一化、prompt、布局和采集目录要对应同一套配置。

```bash
cd /home/lixiang/PROJECT/RLinf
CHECKPOINT="$PWD/checkpoints/torch/pi05_r1pro_finetune_2500"
bash myscripts/inference_tools/run_r1pro_policy_server.sh \
  "$CHECKPOINT" "$CHECKPOINT" \
  --backend cfg20 \
  --guidance-scale 1.0 \
  --default-prompt "hang the wire stripper on the wall hook" \
  --host 127.0.0.1 --port 8000
```

等待预热完成、日志出现 `Serving R1 Pro policy`，再启动采集端。

## 终端 2：实机推理和录制

采集 launcher 使用 ROS Humble、已构建的 `r1pro_ros_ws` 和已有 ROS Python（可用 `RLINF_ROS_PYTHON` 指定能导入 `rclpy` 的 Python 3.10）。下方 **`--execute` 会向真机发布控制目标**，仅在现场确认可安全执行时使用。试录时去掉 `--execute`，并把 `ROLLOUT_ROOT` 改为独立的 `datasets/r1pro_recap_2500_20d_trial` 绝对路径；即使不带 `--execute`，采集端仍会连接 ROS、调用控制模式服务，不是离线模拟。

```bash
cd /home/lixiang/PROJECT/RLinf
PROMPT="hang the wire stripper on the wall hook" \
ROLLOUT_ROOT="$PWD/datasets/r1pro_recap_2500_20d" \
bash myscripts/record_tools/run_r1pro_recap_rollout.sh \
  --execute \
  --round-id 1 --policy-id pi05_r1pro_finetune_2500 \
  --host 127.0.0.1 --port 8000 --policy-layout 20d \
  --rate-hz 15 --requery-steps 20 --async-prefetch-steps 16 \
  --rtc-execution-horizon 10 \
  --enable-client-smoothing --smooth-transition-steps 4 \
  --publish-smooth-alpha 0.36 \
  --enable-gripper-stabilizer --gripper-debounce-steps 7 \
  --gripper-reversal-lock-steps 7 \
  --gripper-low-threshold 20 --gripper-high-threshold 60
```

`--round-id 1` 是示例，按实际轮次修改。异步控制为 15 Hz，目标执行 20 步、第 16 步预取，RTC 重叠窗口 10 步。开局首请求为普通推理，后续符合条件时启用 RTC；沿用现有 VR 接管/回交流程，接管期间暂停策略输出，回交后首次预取跳过 RTC。

## 按键和数据

在采集终端按：

1. `READY` 时按 `Enter` / `Space` 开始一条 episode。
2. 运行中按 `S`（成功）或 `F`（失败）封存本条并暂停。
3. 按 `R` 复位；等终端提示后按 `A` 保留或 `D` 丢弃。
4. 回到 `READY` 后，必须再次按 `Enter` / `Space` 才会开始下一条；按 `Q` 结束采集。

示例轮次的 raw 数据在 `datasets/r1pro_recap_2500_20d/round_001/`：普通保留回合按结果进入 `accepted/success/` 或 `accepted/failure/`；含有效 VR 修正的保留回合进入 `accepted/correction/success/` 或 `accepted/correction/failure/`；丢弃回合进入 `discarded/`。录制写的是 raw staging，不是 LeRobot v2.1。需要训练数据时，再用 `myscripts/record_tools/finalize_lerobot_dataset.py` 从本轮 `accepted/` 手动导出到新目录，选择 `--action-layout 20d`，不要混入 dry-run。
