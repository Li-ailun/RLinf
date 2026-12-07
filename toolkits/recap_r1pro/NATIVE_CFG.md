# R1 Pro native16：RECAP / CFG 训练到推理

训练后的策略用 `native16-cfg` 加载，基础转换权重仍用 `native16`，旧 20D 策略仍用 `cfg20`。三者不能混用。新的 CFG 路径保留 native Pi0.5、GELU 和 FP32，不转换成 HF 策略。本文接续 [16D 数据导出说明](DUAL_INTERFACE.md)：其中原先尚未实现的 native CFG 接口以本文为准。

## 先跑离线自检

```bash
cd /home/lixiang/PROJECT/RLinf
bash toolkits/recap_r1pro/smoke_native16_cfg.sh
```

使用本库 `.venv/bin/python` 和已缓存的 `${OPENPI_DATA_HOME:-$HOME/.cache/openpi}/big_vision/paligemma_tokenizer.model`；缺失就报错，不下载。脚本用 pytest 的临时目录生成四帧、两个完整 episode 的 LeRobot 样例、带人工接管的标签、基础权重和训练后 actor。运行真实 native 双专家网络，但缩小网络宽度和层数；保留三路图像、真实 tokenizer、200 token、H50×32 和物理 16D。两步 CPU 优化后检查专家参数变化、保存/严格重载、训练与推理 token/mask 一致、首次请求和后续带尾段的 RTC。

不需要 GPU、Ray、WebSocket、ROS 或机器人，也不读写正式数据集或原权重。它验证的是链路，不训练 Value，也不验证 FSDP 运行、真实检查点质量、显存或时延。

## 准备训练工作副本

从独立的新 16D 导出开始；若留存不可变原件，先把整个导出复制到**新的训练工作目录**。returns 会写 `meta/returns_<tag>.parquet` 并更新元数据；advantages 会写 `meta/advantages_<tag>.parquet` 等产物。不要对原始采集或历史快照执行，不要复用已经做过同名标签的输出目录。训练开始后保持该轮数据、侧文件和 norm stats 不变。

- 物理顺序为左臂 7、左夹爪、右臂 7、右夹爪；LeRobot 存实际执行的绝对目标。loader 只做一次双臂 delta，夹爪保持绝对值，使用原 checkpoint 的 16D quantile norm stats，再 pad 到 32D。不要手动预先 delta 或重算 stats。
- 混合 POLICY/VR 的数据类型是 `rollout`，不是专家 SFT。保留完整成功/失败 episode；H50 动作窗不跨 episode，但在同一 episode 内可以跨越 POLICY ↔ VR 的交接点，不按动作来源切窗或加掩码。默认 N=10、top 30%（分位阈值在 70th percentile）；intervention 强制正标签只影响最终布尔标签，不修改 continuous advantage 或回合结果。
- 首轮策略默认读 `checkpoints/openpi/pi05-r1pro-16d-fp32-7000/model.safetensors`，对应 stats 在同目录的 `lixiang/stack_plates_and_cups_16d/norm_stats.json`。另一个兼容基础模型需显式设置 `RLINF_NATIVE_MODEL_PATH`，stats 不在默认位置时还需 `RLINF_NATIVE_NORM_STATS`。
- 如果基础模型或兼容 SFT 自带上述 stats（也支持 `assets/lixiang/stack_plates_and_cups_16d/norm_stats.json`），显式提供的文件必须逐字节一致；即使 16D 形状相同，不同的统计量也会被拒绝。只有未附带 stats 的兼容来源才单独使用外部文件。
- Value 是**独立 BF16 critic**，使用其自己的本地 SigLIP2 和 Gemma3/tokenizer 资产；可用 `RLINF_SIGLIP_PATH`、`RLINF_GEMMA3_PATH` 指定。不要将它们当作策略权重。

以下命令由操作人员按顺序执行，路径替换为实际路径：

```bash
export RLINF_NATIVE_DATASET_PATH=/absolute/path/to/fresh_native16_training_copy
export RLINF_RECAP_TAG=round_001
export RLINF_LOG_ROOT=/absolute/path/to/native16_runs
bash toolkits/recap_r1pro/run_native16_recap.sh returns
```

从**训练集**带标签的 returns 读取原始 return 最小值和最大值。示例针对单个训练集；多训练集用所有训练集的共同极值。两者必须有限且不同；验证集与后续打分共用相同的值，不从验证集另算。

```bash
.venv/bin/python - <<'PY'
import os
from pathlib import Path
import pandas as pd
tag = os.environ.get("RLINF_RETURNS_TAG", os.environ["RLINF_RECAP_TAG"])
p = Path(os.environ["RLINF_NATIVE_DATASET_PATH"]) / "meta" / f"returns_{tag}.parquet"
r = pd.read_parquet(p, columns=["return"])["return"]
print("export RLINF_RETURN_MIN=", r.min(), sep="")
print("export RLINF_RETURN_MAX=", r.max(), sep="")
PY
# 在当前 shell 执行上面输出的两个 export，再运行：
bash toolkits/recap_r1pro/run_native16_recap.sh value
# 用刚才真实创建的 value.XXXXXX 目录名替换下面的占位符。
export RLINF_VALUE_CHECKPOINT="$RLINF_LOG_ROOT/value.XXXXXX/r1pro_native16_value/checkpoints/global_step_20/actor"
bash toolkits/recap_r1pro/run_native16_recap.sh advantages
bash toolkits/recap_r1pro/run_native16_recap.sh cfg
```

`RLINF_RECAP_TAG` 选择优势标签；单独保留 returns 版本时，先设 `RLINF_RETURNS_TAG`，再依次运行对应各阶段。配置在 `examples/offline_rl/config/`，分别是 `recap_returns_r1pro_native16.yaml`、`recap_value_r1pro_native16.yaml`、`recap_advantages_r1pro_native16.yaml`、`cfg_rl_r1pro_native16.yaml`。

### 步数、显存和日志

Value/CFG 默认均为 **20 个优化步**，这是有界适配默认值，不是正式训练计划或收敛指标。`value --smoke` 和 `cfg --smoke` 各做一步并保存；`advantages --smoke` 缩小 batch，仍需给**全部帧**打标签；`returns` 始终处理完整回合。这些 launcher 路径使用真实模型和训练硬件，不等于上面的微型 CPU 自检。有计划的正式运行自行指定 `RLINF_TRAIN_STEPS`、学习率/暖启、batch、保存间隔（例如附加 `runner.save_interval=100`）及独立评估。

策略采用 FP32 参数、嵌入、计算和 FSDP 通信，不开 AMP/GradScaler/TF32。expert-only 冻结视觉和语言专家 0，保留动作专家，训练配方不是只更新投影层；开启非重入激活检查点、`use_orig_params=true`。Value/CFG 默认 `cluster.component_placement.actor=0`（单卡）；硬件 smoke 也指定卡 0、global batch 1。多卡须显式选择 placement（如 `cluster.component_placement.actor=all`），确保 global batch 可被 micro batch × world size 整除。默认的 `no_shard` 不是分片省显存。完整 FP32 训练在 24 GB 卡上能否容纳优化器和激活**尚未验证**；正式训练前单独测峰值显存，必要时评估受支持的多卡分片，不静默切成 BF16/TF32。

launcher 为每个 Value/CFG 运行在 `RLINF_LOG_ROOT`（默认 `logs/native16_recap`）分配唯一的 `value.*` / `cfg.*` 目录。查看 TensorBoard：`.venv/bin/tensorboard --logdir "$RLINF_LOG_ROOT"`。检查 loss、正/负样本、条件/无条件分组和学习率；仅 loss 有限不能说明策略变好。检查点在运行目录的 `<experiment_name>/checkpoints/global_step_<N>/actor/`。

## 加载训练后的策略

```bash
bash myscripts/inference_tools/run_r1pro_native16_cfg_server.sh \
  "$RLINF_LOG_ROOT/cfg.XXXXXX/r1pro_native16_cfg/checkpoints/global_step_20/actor" \
  --guidance-type positive --guidance-scale 1.0 --host 127.0.0.1 --port 8000
```

将 `cfg.XXXXXX` 替换为实际运行目录名。WebSocket 服务未配置认证，建议保留示例中的 `--host 127.0.0.1`；省略它将沿用既有的 `0.0.0.0` 默认值，监听所有网络接口。

也可传 `global_step_<N>` 或其中的 `actor/model_state_dict/full_weights.pt`。转移时保留整个 actor：至少需要原样保存的 `native_cfg.json`、`model_state_dict/full_weights.pt`、`assets/lixiang/stack_plates_and_cups_16d/norm_stats.json`。rank 0 在整合权重落盘后才写 manifest，记录权重的相对路径和实际文件的 SHA256。部署、下一轮从 CFG 权重初始化、同一 run 恢复时，都会检查权重位于该 actor 内，并验证权重与 stats 的摘要；不能用形状相同的其他轮次权重替换。保存和校验时流式读取整个权重文件，不额外反序列化模型，但会增加保存和启动时的磁盘读取（分布式加载时各 rank 分别校验）。加载器还检查配置/布局和 FP32 权重键/形状。不接收外部 `--assets-dir`，不能把基础 `model.safetensors`、旧 CFG20 或纯 DCP 分片冒充训练后的策略。

“无条件”仍保留任务和归一化前后顺序一致的状态提示，仅去掉 advantage 标注。每步速度是 `(1-w)*v_task + w*v_positive`：0 为纯 task，1 为纯 positive，>1 为外推；`no_guide` 强制有效系数 0。未指定 type/scale 时采用 manifest 的策略设置。只训练正条件，不支持 negative 或负数 scale。握手与请求计时报告有效的 `cfgrl_guidance_scale`。首次请求无剩余动作时不启用 RTC；后续 RTC 仍以物理绝对目标作为前缀，对混合速度做一次纠偏，输出始终为 float32 `[50,16]`。

没有调整 ROS 客户端、队列、平滑、控制频率或 VR 回交，也没有实机验证。先做离线 held-out 动作/延迟检查；特别是外推需要两个分支，不能套用普通 native16 的时延结论。下一轮采集用原 16D 客户端接口、独立 round/目录，并记录实际训练检查点的 `policy-id`、prompt、guidance 和版本，不要沿用初始模型 ID。本文命令不构成实机执行授权。

## 下一轮初始化与同一 run 恢复

- **新轮次**：保留上一轮完整 actor，设置 `RLINF_NATIVE_MODEL_PATH=/absolute/path/to/previous/actor` 和 `RLINF_NATIVE_NORM_STATS=$RLINF_NATIVE_MODEL_PATH/assets/lixiang/stack_plates_and_cups_16d/norm_stats.json`；指向新的训练工作集与标签，重走相应 Value/优势流程，启动 `cfg`。这是从已有策略权重开始的新优化器/调度器，不传 `resume_dir`。
- **同一 run 中断恢复**：保留原 actor 中的 DCP 训练状态、native CFG manifest、stats 和每个 rank 的 cursor。用与原 run 一致的模型、资产、数据及侧文件、标签、batch/world size 和优化配方，给同一 CFG 配方追加 `+runner.resume_dir=/absolute/path/to/checkpoints/global_step_N`（目录层级在 actor 上一级）。数据或 stats 已改变时新开轮次，不应伪装成断点续训。launcher 的新日志目录不会覆盖旧日志。
- 恢复前还会比较保存时已解析的 `actor.optim`（含学习率、调度器和总训练步数）。若要更改配方，从上一轮 actor 初始化新 run，不沿用旧优化器状态。

## 当前验收记录（2026-12-04）

- R1 Pro / LeRobot 相关回归：236 passed、1 skipped。跳过的是原有 Value embedding 测试把类名当模块名交给 `importorskip`；实际 `from transformers import Gemma3ForCausalLM` 可导入，本次未修改该测试。
- 全库单元测试收集：740 项，成功；不是执行了全部 GPU/分布式测试。21 个改动 Python 文件通过 Ruff lint/format，三个新脚本通过 `bash -n`，`git diff --check` 通过。
- 微型原生 FP32 网络已验证：混合标签/VR forced-positive → 两步真实梯度更新 → checkpoint 与资产保存 → 严格重载 → CFG 与后续 RTC。包含错标签、错资产、同形状错权重、续训配置变化及符号链接路径的拒绝测试。
- 采用测试先行与独立审查，补齐了归一化/权重摘要、数据位置与优化器配置校验。依赖包仍有已知弃用提示及 CPU pin-memory 提示，未为消除提示改动环境。
- **尚未验证**：完整尺寸模型的 GPU/FSDP forward/backward、峰值显存、长程收敛、真实策略效果、机器人及 RTC 时延。默认 20 步配置不代表已完成正式训练。
- 代码保留在当前 RLinf 工作区，未提交；没有修改 OpenPI、已有模型/数据、用户维护的 README 或 ROS/键盘/VR 控制流程。
