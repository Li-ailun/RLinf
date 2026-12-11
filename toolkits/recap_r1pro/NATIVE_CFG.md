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
- Value 是**独立 FP32 critic**，训练及后续 advantage 打分均使用 FP32，关闭 TF32；训练关闭 AMP/GradScaler。使用其自己的本地 SigLIP2 和 Gemma3/tokenizer 资产，可用 `RLINF_SIGLIP_PATH`、`RLINF_GEMMA3_PATH` 指定。不要将它们当作策略权重。

以下命令由操作人员按顺序执行，路径替换为实际路径：

```bash
export RLINF_NATIVE_DATASET_PATH=/absolute/path/to/fresh_native16_training_copy
export RLINF_RECAP_TAG=round_001
export RLINF_LOG_ROOT=/absolute/path/to/native16_runs
# 只读预览，不启动模型/训练，不写入清单或数据：
bash toolkits/recap_r1pro/run_native16_recap.sh returns --list-datasets
bash toolkits/recap_r1pro/run_native16_recap.sh returns
```

### 默认累积各轮数据（2026-12-08）

`RLINF_NATIVE_DATASET_PATH` 现在是**任务锚点**，不再默认表示只训练这个目录。launcher 在它的父目录中浅层查找各轮完整 LeRobot v2.1 导出，也可用 `RLINF_NATIVE_DATASET_ROOT=/absolute/path/to/training_workset` 指定训练工作集根目录。不要指定整个工作区，也不要混放原件和它的工作副本。推荐把同一任务各轮的工作副本放在这个根目录的直接子目录中。

- 默认 `RLINF_DATASET_MODE=all_rounds`。以 `meta/tasks.jsonl` 中的任务文本集合匹配，要求相同 native16 左侧优先布局、15 Hz、H50、有效正式导出来源；跨轮的 policy-id 可以不同。
- 只选择已完成的正式导出。检查 episode/task/stats 元数据、Parquet 文件名及 footer 行数、三路视频文件和时间审计文件；不解码视频。隐藏临时目录、未完成导出、20D、其他任务、dry-run 和允许时间缺口的数据不纳入；不扫描原始 staging、不递归搜工作区。启动时打印每个选中/排除的路径及理由。v2.1 的 `episodes_stats.jsonl` 是必要项，returns 之前可以没有聚合的 `stats.json`。
- 同一源数据的多个导出副本、重叠的 staging episode ID / raw episode path 会报错，不自动重复训练；无增量 index 的早期 v4 导出使用 temporal report 的原始回合路径识别。自动发现的符号链接别名只计一次，显式列表重复路径则报错；自动发现不跟随指向训练根目录外部的链接，也拒绝内部元数据/载荷链接到导出目录外。保留每个数据集自己的 episode/frame 索引，不物理合并。
- 明确设置的 `data.eval_data_paths` 以及这些验证集的同源副本/重叠回合不加入训练。四阶段必须使用相同的排除声明。默认空验证列表**不会自动生成独立验证集**；不要把未声明的验证集混在训练根目录中。现有 returns 脚本只处理训练列表，验证集仍须单独准备其 returns。
- 首个实际阶段在 `$RLINF_LOG_ROOT/collections/`（默认 `logs/native16_recap/collections/`）保存版本化冻结清单；可用 `RLINF_DATASET_MANIFEST=/absolute/path/to/collection.json` 指定。后续四阶段复用同一份清单。已冻结后新出现的轮次不自动加入；追加下一轮时换新的 `RLINF_RECAP_TAG`，并使用新的自定义 manifest 路径（如有）。历史清单不覆盖。
- 清单冻结源元数据、episode 身份及 Parquet/视频/时间审计文件的清单、大小和 mtime；这是防意外变更检查，不是对全部视频/Parquet 内容的密码学证明。数据变化、权重或排除规则变化时应新建集合，不伪装成旧 run 的恢复。returns 正常更新的派生 info/features 和聚合 stats 不算原始数据变化。
- Value、Advantage 启动前要求清单内每个数据集都有指定版本 returns；CFG 要求每个数据集都有该轮 advantage。缺一个就停止，不退化成部分训练。第二轮需用新 Value 给 **R1+R2 都重新计算 advantage**，不能混入 R1 的旧优势版本。
- 每集默认 `weight=1.0`；现有 mixture 的采样概率仍按 `weight × 帧数`，不是每轮强制等概率。本次不改采样算法、模型初始化、学习率、训练步数、RTC 或 20D 入口。

仅训练锚点时，在一个**新的集合版本**中设 `RLINF_DATASET_MODE=explicit`。手动传 `data.train_data_paths=[{dataset_path:...,type:rollout,weight:...},...]`（包括单项列表）也视为明确选择，不向列表暗加其他数据。保持四阶段的手动列表一致。自动集合配方请通过 launcher 使用；直接调用 Python 训练入口而没有经过清单解析会报错，不会悄悄只训锚点。

例如 R2：同任务工作副本 `round_001/`、`round_002/` 放在同一训练根目录，设置 `RLINF_RECAP_TAG=round_002`，先预览，再依次执行 returns、value、advantages、cfg。R3 再换新 tag，清单将包含 R1+R2+R3。**用于采集的上一轮策略、训练初始化权重、训练数据集合是三个独立选择**；本改动不替你更换 `RLINF_NATIVE_MODEL_PATH` 或 norm stats。

从**全部选中训练集、同版本 returns sidecar**读取共同最小值和最大值。两者必须有限且不同；Value 与后续打分共用，不从验证集另算。以下命令只读数据，不训练也不写清单：

```bash
bash toolkits/recap_r1pro/run_native16_recap.sh returns --return-range
# 在当前 shell 执行上面输出的两个 export，再运行：
bash toolkits/recap_r1pro/run_native16_recap.sh value
# 用刚才真实创建的 value.XXXXXX 目录名替换下面的占位符。
export RLINF_VALUE_CHECKPOINT="$RLINF_LOG_ROOT/value.XXXXXX/r1pro_native16_value/checkpoints/global_step_30000/actor"
bash toolkits/recap_r1pro/run_native16_recap.sh advantages
bash toolkits/recap_r1pro/run_native16_recap.sh cfg
```

`RLINF_RECAP_TAG` 选择优势标签；单独保留 returns 版本时，先设 `RLINF_RETURNS_TAG`，再依次运行对应各阶段。配置在 `examples/offline_rl/config/`，分别是 `recap_returns_r1pro_native16.yaml`、`recap_value_r1pro_native16.yaml`、`recap_advantages_r1pro_native16.yaml`、`cfg_rl_r1pro_native16.yaml`。

### 步数、显存和日志

Value/CFG 默认均为 **30000 个优化步**（2026-12-11 更新），不是 30000 个 epoch，也不是收敛保证。`RLINF_TRAIN_STEPS` 或 `runner.max_steps` 仍可覆盖预算，优化器调度器的总步数随之更新。`value --smoke` 和 `cfg --smoke` 仍各做一步并保存；`advantages --smoke` 缩小 batch，仍需给**全部帧**打标签；`returns` 始终处理完整回合。这些 launcher 路径使用真实模型和训练硬件，不等于上面的微型 CPU 自检。默认任务、模型路径、学习率、batch 和保存间隔未改；保存间隔仍为 20 步，30000 步每阶段会触发约 1500 次 checkpoint 保存，完整权重和优化器状态可能占用大量磁盘空间，可显式追加例如 `runner.save_interval=1000`。独立评估及 FP32 显存验收仍须完成。

策略采用 FP32 参数、嵌入、计算和 FSDP 通信，不开 AMP/GradScaler/TF32。expert-only 冻结视觉和语言专家 0，保留动作专家，训练配方不是只更新投影层；开启非重入激活检查点、`use_orig_params=true`。Value/CFG 默认 `cluster.component_placement.actor=0`（单卡）；硬件 smoke 也指定卡 0、global batch 1。多卡须显式选择 placement（如 `cluster.component_placement.actor=all`），确保 global batch 可被 micro batch × world size 整除。默认的 `no_shard` 不是分片省显存。完整 FP32 训练在 24 GB 卡上能否容纳优化器和激活**尚未验证**；正式训练前单独测峰值显存，必要时评估受支持的多卡分片，不静默切成 BF16/TF32。

launcher 为每个 Value/CFG 运行在 `RLINF_LOG_ROOT`（默认 `logs/native16_recap`）分配唯一的 `value.*` / `cfg.*` 目录。查看 TensorBoard：`.venv/bin/tensorboard --logdir "$RLINF_LOG_ROOT"`。检查 loss、正/负样本、条件/无条件分组和学习率；仅 loss 有限不能说明策略变好。检查点在运行目录的 `<experiment_name>/checkpoints/global_step_<N>/actor/`。

### FP32 / 30000 步配置验收（2026-12-11）

- native16 Value/CFG 默认预算改为 30000 步，Value 与 advantage 均显式选择 FP32；任务、权重路径、数据选择和旧 20D 配方未改。
- 补齐 advantage 配置解析 → `ValueCriticModel.from_checkpoint` → 模型工厂的精度传递，避免配置写 FP32 但模型仍按 BF16 构建；未指定精度的通用调用保留原 BF16 默认。
- 配置、精度传递、累积集合、微型 native CFG 和数据 loader 的 CPU 回归 **133 passed**；验证环境变量/CLI 步数覆盖、调度器一致及 `--smoke` 单步覆盖。Ruff lint/format 和 `git diff --check` 通过。
- 全仓 pytest 仍在 `toolkits/realworld_check/test_dosw1_controller.py` 收集阶段遇到 `gymnasium.envs` 导入错误；未修改环境，也不宣称全库通过。未启动正式训练，未验证完整 FP32 Value/CFG 的 GPU 显存或长程效果。

## 加载训练后的策略

```bash
bash myscripts/inference_tools/run_r1pro_native16_cfg_server.sh \
  "$RLINF_LOG_ROOT/cfg.XXXXXX/r1pro_native16_cfg/checkpoints/global_step_30000/actor" \
  --guidance-type positive --guidance-scale 1.0 --host 127.0.0.1 --port 8000
```

将 `cfg.XXXXXX` 替换为实际运行目录名。WebSocket 服务未配置认证，建议保留示例中的 `--host 127.0.0.1`；省略它将沿用既有的 `0.0.0.0` 默认值，监听所有网络接口。

也可传 `global_step_<N>` 或其中的 `actor/model_state_dict/full_weights.pt`。转移时保留整个 actor：至少需要原样保存的 `native_cfg.json`、`model_state_dict/full_weights.pt`、`assets/lixiang/stack_plates_and_cups_16d/norm_stats.json`。rank 0 在整合权重落盘后才写 manifest，记录权重的相对路径和实际文件的 SHA256。部署、下一轮从 CFG 权重初始化、同一 run 恢复时，都会检查权重位于该 actor 内，并验证权重与 stats 的摘要；不能用形状相同的其他轮次权重替换。保存和校验时流式读取整个权重文件，不额外反序列化模型，但会增加保存和启动时的磁盘读取（分布式加载时各 rank 分别校验）。加载器还检查配置/布局和 FP32 权重键/形状。不接收外部 `--assets-dir`，不能把基础 `model.safetensors`、旧 CFG20 或纯 DCP 分片冒充训练后的策略。

“无条件”仍保留任务和归一化前后顺序一致的状态提示，仅去掉 advantage 标注。每步速度是 `(1-w)*v_task + w*v_positive`：0 为纯 task，1 为纯 positive，>1 为外推；`no_guide` 强制有效系数 0。未指定 type/scale 时采用 manifest 的策略设置。只训练正条件，不支持 negative 或负数 scale。握手与请求计时报告有效的 `cfgrl_guidance_scale`。首次请求无剩余动作时不启用 RTC；后续 RTC 仍以物理绝对目标作为前缀，对混合速度做一次纠偏，输出始终为 float32 `[50,16]`。

没有调整 ROS 客户端、队列、平滑、控制频率或 VR 回交，也没有实机验证。先做离线 held-out 动作/延迟检查；特别是外推需要两个分支，不能套用普通 native16 的时延结论。下一轮采集用原 16D 客户端接口、独立 round/目录，并记录实际训练检查点的 `policy-id`、prompt、guidance 和版本，不要沿用初始模型 ID。本文命令不构成实机执行授权。

## 下一轮初始化与同一 run 恢复

- **新轮次**：默认使用累计的兼容 rollout；换新的集合/优势 tag，用新 Value 对累计数据重新标优势。若选择从上一轮策略初始化，保留上一轮完整 actor，设置 `RLINF_NATIVE_MODEL_PATH=/absolute/path/to/previous/actor` 和匹配的 `RLINF_NATIVE_NORM_STATS`，启动新优化器/调度器，不传 `resume_dir`。这是一种工程初始化选择，并非要求每轮必须接着上一轮权重训练；本次没有改原有模型路径默认值。
- **同一 run 中断恢复**：保留原 actor 中的 DCP 训练状态、native CFG manifest、stats 和每个 rank 的 cursor。用与原 run 一致的模型、资产、数据及侧文件、标签、batch/world size 和优化配方，给同一 CFG 配方追加 `+runner.resume_dir=/absolute/path/to/checkpoints/global_step_N`（目录层级在 actor 上一级）。数据或 stats 已改变时新开轮次，不应伪装成断点续训。launcher 的新日志目录不会覆盖旧日志。
- 恢复前还会比较保存时已解析的 `actor.optim`（含学习率、调度器和总训练步数）。若要更改配方，从上一轮 actor 初始化新 run，不沿用旧优化器状态。

## 累积训练配置验收（2026-12-08）

- 采用测试先行与一次独立只读审查，补齐不完整导出、旧版回合身份、符号链接越界、相对路径、显式重复列表、清单并发和验证集隔离检查；相关配置/集合测试 **61 passed**，全部 R1 Pro 回归 **388 passed**。
- 真实螺丝刀数据只读预览通过：当前 Round 1 共 **32 episodes / 12,109 frames**；未冻结正式清单、未写真实数据、未启动训练。
- Ruff lint/format、`bash -n`、`git diff --check` 通过。全仓 pytest 在 `toolkits/realworld_check/test_dosw1_controller.py` 收集阶段因 `gymnasium.envs` 导入错误停止，不宣称全库通过。任务测试仅临时禁用外部 pytest 插件自动加载，绕开原有 ROS 插件缺少 `lark` 的问题，没有安装/修改依赖。
- 已知 CLI 限制：读取共同 return 范围请使用文档中的 `returns --return-range`，不要用其他 stage 搭配该选项。
- 保留未提交代码；未修改 OpenPI、实机控制、训练权重初始化/步数或旧 20D 入口。完整 GPU/FSDP 训练、收敛、实机效果和视频解码完整性不属于本次验收。

## 历史验收记录（2026-12-04）

- R1 Pro / LeRobot 相关回归：236 passed、1 skipped。跳过的是原有 Value embedding 测试把类名当模块名交给 `importorskip`；实际 `from transformers import Gemma3ForCausalLM` 可导入，本次未修改该测试。
- 全库单元测试收集：740 项，成功；不是执行了全部 GPU/分布式测试。21 个改动 Python 文件通过 Ruff lint/format，三个新脚本通过 `bash -n`，`git diff --check` 通过。
- 微型原生 FP32 网络已验证：混合标签/VR forced-positive → 两步真实梯度更新 → checkpoint 与资产保存 → 严格重载 → CFG 与后续 RTC。包含错标签、错资产、同形状错权重、续训配置变化及符号链接路径的拒绝测试。
- 采用测试先行与独立审查，补齐了归一化/权重摘要、数据位置与优化器配置校验。依赖包仍有已知弃用提示及 CPU pin-memory 提示，未为消除提示改动环境。
- **尚未验证**：完整尺寸模型的 GPU/FSDP forward/backward、峰值显存、长程收敛、真实策略效果、机器人及 RTC 时延。当时默认的 20 步配置不代表已完成正式训练；当前预算见上面的“步数、显存和日志”。
- 代码保留在当前 RLinf 工作区，未提交；没有修改 OpenPI、已有模型/数据、用户维护的 README 或 ROS/键盘/VR 控制流程。
