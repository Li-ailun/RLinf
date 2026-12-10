# R1 Pro native16 / legacy20 deployment

2026-12-08：2500（20D）、7000 和 b394（16D）的正式入口都默认关闭策略夹爪门控，启动日志显示 `[gripper-stabilizer] DISABLED`。16D 启动器仍保留 debounce7/lock7、阈值20/60，显式 `--enable-gripper-stabilizer` 后才生效；`--disable-gripper-stabilizer` 可覆盖更早的开启开关。RTC、调度、EMA、安全限幅和 VR 控制门禁不变。用法及其他选项见[推理端显式指令](../../readme/推理端显式指令的功能/README.md)。

2026-12-07 VR采集修复见[VR_LAYOUT.md](VR_LAYOUT.md)：16D不再要求腰部目标，20D保留腰部目标；修正目标话题QoS，增加拒绝原因日志与导出审计校验。原始raw20仍保留腰部反馈审计。

2026-12-04：本次适配在当前RLinf工作区，未提交。不改OpenPI工程、环境、原JAX模型、转换权重或GELU；用户维护的readme文件未改。

## 已接入的功能与边界

| 接口 | 服务端后端 | wire / LeRobot布局 | 模型空间 |
|---|---|---|---|
| 新16D | `openpi_rlinf` FP32，普通π0.5 + RTC | 左臂7、左夹爪、右臂7、右夹爪 | H50 × 32 |
| 旧20D | 原 `openpi_cfg` / `cfg20` 路径 | 右臂7、右夹爪、左臂7、左夹爪、腰4 | H50 × 32 |

保留异步请求、实际队列延迟裁剪、交叉淡化、EMA、可选夹爪防抖、VR接管/回交、键盘S/F分类、A/D去留和复位后READY。native16不创建、不调用腰部publisher，包括hold/异常停止；也没有腰部锚点、回交腰部过渡或腰部复位。

内部raw staging仍为robot20。native16的POLICY腰部槽仅保存反馈审计值，manifest标明`policy_torso_commanded=false`和`policy_torso_audit=feedback_only`。当前仍要求完整且有限的双臂、夹爪、腰部反馈以保持raw20审计有效；这不等于新鲜度或到位检查。VR控制路径没有新增腰部命令。

本次没有迁移native CFG训练算法。数据/普通SFT smoke通过不意味着CFG训练已接通；不要把新权重直接交给旧`openpi_cfg`模型加载器。

## 实时性警告

2026-12-07按用户要求更新native16（含7000和b394）：15Hz、目标执行25步、第15步预取、RTC延迟估计上限10步。RTC horizon10、交叉淡化4步、EMA0.36，以及夹爪debounce7/lock7、阈值20/60不变。RTC horizon不是去噪迭代次数，也不是模型输出长度；旧20D入口默认参数未改。

新预取窗口为(25−15)/15≈0.667秒。此前b394实机日志82次RTC请求的客户端往返中位数约0.527秒，范围0.509～0.582秒；这不是新配置的实机验收。原有迟到结果/旧chunk继续消费/耗尽hold逻辑保留，超过窗口时不保证恰好25步切换。按时切换时客户端丢弃新chunk前10步，保留40步；RTC输入delay也为10，避免继续被旧cap4截断。

保留horizon10意味着delay=horizon=10：RTC直接约束等待期间的前10步，裁剪后保留动作没有额外的软约束尾段；客户端仍做4步交叉淡化与EMA。没有擅自扩大RTC horizon。初始请求及VR回交后的跳过RTC逻辑不变。

没有为提速改成BF16/TF32或修改GELU。结束当前回合后重启采集端即可采用新配置，服务端无须因此重启。仍需现场核对`prefetch_at_15`、`old_action_index=25`及`inference_delay=10`，不要把离线功能验证当成实机验收。

这次15→25配置变更：先让5项入口/调度测试在旧配置下失败，再验证通过；完整R1 Pro CPU回归247项通过（264项依赖/CPU环境警告）。新增测试从真实shell委托链读取配置，验证第14步不预取、第15步发请求、第24步不提前切换、第25步切换并裁10步，两个16D入口均覆盖。Ruff、shell语法和diff空白检查通过；独立只读审查无阻塞问题。未运行真机或修改OpenPI/权重/数据。

## 启动新16D服务端

```bash
cd /home/lixiang/PROJECT/RLinf
bash myscripts/inference_tools/run_r1pro_native16_server.sh --port 8000
```

默认读取`checkpoints/openpi/pi05-r1pro-16d-fp32-7000`，同目录下`lixiang/stack_plates_and_cups_16d/norm_stats.json`；FP32参数和计算、TF32关闭、eager运行。没有CFG条件提示或CFG分支。可用`R1PRO_NATIVE_CHECKPOINT`指定另一份兼容native FP32基础checkpoint；不会重新转换模型。

## 新16D采集端

先用独立试验目录，避免把dry-run混入正式轮次：

```bash
cd /home/lixiang/PROJECT/RLinf
ROLLOUT_ROOT=/home/lixiang/PROJECT/RLinf/datasets/r1pro_recap_native16_trial \
bash myscripts/record_tools/run_r1pro_native16_rollout.sh \
  --round-id 1 --host 127.0.0.1 --port 8000
```

默认不带`--execute`；但**这个ROS采集程序的dry-run也会建立ROS连接、调用既有控制切换服务，并非纯离线模拟**，只能在你准备好的机器人环境中运行。自动测试从未运行此程序或其mock-policy来连接硬件。完成实时性/实机验证后，正式采集时显式添加`--execute`并使用独立正式目录。

默认任务为`stack the plates and cups`，policy-id为`pi05-r1pro-16d-fp32-7000`；实际任务或checkpoint变化时用`PROMPT`和`--policy-id`同步记录。`--round-id`由你指定。默认正式root为`datasets/r1pro_recap_native16`。

按键：Enter/Space开始；S/F标记本回合结果；R复位；按既有提示A保留/D丢弃；回到READY后再次Enter/Space才开启下一轮。VR接管/回交维持原有控制器服务、ACK和generation门禁，回交首次预取跳过RTC，旧future不能跨控制generation复用。

独立ROS客户端也可使用`myscripts/inference_tools/r1pro_ros_client_node.py --policy-layout 16d --prompt "stack the plates and cups"`；它不含episode键盘录制。需使用原ROS Python和原ROS workspace setup，不要在模型服务端Python里安装ROS。

## 导出LeRobot v2.1

2026-12-08：只转换真实执行后保留在 `accepted/` 的数据。首次运行创建输出；同轮同 policy 补录后，重跑原命令即可增量追加，不需要新参数或新目录。未对正式数据执行转换。

先停止录制。下面的命令默认启用永久删源；要保留所有原始回合，运行前追加 `--on-temporal-jitter error`。

```bash
cd /home/lixiang/PROJECT/RLinf
.venv/bin/python myscripts/record_tools/finalize_lerobot_dataset.py \
  --input datasets/r1pro_recap_native16/round_001/accepted \
  --output datasets/lerobot/r1pro_native16_round_001 \
  --repo-id lixiang/r1pro_native16_round_001 \
  --action-layout 16d --image-storage video --fps 15 --image-writer-threads 8
```

16D导出保留三路图像、任务、success/failure、done、intervention_flag、source segment和时序审计；state/action为左先float32[16]。动作是实际发布/VR执行的绝对目标，不是原始网络预测。训练时才执行双臂delta、夹爪绝对、pad32；不重复做delta。

`--image-storage video`对齐OpenPI的LeRobot v2.1视频布局：每个episode每路相机一个AV1 MP4，数值和标签另存Parquet。使用`libsvtav1 / yuv420p / CRF30 / GOP2`编码；视频有损压缩，但state/action保持float32、标签和索引不变。保留指定fps，不额外抽帧。

导出尺寸沿用 OpenPI（宽×高）：头部 `cam_high` 为 640×360，左、右腕 `cam_left_wrist`、`cam_right_wrist` 各为 640×480。导出时按 RGB 处理图像；先检查原图尺寸，匹配时不缩放，宽高比一致但尺寸不同时才用 Pillow LANCZOS 等比例缩放。例如头部 1920×1080 等比例缩小到 640×360，两边均缩为原来的三分之一，只减少分辨率和细节，保留完整视野以及物体的相对位置和形状。头部不是 16:9 或腕部不是 4:3 时，RLinf 比 OpenPI 的直接缩放更严格：预检报错并保留原始数据，不裁剪、不补边、不拉伸。16D、20D 以及 `image`、`video` 均适用；缩放只影响导出，不改写原始 JPEG 或 JSONL。

不传 `--image-storage` 仍默认为 `image`；需要小体积数据集时，首次导出就指定 `video`，续转不能切换。合格原始 episode 保留；2026-12-10 起，默认会永久删除通过其余预检、但同源 15 Hz 采样间隔过大的未导出原始 episode，详见下面的删除规则。每个新视频编码后校验帧数，异常直接报错，不静默改编码器。编码器来自 PyAV，无须修改系统 ffmpeg 或 Python 环境。实际压缩比例依画面内容和 episode 长度而异。

视频模式早期新增的9项回归测试覆盖真实AV1编码/解码、RGB顺序、逐帧PTS、16D/20D数值及标签与image模式一致、原始文件哈希不变、编码失败/少帧拒绝、分辨率检查，以及现有ValueDataset与SFT loader读取。加入这些测试后的相关CPU回归为131通过、1个既有可选依赖跳过。

native16回合禁止导出20D：未发布的腰部反馈不能伪造为训练动作。历史20D可维持默认20D导出，也可显式投影16D。不同布局使用不同目录和匹配norm stats；不完整或矛盾的来源标记会报错。dry-run默认拒绝用于训练导出。

- **只追加新数据。** 既有输出须是由本转换器生成的完整、兼容 LeRobot v2.1。按原始 episode 的完整路径去重（包含分类子目录），旧 episode/frame/task 编号、Parquet 和视频不变；无新增时不改动数据集。输入路径、repo-id、FPS、动作布局、图像存储、H50、质量阈值、采集轮次和 policy 均应保持兼容。不同 `ROLLOUT_ROOT` 不会自动合并。
- **固定尺寸也适用于较小输入。** 若源图比目标尺寸小且比例正确，会等比放大到固定尺寸，但不会增加真实细节；实际头部 1920×1080 输入则只做等比缩小。
- **旧输出不自动迁移尺寸。** 既有输出的三路尺寸必须符合固定规格，即使没有新增回合，尺寸不符也会报错。不会覆盖或自动重编码旧数据集；请从保留的原始数据重新导出到新的 `--output`。
- **保留合格原始数据。** `meta/recap_export_index.json` 在每条成功提交时保存原始文件路径与内容 SHA-256 指纹。续转仍要读取已导出 episode 的原始文件校验指纹，但不会重编码旧媒体。建立指纹后，已导出的原始 episode 若被修改、移走或改名，转换会拒绝继续，不会把它当成新问题数据删除。
- **旧版兼容有限。** 没有增量索引的既有输出只接受本转换器能识别的 `recap_r1pro_provenance_v4_active_control_concat` 格式，包括已识别的两种历史字段变体：仅支持 20D 内嵌图像的早期版本，以及尚未记录 VR 动作布局审计的版本。未知格式、非预期缺字段或校验不通过均拒绝续转。旧输出须先对照时序审计和 Parquet 数值；即使通过，也不能证明历史 AV1 对应的源图从未修改。
- **训练前冻结。** `--round-id 1` 是采集端首轮的目录约定（`round_001`），不表示第几次训练。第一次训练可用首轮数据；计算 returns、训练 Value 或生成 advantages 前停止补录和追加。已存在 returns/advantages 等派生标签时，无新增可原样返回，有新增则拒绝追加；确需纳入新数据，用新的 output 和 repo-id 重新导出并计算标签，不删除或沿用旧标签。下一轮若用训练出的 CFGv1 采集，记录 `--round-id 2` 和新的 `--policy-id`，使用对应的新输入和输出目录。
- **删除前先完成预检。** 所有新回合先完成数据、时序和图像检查，逐张用 Pillow 完整解码原图。原图尺寸与目标尺寸不同不是删源理由。在删除第一条之前核对所有待删目录的身份、内容指纹、分类及符号链接；实际删除前再次核对。有待删项时，video 续转还检查既有 MP4 的视频头、视频流数量、帧数和分辨率；这不是逐帧解码或完整媒体损坏扫描。
- **自动删除有严格范围，且不可恢复。** 默认 `--on-temporal-jitter delete` 只处理未导出的真实执行 episode：15 Hz、逻辑 tick 连续，并且所有校验超限间隔都是同一控制源的正向偏差，实际间隔减去约 66.667 ms 的目标周期后同时大于 35 ms 和 `--temporal-max-jitter-ms` 校验阈值。将阈值调到 35 ms 以下不会扩大删除范围；仅超过较严阈值、未超过 35 ms 时，转换报错并保留原件。删除整个问题原始 episode 目录（JPEG、JSONL、manifest 一并删除），不只删除某一帧。其他原始目录编号不重命名；LeRobot 内部 `episode_index`、全局 `index` 连续。控制源切换等待不按此规则删除；过短间隔、坏图、标签/布局错误、dry-run、磁盘或编码错误不授权删源。`--on-temporal-jitter error` 可关闭自动删除。
- **删除审计。** 输出目录旁的隐藏 `.<output-name>.rejected_episodes.jsonl` 保存 `delete_intent` / `deleted`（或 `delete_failed`）、原始完整路径、staging ID、内容指纹、帧数、间隔和阈值；该文件不随 episode 暂存事务清理。审计只是记录，不能恢复被删除的图像。全部被拒绝时返回零条并保留审计，不生成虚假的空 LeRobot 数据集。审核后才在正式原始数据上运行；需要保留实验原件时先备份或使用 error 模式。
- **逐 episode 提交，不再整批回滚。** 每条的媒体、Parquet、sidecar、报告及增量 index 一起用 Linux `renameat2` 原子发布。看到 `[COMMITTED]` 即表示该条已经提交；后面的 episode 编码失败不会清理前面已完成的条目。修复失败原因后重跑原命令，跳过已提交项，从第一条尚未提交的回合继续。旧媒体硬链接到暂存目录，不重复复制或编码。不支持原子发布的文件系统仍报错。断电/SIGKILL 可能留下隐藏暂存目录，不自动采用或删除这些不明残留；已发布元数据必须通过续转校验。
- **内存控制参考 OpenPI。** 沿用逐 episode 写入和结束工作进程释放内存的思路；本 CLI 逐条串行启动新工作进程，有额外启动开销，不并发编码多个 episode。图片队列默认最多 16 张（`--image-queue-size 16`），满时阻塞生产者，线程数默认 8，`0` 为同步写入；写盘错误会上抛。工作进程成功写出后打印 PID 和峰值 RSS，随后退出。AV1 保留 `yuv420p / CRF30 / GOP2`，工作进程限制 SVT 并行级别为 `lp=2`（不是只有两条操作系统线程）。视频仍逐相机、逐帧编码，队列上限不是整个进程的 RAM 配额；单个超长 episode、编码器缓存、元数据规模、磁盘不足和系统故障仍可能导致失败。直接调用 Python API 默认同进程，需传 `isolate_episodes=True` 才有相同进程隔离。
- **转换时独占使用。** 先停止录制、训练和回放，再导出。原始 `accepted/` 同级的 `.accepted.export.lock` 和输出同级的 `.<output>.export.lock` 防新版转换器在同一输入或输出上并发，不锁录制器、训练器或其他程序。文件在运行结束后留存正常，不要删除。使用不同输出时也不要手动并发处理同一原始目录。

## 旧20D

旧20D的服务端命令、模型和默认值不变：

```bash
bash myscripts/inference_tools/run_r1pro_policy_server.sh \
  checkpoints/torch/pi05_r1pro_finetune_2500 \
  checkpoints/torch/pi05_r1pro_finetune_2500 \
  --guidance-scale 1.0 --port 8000
```

采集继续使用`myscripts/record_tools/run_r1pro_recap_rollout.sh`；默认`--policy-layout 20d`。正式平滑参数仍按`readme/steps_simple.md`显式传入，当前命令不再启用夹爪门控。finalizer默认`--action-layout 20d`。

## 数据进入训练

- native普通SFT DataConfig：`pi05_r1pro_16d_delta`；独立模型配置：`examples/embodiment/config/model/pi0_5_r1pro_16d_fp32_sft.yaml`。这只是模型配置片段，不是完整分布式训练recipe。
- ValueDataset：`robot_type: r1pro_16d`；critic/advantage：`env_type: r1pro_16d`。旧`r1pro`仍表示20D。
- mixed采集数据始终按`dataset_type: rollout`计算returns；VR forced-positive不改变episode结果或continuous advantage。
- 正式RECAP训练仍需匹配的16D Value/advantage/CFG配置与native CFG模型实现；本次不提供“修改一个model_type即可训练CFG”的错误捷径。

可离线复查数据到FP32模型的普通SFT链路，不启动ROS、不保存训练权重：

```bash
.venv/bin/python toolkits/recap_r1pro/smoke_native16.py \
  --dataset /绝对路径/新导出的16D数据集 \
  --output results/native16_dataset_smoke_new.json
```

需CUDA及已缓存的PaliGemma tokenizer；输出文件已存在会拒绝覆盖。smoke只训练输入/输出投影以检查loss→梯度→optimizer链路，其余参数冻结；不能等同于全参数训练显存验收或CFG训练验收。不带`--dataset`使用合成输入。

## 实现路径

- 服务选择：`myscripts/inference_tools/serve_r1pro_policy.py`
- native adapter/RTC：`rlinf/models/embodiment/openpi_rlinf/r1pro_policy_adapter.py`、`rtc_sampler.py`
- 布局约束：`rlinf/utils/r1pro_layout.py`
- 客户端/状态机：`myscripts/inference_tools/r1pro_ros_client_node.py`、`myscripts/record_tools/r1pro_recap_rollout_node.py`
- 导出：`myscripts/record_tools/finalize_lerobot_dataset.py`
- 自动验收：`tests/unit_tests/test_r1pro_{layout,native_rtc,dual_interface_control,dual_interface_data,dual_interface_launchers}.py`

离线报告位于`results/r1pro_dual_interface_20261204/`；该目录的synthetic16_lerobot只含单测合成帧，严禁并入正式训练数据。没有在本次操作中连接真机、修改既有正式数据或更新checkpoint。

最终离线回归：122 passed、1 skipped（既有可选Gemma3导入）；全单测收集成功，但没有运行分布式/Ray/硬件全集。独立审查无遗留实现阻塞。17个模型/数据/测试/验证Python文件Ruff通过；两个旧控制脚本保留6个原有lint提示（与HEAD对照未新增）。Shell语法和diff空白检查通过。

两个GPU报告分别记录合成observation和实际导出LeRobot batch的projection-only训练检查。后者使用大数值哨兵动作验证左右顺序，loss=26860不能用来判断模型效果；它只证明有限值梯度链路和optimizer正常。真实任务成功率、实时延迟分位数、全参数微调和native CFG仍需后续验证。
