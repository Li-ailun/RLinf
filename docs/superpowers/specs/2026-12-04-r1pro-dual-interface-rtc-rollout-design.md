# R1 Pro 双接口 RTC 与 rollout 最小适配设计

状态：设计草案，待用户批准后实施。本文不代表功能已完成或实机已验收。

## 目标与已确认约束

保留现有 20D 推理、人工 VR 接管和 rollout 采集流程，同时为已转换的 16D FP32 π0.5 增加兼容接口。
用户已选择复用旧脚本，仅适配新权重后端与 16D，并明确保留 16D、20D 两种接口。

- 新权重：`checkpoints/openpi/pi05-r1pro-16d-fp32-7000`；使用 `openpi_rlinf`，参数和计算均为 FP32。
- 16D 顺序：左臂 7、左夹爪、右臂 7、右夹爪；模型内部 32D，action horizon 50。
- 旧机器人接口 20D 顺序：右臂 7、右夹爪、左臂 7、左夹爪、腰部 4。
- 仅修改 RLinf；不改 `/home/lixiang/PROJECT/openpi`、原 JAX 权重、现有转换结果或 GELU。
- 保留键盘、复位、VR 接管/回交、时序审计、success/failure、accept/discard 的既有语义。
- 暂不做真实 episode 数值对比，不自动启动机器人、ROS 控制服务或正式训练。
- 不在本次迁移 native RECAP CFG 算法，不将普通 SFT 兼容性等同于 CFG 训练完成。
- 不修改用户维护的根 `readme.md` 和 `readme/steps_simple.md`。

## 路线选择

用户已选定“旧脚本最小适配”，而不是重写控制与录制系统。

1. 采用：内部机器人控制、VR、raw staging 继续使用 20D；模型边界与训练导出增加显式 16D 映射。保留完整机器人目标证据，减少对已验证状态机的改动。
2. 不采用：将全部控制、录制和审计结构统一改成 16D。会影响旧 20D 功能、腰部记录与历史工具，不符合双接口要求。
3. 不采用：把 native 新权重直接交给旧 `openpi_cfg` 加载器。键布局不同，且该旧加载路径会选择性转 BF16。

第 1 条的具体边界安排是实现方建议，纳入本设计统一确认。

## 双接口与维度契约

旧启动方式和默认 20D 路径不变；通过显式 profile/参数选中 native 16D 路径。
新服务端 metadata 声明物理维度、动作顺序、内部维度、horizon、后端、精度；客户端须核对选定接口，不能仅靠收到数组的长度猜测布局。
16D 接口强制完整新契约；20D 接口保留对未升级旧服务端的兼容：允许已知旧 `cfg_model`/20D/32D/H50 metadata 缺少新增字段，按既有右先契约解释，若字段存在但冲突仍拒绝。不得通过强制新 metadata 破坏旧 20D 启动方式。

- 20D 路径：沿用现有 CFG 后端及现有协议，保持原来的模型配置行为。
- 16D 路径：客户端发送左先 `state16` 与左先绝对 RTC tail；服务端返回 `(50,16)` 左先绝对目标。
- 公共映射：`robot20[..., 8:16]` 与 `robot20[..., 0:8]` 拼接为 model16。禁止简单截取前 16 维。
- 返回转换：将 model16 的右臂组放回 robot20 的前 8 维，左臂组放回第 8～15 维；腰部由客户端控制策略补齐。
- 安全处理、平滑、夹爪稳态、发布及 raw 录制继续接收 robot20；所有左右相关掩码沿用原索引。
- 新 profile 使用新任务的 prompt、16D norm stats 与独立 rollout root/round provenance，不混用旧 20D 挂工具任务的默认 prompt 或统计。

16D 支持既有独立 ROS 客户端和 rollout 两种入口。独立客户端没有 episode 按键，将首次具备有效反馈且即将进入策略控制的时刻视为本次控制 session 的腰部锚定时刻；进程重启才建立新 session。rollout 仍在每次成功开始 episode 时重新锚定，禁止复用上一回合锚点。

## 原生模型与 RTC

新服务端从已有 native loader/config 加载，严格核对权重键、形状和参数 dtype；不重新转换 checkpoint。
复用现有 transform：三路相机、16D 状态、原任务 prompt、两臂 delta、夹爪绝对、对应量化统计归一化、32D padding。

RTC 复用 `openpi_cfg/cfg_rtc_sampler.py` 中与后端无关的 prefix schedule 和 VJP guidance；将速度函数接到 native 的 `build_prefix_cache`、`run_suffix`、`velocity_from_suffix`。
不把旧 HF 后端的其他 RTC 实现替换为当前已验证的 VJP 算法。

- 首次请求或 RTC 禁用时，直接使用原 native sampler，固定 observation/noise 下保持基线输出。
- RTC prefix 来自绝对机器人目标，每次按本次 observation 的 16D state 重新做 delta、normalize、pad32。
- 模型参数冻结，但 RTC 对当前 noisy actions 的 VJP 必须保留 autograd；不能用全局 inference mode 阻断它。
- 保留 `policy_timing` 的 RTC enabled、prefix length、delay、execution horizon 字段供旧队列使用。
- FP32、TF32、编译模式显式记录；先验证 eager，再验证可选编译。不得为达到延迟目标静默降精度。

正式控制 profile 依据 `readme/steps_simple.md`：15 Hz、模型输出 50 步、执行窗口 20 步、第 16 步预取、RTC execution horizon 10、SmoothStep 4 步、发布 EMA 0.36，以及现有夹爪 debounce7/lock7、阈值 20/60。
RTC horizon 10 与去噪积分步数 10 是不同参数。实际延迟裁剪继续按请求/接收时的消费索引计算，不写死为 4 步。
FP32 native RTC 是否满足实时窗口需另测耗时；沿用已有超时/结果未就绪逻辑，不宣称旧模型耗时仍成立。

## rollout、VR 与腰部

沿用旧脚本的控制所有权状态机和服务 ACK、新鲜度、generation 检查。接管时清除旧 chunk 和过期请求，停止 policy 发布/推理；回交从新 observation 开始，并保留既有 post-VR 首次预取跳过 RTC 的逻辑。
只录制有效 POLICY/intervention 行，不将交接等待区间补成行为帧；整个 correction episode 保留。
维持原有 Mode 0/2 解释及 Mode 1 的既有映射，不在本次增加新的腰部控制模式。

用户确认 16D 策略期腰部目标固定为本 episode 开始时的反馈姿态，VR 仍沿用旧控制。

- 在 episode 成功开始时捕获并校验腰部锚点；新 episode 重新捕获。不得使用固定常量或每个推理请求的实时反馈替代锚点。
- 16D 模型不预测腰部，原始 20D 数据仍保留实际腰部状态/目标。
- VR 可能改变腰部，回交不能直接跳回旧锚点。实现方建议：仅在新 16D profile 上，复用既有 `MAX_STEP_DELTA` 的腰部限幅，以当前反馈为起点向锚点过渡；不全局打开双臂硬限幅，不改变旧 20D 行为。
- 腰部限幅作用于最终发布目标，即在 crossfade/EMA 等处理之后进行，并以本次有效腰反馈为参考；记录限幅后的实际目标，不能让 EMA 再突破限幅。
- 本次不新增传感器反馈新鲜度策略或修改复位完成判据，沿用旧控制信号/ACK 门禁。在新 16D 锚定和发布边界额外明确腰反馈必须存在且为有限值，否则拒绝启动或暂停行为录制并停止新策略发布；不得把无效反馈当作 hold 目标发送。反馈恢复后的继续执行沿用显式控制恢复流程，不靠异步旧结果自动恢复。此检查不等于证明反馈新鲜或腰部已到位，实机验收边界中须如实说明。
- 腰部过渡后实际发布的目标进入 raw 审计。复位仍仅按旧脚本控制双臂/夹爪，不新增腰部复位动作。

键盘流程维持：Enter/Space 开始；S/F 封存暂停；R 复位；复位后 A/D 保留或丢弃；回到 READY，下一轮仍需 Enter/Space。

## 数据导出与训练兼容

原始 staging 保留 `state20`、POLICY 实际发布后的 `action20`、VR 的有效 `intervention_action20`、模型原始动作审计、图像及 timeline。
LeRobot finalizer 增加显式输出布局：旧默认 20D 不变；16D 导出在写帧时对状态和实际行为动作使用同一左先映射，同步 feature shape/names。

- 16D `observation.state` 和 `action` 均为 float32[16]，action 保持绝对目标。
- POLICY 使用安全处理/平滑/夹爪稳态后成功发布的动作，而非模型 raw action；VR 使用实际捕获且通过有效性检查的目标。
- 不在保存或导出时提前做 delta；训练 transform 只对两组 7 轴做一次 delta，夹爪保持绝对。
- 保留三路相机、task/prompt、episode/frame 唯一索引、15 Hz 逻辑时间、is_success、done、intervention_flag、action_source、source_segment_index 及审计字段。
- provenance 分别声明 raw robot20 和 exported layout16/20；现有 `absolute_robot_facing_target20` 严格校验不得因修改字符串而被绕过。
- 16D/20D 分别导出到新目录，不覆盖历史数据、不混用两种 norm stats。保持当前 LeRobot v2.1 路线，并检查实际生成版本。
- 为 native SFT 注册 R1 Pro loader 路由，复用 `pi05_r1pro_16d_delta` 和官方 loader；提供独立 sft smoke 配置，不改变现有 eval 配置用途。
- 为 ValueDataset、critic 输入 transform、compute_advantages 的机器人映射增加显式 16D 支持，保留旧 `r1pro` 20D 行为。
- RECAP mixed 数据按 rollout 计算 returns，失败标签不得被 SFT 的全成功逻辑覆盖；intervention forced-positive 和 episode outcome 逻辑保持不变。
- CFG 数据侧只做维度、统计、prompt、advantage 保留及 loader 兼容检查。native CFG 模型/worker 的训练实现不属于本次；不能仅改 `model_type` 冒充接通。

“可训练”在本次的验收含义是：实际导出的数据能进入相应 loader/transform，标签与动作数值正确；对 native 普通 SFT 另做小规模 loss/gradient 检查。不是正式训练效果保证，也不是建议把失败策略帧全部拿去普通行为克隆。

## 验收与交付

优先扩展现有测试，使用临时合成数据和 fake ROS/transport；不直接运行 collector 的 `--mock-policy`，因为它仍可能调用真实控制切换服务。

1. 双接口映射：两臂、夹爪、腰部用不同哨兵，验证 20→16→20 的顺序、独立腰锚、无重复 delta；20D 默认行为回归。
2. native 服务：相机/状态/RTC shape 与有限值校验，metadata 不匹配拒绝；无 RTC 与固定噪声原生输出一致。
3. RTC：VJP 能求导、无 NaN/Inf、短 prefix/padding/延迟边界正确；连续请求及异步过期结果丢弃。实际 checkpoint GPU smoke 和延迟测量单独报告环境限制。
4. 控制回归：POLICY→VR→POLICY、ACK 等待、失效反馈、reset/READY、旧请求不能跨 generation/episode；新腰锚生命周期和限幅单测。
5. 数据往返：合成成功、失败及 correction 两类结果，导出 16D 和 20D；逐帧核对真实动作来源、标签、图像、索引和等待区间排除。
6. 数据进入训练：实际 loader 获取三路相机、正确 prompt、state32、H50/action32 和末尾 padding；窗口不跨 episode；16D/20D stats 不可混用。
7. RECAP：returns 成功/失败精确值、ValueDataset 16D 初始化及 sidecar join；advantage 侧干预强制 positive、唯一键和过期 sidecar 拒绝。没有训练好的匹配 critic 时，以已明确标识的测试替身验证逻辑，不生成冒充正式结果的 sidecar。
8. native SFT smoke：先检查单 batch loss/gradient 有限；资源不足时说明未完成项，不静默换 BF16 或把 loader 通过写成训练通过。

交付包含独立的 16D/20D 启动与导出命令、实际测试记录、已验证/未验证边界。用户的旧数据、原 checkpoint 和旧启动默认值保持不变。

## 主要落点

- 模型接口：`rlinf/models/embodiment/openpi_rlinf/`、`myscripts/inference_tools/serve_r1pro_policy.py`。
- 维度桥接与旧控制：`myscripts/inference_tools/r1pro_action_utils.py`、`r1pro_ros_client_node.py`、`myscripts/record_tools/r1pro_recap_rollout_node.py`。
- 导出：`myscripts/record_tools/finalize_lerobot_dataset.py`，必要的 provenance 识别代码。
- 数据适配：`rlinf/data/datasets/openpi_rlinf/`、`rlinf/data/datasets/recap/value_dataset.py`、value checkpoint transform 与 advantage key mappings。
- 配置和测试：新增双接口明确 profile 与临时数据集 smoke，扩展现有 R1 Pro 单测；不重写 VR 桥接与 staging 核心。
