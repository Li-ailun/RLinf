# RTC、异步预取与动作平滑

这些是采集端或独立 ROS 客户端的选项。通用客户端默认按下表；三个正式任务的实际配置见[任务对照](README.md#按任务启动)。夹爪开关不改动本页行为。

## 预取与重规划

| 客户端参数 | 通用默认 | 实际作用 |
| --- | --- | --- |
| `--rate-hz` | 15 Hz | 客户端控制频率 |
| `--requery-steps` | 10 步 | 目标切换点；同步时在该点重新阻塞查询 |
| `--async-prefetch-steps` | 6 步 | 从当前 chunk 已取多少步时开始后台请求 |
| `--sync-infer` | 不传 | 改为阻塞请求；不再异步预取，也不运行 RTC 路径 |
| `--disable-rtc` | 不传 | 关闭 RTC 请求字段和 RTC 队列延迟裁剪；保留异步预取 |
| `--rtc-execution-horizon` | 10 步 | 服务端 RTC 前缀约束窗口，不是模型输出长度或去噪步数 |
| `--rtc-initial-inference-delay-steps` | 3 步 | 尚无稳态耗时样本时的初始延迟估计 |
| `--rtc-max-inference-delay-steps` | 4 步 | RTC **输入估计**的上限，0 表示不使用这个上限；两个 16D 启动器为 10 |
| `--rtc-max-guidance-weight` | 10.0 | RTC 前缀引导权重上限，不是模型 CFG 的 `--guidance-scale` |
| `--rtc-prefix-attention-schedule` | `exp` | RTC 前缀权重方案，另有 `linear`、`ones`、`zeros` |

启用 RTC 时，客户端提供旧 chunk 尚未消费的部分和延迟估计，兼容服务端在采样时约束新 chunk。估计考虑已经观测到的请求耗时和计划切换点，受上表上限截断。客户端真正切换时，另按「切换时旧 chunk 下标 − 发请求时下标」裁剪新 chunk 开头，至少保留一帧；这个实际裁剪量不由 RTC 输入估计上限决定。

例如 16D 任务 15 Hz、在第 15 步预取、第 25 步切换，名义等待为 10 步（约 0.667 秒）。按时切换时从新 chunk 的 50 步中裁去前 10 步；RTC 输入 delay 与 horizon 都为 10，直接约束等待区间，不另留切换后的软约束尾段。迟到则继续消费旧 chunk，耗尽时保持最后安全目标等待，不保证严格第 25 步切换。2500 的旧 20D 任务仍是 16→20、约 0.267 秒等待，不能照搬 16D 的延迟设置。

初始没有旧 chunk，服务端做普通推理。VR 回交后使用新的初始 chunk，第一次预取也跳过 RTC 引导，仅这一请求不带 RTC 字段；异步调度和原有队列裁剪仍有效，随后恢复。不过显式全局关闭 RTC 时，其队列裁剪也关闭。

## 客户端平滑与限幅

| 客户端参数 | 默认与联动 |
| --- | --- |
| `--enable-client-smoothing` | 通用客户端先保留平滑；当服务端确认 RTC 后，若未传此项，会关掉交叉淡化和 EMA。三个正式任务已显式传入，RTC 生效后仍保留平滑。 |
| `--smooth-transition-steps` | 通用和三个任务均为 4 步。重规划切换时在旧尾和新头间做 SmoothStep，实际步数不超过两段可用长度。0 或 `--disable-action-smoothing` 关闭交叉淡化，即使已设置 `--enable-client-smoothing`。 |
| `--publish-smooth-alpha` | 通用 0.35，三个任务为 0.36。EMA 为 `(1 − α) × 上一处理目标 + α × 本次目标`，α 限制在 `[0, 1]`；越小越平滑但响应越慢，1 无平滑效果。`--disable-publish-smoothing` 单独关闭 EMA。 |
| `--enable-step-limit` | 硬单步限幅默认关闭。打开后以当前反馈为基准限制双臂和腰部目标差值（双臂 0.030、腰部 0.020，按各关节反馈的原生位置单位），不对夹爪做单步限幅；`--disable-step-limit` 优先于开启。 |

交叉淡化和 EMA 不作用于夹爪；它们处理双臂与原 20D 腰部，不使 16D 发腰部命令。绝对范围限幅默认打开并作用于夹爪（命令范围 0–100），不是夹爪防抖。源码另有 `--disable-abs-clip`，不要将它用于关闭夹爪门控或作为实机建议。`--force-fixed-torso-target` 为旧 20D 的可选固定腰部目标，16D 会拒绝此项。

排查时先核对启动日志的 `infer_mode`、`rtc_enabled`、`action_smoothing`、`publish_smoothing` 及夹爪状态行的 `configured_abs_clip` / `configured_step_limit`；运行中再看 `[rtc] server confirmed`、`prefetch_at_…`、切换时的 `old_action_index`、`real_delay` 和 `clamped_delay`。RTC 请求已发送不代表服务端一定支持或执行 RTC；同样，离线耗时不代表现场能按时交接。
