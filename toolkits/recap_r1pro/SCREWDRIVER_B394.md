# R1 Pro 螺丝刀任务：b394-3000 推理与采集

2026-12-07。本入口切换任务资产，继续调用既有 native16 服务端和采集器；不重新转换权重，不修改 OpenPI 工程、环境或模型算子。同日按用户要求将共享native16时序更新为第15步预取、第25步切换（7000/b394均生效）；2500/20D默认时序未改。

## 固定配对

| 项目 | 默认值 |
| --- | --- |
| checkpoint | `checkpoints/openpi/pi05-r1pro-16d-fp32-b394-3000` |
| norm stats | 上述目录下 `lixiang/hang_screwdriver_on_tool_rack_16d/norm_stats.json` |
| prompt | `hang screwdriver on tool rack` |
| policy ID | `pi05-r1pro-16d-fp32-b394-3000` |
| 后端 | `native16`，普通 π0.5，并非训练后的 CFG |
| 精度与布局 | FP32/eager，左臂7＋左夹爪＋右臂7＋右夹爪；模型 H50×32，输出 H50×16 |
| 正式原始数据目录 | `datasets/r1pro_recap_screwdriver_b394_3000` |

服务端新增 `--norm-stats-path`，只允许用于普通 `native16`。必须指向存在的 `norm_stats.json`；加载前校验 state/actions 的 mean/std/q01/q99 均为16维有限数值。显式路径不存在或错误会报错，不会回退到盘子杯子的 stats。旧 `cfg20` 和 `native16-cfg` 不接受该覆盖参数，CFG 仍使用绑定在 checkpoint 中的资产。

## 终端1：模型服务端

```bash
cd /home/lixiang/PROJECT/RLinf
bash myscripts/inference_tools/run_r1pro_screwdriver_server.sh --port 8000
```

使用 RLinf 的 `.venv/bin/python`，默认加载上表模型、stats，并用螺丝刀 prompt 做普通推理和 RTC 预热。等待出现 `Serving R1 Pro policy` 后再启动客户端。

`--default-prompt` 只控制服务端预热；实际推理使用客户端发送的 prompt。因此服务端和采集端必须成对使用。当前握手校验16D布局，不验证具体任务或 checkpoint 身份；请核对启动日志和目标 host/port。

## 终端2：采集端

先进行试运行，使用独立 trial 目录：

```bash
cd /home/lixiang/PROJECT/RLinf
PROMPT='hang screwdriver on tool rack' \
ROLLOUT_ROOT=/home/lixiang/PROJECT/RLinf/datasets/r1pro_recap_screwdriver_b394_3000_trial \
bash myscripts/record_tools/run_r1pro_screwdriver_rollout.sh \
  --round-id 1 --host 127.0.0.1 --port 8000
```

这个 dry-run **仍连接 ROS 并调用既有控制切换服务**，不是纯离线检查。自动测试不会运行它。确认机器人环境、现场安全和时序后，真实执行采集命令为：

```bash
cd /home/lixiang/PROJECT/RLinf
PROMPT='hang screwdriver on tool rack' \
ROLLOUT_ROOT=/home/lixiang/PROJECT/RLinf/datasets/r1pro_recap_screwdriver_b394_3000 \
bash myscripts/record_tools/run_r1pro_screwdriver_rollout.sh \
  --round-id 1 --host 127.0.0.1 --port 8000 --execute
```

显式给出 `PROMPT`/`ROLLOUT_ROOT` 可以避免终端残留环境变量改变任务或数据目录。脚本自身不默认添加 `--execute`。控制端继续使用原 ROS Python 和 RLinf 内 ROS workspace，不往模型 Python 安装 ROS。

保留的数据位于：

```text
datasets/r1pro_recap_screwdriver_b394_3000/round_001/accepted/success/
datasets/r1pro_recap_screwdriver_b394_3000/round_001/accepted/failure/
datasets/r1pro_recap_screwdriver_b394_3000/round_001/accepted/correction/success/
datasets/r1pro_recap_screwdriver_b394_3000/round_001/accepted/correction/failure/
```

包含有效VR执行修正的回合进入correction分支。原始 staging 格式、16D LeRobot v2.1 导出方式不变，参见 [DUAL_INTERFACE.md](DUAL_INTERFACE.md)。正式导出从整轮accepted读取，只使用真实执行的数据，不能混入 trial/dry-run。

## 复用行为与边界

- 15 Hz、目标每25步切换、第15步异步预取、RTC延迟估计上限10，预留约0.667秒。RTC horizon 10、交叉淡化4步、EMA 0.36，以及夹爪防抖/反向锁定各7步保持不变。
- 初始无旧 chunk 时不启用 RTC；VR回交后的首次预取跳过 RTC，后续按既有逻辑启用。
- 保留 VR 接管/回交、键盘 Enter/Space 开始、S/F 分类、R 复位、A/D 去留；回到 READY 后须再次人工开始。
- 16D不发布腰部指令；内部raw20腰部字段仍只作反馈审计，不作为训练动作导出。
- 继承 FP32/eager、TF32关闭；不修改 GELU，不降为 BF16。
- 保留既有迟到结果和旧 chunk 消费处理，推理超过10步窗口时不保证恰好25步切换。此前b394日志RTC往返约0.527秒（中位数），新时序仍需实机验证。按时切换裁剪10步；delay=horizon=10时没有裁剪后软RTC尾段，仍保留客户端交叉淡化/EMA，详见DUAL_INTERFACE。
- 新入口不改变 RECAP 训练默认配置。螺丝刀数据收集完成后，训练也须使用对应数据、stats、prompt/资产身份，不可直接照搬盘子杯子的默认训练命令。

可通过 `R1PRO_NATIVE_CHECKPOINT` 或后置 CLI 参数进行显式覆盖；更换任务时必须一起核对 checkpoint、`--norm-stats-path`、服务端 warmup prompt、客户端 `PROMPT/--prompt`、`--policy-id` 和数据目录。脚本不会自动推断这些对应关系。

## 离线验证

新增测试执行真实 shell 委托链但用无副作用的末端捕获器替换模型/ROS启动；服务端测试使用微型FP32模型，并经过真实 DataConfig 检查显式stats覆盖。覆盖不回退旧资产、缺失/非文件/错误文件名/20D/非有限stats拒绝、CFG覆盖拒绝、参数转发及不隐式执行。

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=src:packages/openpi-client/src:. \
.venv/bin/python -m pytest -q \
  tests/unit_tests/test_r1pro_native_rtc.py \
  tests/unit_tests/test_r1pro_dual_interface_launchers.py
```

关闭 pytest 自动插件加载仅作用于该测试进程，避免当前终端的 ROS pytest 插件混入模型环境；未安装或修改依赖。离线测试通过不等同于 b394 全模型 GPU 推理或真机验证。

本次结果：以上45项入口/RTC测试通过；全部R1 Pro CPU回归231项通过；仓库752项单元测试收集成功（未执行分布式/GPU全集）。Ruff、Shell语法与diff空白检查通过。实际b394权重结构及norm stats摘要再次校验PASS。独立审查无阻塞问题；新增入口测试在大模型分配处使用微型替身，未覆盖完整GPU模型分配和推理。
