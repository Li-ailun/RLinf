# R1 Pro native16 / legacy20 deployment

2026-12-04：本次适配在当前RLinf工作区，未提交。不改OpenPI工程、环境、原JAX模型、转换权重或GELU；用户维护的readme文件未改。

## 已接入的功能与边界

| 接口 | 服务端后端 | wire / LeRobot布局 | 模型空间 |
|---|---|---|---|
| 新16D | `openpi_rlinf` FP32，普通π0.5 + RTC | 左臂7、左夹爪、右臂7、右夹爪 | H50 × 32 |
| 旧20D | 原 `openpi_cfg` / `cfg20` 路径 | 右臂7、右夹爪、左臂7、左夹爪、腰4 | H50 × 32 |

保留异步请求、实际队列延迟裁剪、交叉淡化、EMA、夹爪防抖、VR接管/回交、键盘S/F分类、A/D去留和复位后READY。native16不创建、不调用腰部publisher，包括hold/异常停止；也没有腰部锚点、回交腰部过渡或腰部复位。

内部raw staging仍为robot20。native16的POLICY腰部槽仅保存反馈审计值，manifest标明`policy_torso_commanded=false`和`policy_torso_audit=feedback_only`。当前仍要求完整且有限的双臂、夹爪、腰部反馈以保持raw20审计有效；这不等于新鲜度或到位检查。VR控制路径没有新增腰部命令。

本次没有迁移native CFG训练算法。数据/普通SFT smoke通过不意味着CFG训练已接通；不要把新权重直接交给旧`openpi_cfg`模型加载器。

## 实时性警告

新profile保留既定15Hz、执行20步、第16步预取、RTC horizon10、交叉淡化4步、EMA0.36，以及夹爪debounce7/lock7、阈值20/60。RTC horizon不是去噪迭代次数，也不是模型输出长度。

实际RTX3090离线测试中，FP32 eager普通推理重复请求约0.51秒，RTC约0.59秒（单次样本，不是稳定分位数）。**超过4个控制周期约0.267秒的预取窗口**，尚未通过这组时序的实机实时性验收。原有迟到结果/旧chunk继续消费/耗尽hold逻辑保留，不保证实际每次恰好20步切换。旧delay cap4也不能代表新模型真实延迟。

没有为提速改成BF16/TF32或修改GELU。后续需要在保持精度的前提下测量加速方案，或重新验证预取时机和delay配置；不要把本次功能验证直接当成安全正式采集验收。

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

只转换真实执行后accepted的数据，使用新的输出目录：

```bash
cd /home/lixiang/PROJECT/RLinf
.venv/bin/python myscripts/record_tools/finalize_lerobot_dataset.py \
  --input datasets/r1pro_recap_native16/round_001/accepted \
  --output datasets/lerobot/r1pro_native16_round_001 \
  --repo-id lixiang/r1pro_native16_round_001 \
  --action-layout 16d --image-storage video --fps 15 --image-writer-threads 8
```

16D导出保留三路图像、任务、success/failure、done、intervention_flag、source segment和时序审计；state/action为左先float32[16]。动作是实际发布/VR执行的绝对目标，不是原始网络预测。训练时才执行双臂delta、夹爪绝对、pad32；不重复做delta。

`--image-storage video`对齐OpenPI的LeRobot v2.1视频布局：每个episode每路相机一个AV1 MP4，数值和标签另存Parquet。使用当前LeRobot的`libsvtav1 / yuv420p / CRF30 / GOP2`默认编码设置；视频有损压缩，但state/action保持float32、标签和索引不变。保留采集分辨率与指定fps，不增加缩放或抽帧。适用于16D和20D。

为兼容旧命令，不传该选项仍是原`image`模式。需要小体积数据集时务必加`--image-storage video`。原始accepted staging不会删除；LeRobot仅清理新输出目录中已编码的临时PNG。每个视频编码后校验帧数，异常直接报错、不静默改编码器；中断或失败会留下不完整输出目录，检查后换一个新输出路径重试，不会覆盖历史数据。编码器来自PyAV，无须修改系统ffmpeg或Python环境。实际压缩比例依画面内容和episode长度而异，正式数据转换未在此次自动测试中执行。

视频模式新增9项回归测试：真实AV1编码/解码、RGB顺序、逐帧PTS、16D/20D数值及标签与image模式一致、原始文件哈希不变、编码失败/少帧拒绝、分辨率变化拒绝，以及现有ValueDataset与SFT loader读取。加入这些测试后的相关CPU回归为131通过、1个既有可选依赖跳过。

native16回合禁止导出20D：未发布的腰部反馈不能伪造为训练动作。历史20D可维持默认20D导出，也可显式投影16D。不同布局使用不同目录和匹配norm stats；不完整或矛盾的来源标记会报错。dry-run默认拒绝用于训练导出。

## 旧20D

旧命令、模型和默认值不变：

```bash
bash myscripts/inference_tools/run_r1pro_policy_server.sh \
  checkpoints/torch/pi05_r1pro_finetune_2500 \
  checkpoints/torch/pi05_r1pro_finetune_2500 \
  --guidance-scale 1.0 --port 8000
```

采集继续使用`myscripts/record_tools/run_r1pro_recap_rollout.sh`；默认`--policy-layout 20d`。原正式平滑参数仍按你维护的`readme/steps_simple.md`显式传入。finalizer默认`--action-layout 20d`。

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
