# VR correction capture: native16 / legacy20

2026-12-07：修复VR目标采集被写死为20D的问题。改动保留在RLinf工作区，未提交；没有修改OpenPI、环境、模型权重或现有数据，没有运行ROS节点/服务或真机。

## 当前行为

| 模型接口 | VR有效动作来源 | 采集布局 |
|---|---|---|
| 16D | 左右臂各7 + 左右夹爪各1，不订阅、不等待腰部目标 | 左臂、左夹爪、右臂、右夹爪 |
| 20D | 双臂、夹爪 + 腰部4，缺少或过期腰部目标仍拒绝 | 右臂、右夹爪、左臂、左夹爪、腰部 |

采集端沿用`--policy-layout`，native16/screwdriver启动器已自动传入，无需新增参数。启动日志打印`[intervention] layout=... required_components=... target_qos=best_effort/volatile`。目标话题订阅改为BEST_EFFORT + VOLATILE，兼容原日志里的BEST_EFFORT发布者，也可以接收RELIABLE发布者；没有修改控制命令publisher、模式服务或`/vr_pose`订阅。

仍需Mode 0新鲜心跳、当前generation的服务ACK，以及ACK之后收到的完整、新鲜、同步目标。过渡等待不写帧；无有效VR动作的correction仍禁止accept。未收到数据时约每秒打印`[intervention] waiting for valid ... targets: missing_components/...`，不再静默等待。

## 原始记录与训练数据

为兼容已录制数据，raw staging仍使用`state20`和`intervention_action20`容器。16D的真实VR动作先按左右顺序映射到raw20，末4列仅保存同帧腰部反馈；不是VR目标，不是保持指令，不会被发布。

新回合manifest新增：

```text
intervention_action_layout = r1pro_16d_left_first
intervention_torso_audit = feedback_only
intervention_action_semantics = mode0_absolute_target16_in_robot20_with_feedback_only_torso
```

导出时验证这些标记与policy布局一致，并验证腰部审计值等于同帧反馈；不一致直接报错。16D回合仍禁止导出成20D训练数据。历史没有新标记的VR记录保持原20D解释，不重写旧数据。

使用现有转换命令，16D必须带`--action-layout 16d`；要紧凑视频格式仍带`--image-storage video`。导出后的state/action是左先float32[16]，保留三路图像、task、is_success、done、intervention_flag和时序索引。20D使用`--action-layout 20d`。两个接口都继续使用LeRobot v2.1。

`recap_temporal_stitch.jsonl`增加每个来源回合的intervention布局/腰部审计标记；provenance增加`source_intervention_action_layouts`。历史`intervention_action_semantics=absolute_robot_facing_target20`标记仅为兼容严格RECAP校验保留，不能单独用它判断训练向量维度；查看`exported_action_layout`、`exported_action_semantics`和新增来源布局字段。现有原始切换跳变诊断仍按raw20计算，包含审计列，不等同于16D动作跳变量。

**边界：本次只取消16D腰部目标依赖。既有raw20审计仍要求有限的腰部反馈；没有改成完全不订阅/不依赖腰部反馈的新记录格式。**

## 实机复验

原启动命令不变。先按现有S/F、R、A/D流程结束当前回合，再退出并重新启动采集端；模型服务端无须因本次改动重启。

1. Enter/Space启动POLICY回合，至少记录一帧后再VR接管。
2. 确认出现`[control] phase -> intervention_active`，而不只是`waiting_intervention`。
3. S/F、R、A后应能保存到`accepted/correction/success`或`failure`。
4. manifest的`intervention_frame_count`应大于0，再转换新输出目录验证。

旧discarded回合缺失的VR动作没有被补造，原文件保持原样。

## 离线验证

```bash
cd /home/lixiang/PROJECT/RLinf
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=src:packages/openpi-client/src:.:tests/unit_tests \
.venv/bin/python -m pytest tests/unit_tests/test_r1pro_*.py -q
```

最终245项通过（62.29秒，264项依赖/CPU环境警告）；包含纯组装器、fake-ROS ACK/代次/新鲜度/QoS边界、真实collector→staging→LeRobot导出、16D/20D数据与训练loader回归。不代表实机VR采集已验收，也未执行全仓库硬件/分布式测试。

独立审查发现ROS导入训练依赖的问题，已用隔离进程失败测试复现后修正；实际`point-flow-sim` Python导入collector/core通过，未导入RLinf训练包/Torch，也没有安装依赖。旧VR配置的位置参数兼容性已恢复并测试。

实际ROS Humble的QoS兼容检查中，两种publisher可靠性均无ERROR；默认liveliness产生WARNING，明确AUTOMATIC后均为OK。这只是本地QoS检查，不是实时DDS收包验收。未改变运行配置的liveliness默认值。

非阻塞诊断限制：缺失组件会打印名称；过期/不同步目前只打印age/skew，不逐一列出相关组件。此细化日志留待后续，不影响拒绝无效动作的门禁。
