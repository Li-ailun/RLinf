RLinf 官方 RECAP 在数据集层面只有 sft 和 rollout 两类：SFT 是已知成功的高质量轨迹并全部标 positive；rollout 是在线 experience，按 success/failure 计算 return 后再通过 Value/Advantage 区分 positive/negative。PI 原始 RECAP 的 human correction 不是第三种 dataset type，而是 rollout 中的一种特殊 frame——整个 correction episode 仍属于 rollout，但真正由人工执行的 correction action 强制 positive。RLinf 通用实现没有原生区分这种 frame，所以我们用 intervention_flag 补上这个规则。



是对的，而且 Git 历史能明确证明。

RLinf 官方最初加入 RECAP 的提交是：

```text
3b41eba6b feat(embodied): add Pi0.6 RECAP pipeline (#1015)
```

该版本的标签逻辑只有：

```python
if dataset_type == "sft":
    advantage = True
else:
    advantage = advantage_continuous >= threshold
```

没有：

```python
intervention_flag
action_source
forced_positive
```

你当前 R1 Pro 仓库中的 intervention 逻辑是在个人 fork 后续提交 `cf029d61`、`228a9f67` 中加入的。当前 `origin` 也是：

```text
https://github.com/Li-ailun/RLinf.git
```

不是 `RLinf/RLinf` 官方仓库。

为什么 RLinf 官方版本没有 correction 特殊处理？

核心原因是 RLinf 公开的是 RECAP 的“离线训练流水线”，不是 PI 完整的人在环采集系统。

RLinf 官方支持的范围是：

```text
已有 LeRobot 数据
  ↓
compute_returns
  ↓
Value Model
  ↓
compute_advantages
  ↓
CFG training
```

官方文档也将其描述成“四阶段 offline pipeline”，示例数据是：

- LIBERO SFT expert demonstrations
- π0.5 policy rollout success/failure

LIBERO 示例中没有 VR 接管，也没有 policy→human→policy 的控制切换，所以其数据没有理由包含 `intervention_flag`。[RLinf RECAP 官方文档](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/recap.html)

换言之，RLinf 实现复现了：

- success/failure reward
- return
- Value Model
- N-step advantage
- quantile threshold
- advantage-conditioned CFG

但没有提供：

- VR/遥操作接管协议
- policy 与人工控制权切换
- intervention action 的逐帧来源记录
- correction frame forced-positive
- correction episode 的真机采集器

这更像是实现范围的选择，不一定是作者“不知道论文规则”。RLinf 的官方复现实验只需要 SFT + autonomous rollout，就能验证离线 advantage-conditioned policy optimization；human correction 并不是其 LIBERO recipe 的必要输入。

为什么不能由 RLinf 自动推断 correction？

普通 LeRobot 数据只有：

```text
observation
action
episode_index
frame_index
is_success
```

对于某个 `action`，它无法判断：

```text
这是 policy 输出？
还是人工 VR 接管动作？
```

即使一个 episode 最终成功，也不能反推出哪些帧是 intervention。因此必须在采集时额外记录 provenance：

```text
intervention_flag
action_source
source_segment_index
```

这正是我们 R1 Pro 扩展补充的部分。

当前实现关系是：

```text
PI RECAP 论文
├── episode outcome 决定 reward/return
├──普通 rollout frame 按 advantage threshold
└──人工 correction action 强制 positive
                ↓
RLinf 官方实现
├── outcome / return / value / advantage / CFG
└──没有 intervention frame provenance
                ↓
R1 Pro 本地扩展
├──采集时记录 intervention_flag
├──LeRobot 转换时保留该字段
├──advantage_continuous 保持原值
├──final_advantage = threshold_positive OR intervention_flag
└──CFG loader 拒绝 negative intervention frame
```

所以最严谨的结论是：

> 我们不是拿到了 PI 内部 RECAP 源码，而是以 PI 论文公开的 correction 规则为算法依据，在 RLinf 的离线 RECAP 流水线上补齐了 R1 Pro 真机 intervention provenance 和 forced-positive 逻辑。

它在 correction 的核心监督语义上与论文一致，但以下工程细节属于我们的实现，不能声称与 PI 内部代码逐行一致：

- 20D R1 Pro VR 通讯协议
- policy/VR 时序拼接
- transition wait 的排除
- H=50 跨 source boundary 不做 mask
- 15 Hz active-control timeline 重构
- 数据审计和 fail-closed 校验

Physical Intelligence 的公开 `openpi` 目前仍没有完整公开 Value、Advantage、CFG 和 human-correction integration；相关公开 issue 也仍在询问这套代码何时开放。[OpenPI issue #857](https://github.com/Physical-Intelligence/openpi/issues/857)