# 2500 旧版 20D 数据录制

任务：`hang the wire stripper on the wall hook`。对应基础模型 `pi05_r1pro_finetune_2500`，右臂、右夹爪、左臂、左夹爪、腰部共 20D。

先按[2500 推理服务端指令](../推理功能.md/01_pi05_r1pro_finetune_2500_20d.md)启动服务，确认监听 `127.0.0.1:8000`，再在另一个交互终端执行。

## 正式录制

`--execute` 会控制真机；确认现场安全后使用。

```bash
cd /home/lixiang/PROJECT/RLinf

PROMPT='hang the wire stripper on the wall hook' \
ROLLOUT_ROOT=/home/lixiang/PROJECT/RLinf/datasets/r1pro_recap_2500_20d \
bash myscripts/record_tools/run_r1pro_recap_rollout.sh \
  --host 127.0.0.1 --port 8000 \
  --round-id 1 \
  --policy-id pi05_r1pro_finetune_2500 \
  --policy-layout 20d \
  --rate-hz 15 --requery-steps 20 --async-prefetch-steps 16 \
  --rtc-execution-horizon 10 \
  --enable-client-smoothing --smooth-transition-steps 4 \
  --publish-smooth-alpha 0.36 \
  --disable-gripper-stabilizer \
  --execute
```

这里沿用该模型既有命令，**显式设置**目标执行 20 步、第 16 步预取；不是通用脚本的默认时序。夹爪门控关闭，其他动作处理和安全检查保留。

成功保留：`S → R → 等待提示 → A`；失败保留：`F → R → 等待提示 → A`。开始及每条之间在 READY 按 Enter/Space。完整键盘与 VR 流程见[录制说明](README.md)。

## 目录与转换

本轮保留数据：`/home/lixiang/PROJECT/RLinf/datasets/r1pro_recap_2500_20d/round_001/accepted`。

同模型同任务续录直接重复命令。换轮次修改 `--round-id`，换策略同时更新实际服务端权重和 policy-id。试录去掉 `--execute` 并改用独立的 `_trial` 根目录；仍会连接 ROS，不是离线测试。

录完后使用[2500 的 LeRobot 转换指令](../数据转换功能/01_pi05_r1pro_finetune_2500_20d.md)，布局选 20D。
