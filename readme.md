#####
终端 1：推理服务端
当前使用初始 R1 Pro π0.5 权重：
cd /home/lixiang/PROJECT/RLinf

bash toolkits/recap_r1pro/run_r1pro_policy_server.sh \
  /home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500 \
  /home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500 \
  --guidance-scale 1.0 \
  --port 8000
这里：
第一个路径：模型权重
第二个路径：R1 Pro normalization assets
8000：WebSocket 端口
服务端 warmup 完成并显示类似以下信息后再启动通讯端：
Serving R1 Pro policy on ws://0.0.0.0:8000


#####
终端 2：通讯与数据采集端
先做 dry-run，不发布机器人动作：
cd /home/lixiang/PROJECT/RLinf

PROMPT="hang the wire stripper on the wall hook" \
bash toolkits/recap_r1pro/run_r1pro_recap_rollout.sh
正式实机执行和采集：
cd /home/lixiang/PROJECT/RLinf

PROMPT="hang the wire stripper on the wall hook" \
bash toolkits/recap_r1pro/run_r1pro_recap_rollout.sh --execute
默认通讯参数是：
WebSocket host: 127.0.0.1
WebSocket port: 8000
控制频率:       15 Hz
requery:        10 steps
RTC horizon:    10 steps
异步预取:       第 6 step

#####
键盘操作：
Enter/Space  开始当前 episode
S            保存为 success
F            保存为 failure
D            丢弃当前 episode
Esc          软件急停并丢弃当前 episode
R            双臂复位
Enter/Space  复位结束后开始下一 episode
Q            READY 状态下退出



#####
codex进度记录在：
/home/lixiang/PROJECT/RLinf/toolkits/recap_r1pro/README.md