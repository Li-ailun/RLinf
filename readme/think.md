1,数据生成：
正常录制policy，vr接管后policy立即停止推理和输出动作。等待vr动作，然后直接在policy+vr连接处进行拼接。这样可以保证动作前后连续，跳帧无所谓，因为状态前后连续。
例如policy停止后，动作状态保持，等待vr，vr接着动作。中间等待过程即跳帧。直接两处拼接，则连续。这样解决了跳帧问题。

2，  1后的问题：
因为直接拼接，vr接管后人不能立即摇操，所以vr的前几帧动作会固定不动，如果影响训练。
后续应该把vr里不动的动作对应的状态和图像删去，最终拼接policy+运动的vr。
最终画面，状态，动作都要连续。

3，   1，2后的问题：
保证连续无跳帧后，因为policy输出的动作变化较大，所以曲线图里，policy曲线很崎岖，vr肯定会是平滑的。
如果影响训练，应该把生成的policy的动作曲线进行平滑处理。

4，（pi0.5的微调数据为15hz，policy执行频率也要15hz一致）主要就是因为policy是按照15hz输出动作的，vr是高频动作指令。
同样的话题指令更新频率下：
POLICY 的“新目标动作”按 15 Hz 更新；底层 /motion_target/... 等控制话题可以更高频发布，但高频发布并不意味着每次都是 policy 新生成的动作。它更多是在重复、保持或执行当前这个 15 Hz target。
而vr的动作在平滑的变化，所以记录的数据，vr天然比policy平滑。
π0.5+RTC 的 action target 更新频率为 15 Hz，而模型推理请求频率约为 1.5 Hz；一次推理输出一段动作序列，再由客户端以 15 Hz 逐步执行。

####
主要原因是policy输出的action chunk之间的action 变化大，本身不够平滑；加上policy的action更新频率也不高；再加上RTC虽然让动作衔接平滑，但是也不是完全平滑。
####

###
曲线描述：action的policy崎岖，vr平滑。state的policy和vr都平滑
所以，跟记录数据的频率关系不大，因为同样的频率记录，policy的state平滑，action崎岖。所以主要原因是polciy输出的动作之间变化较大
###


5，目前怀疑rtc前后衔接处跳变较大，后续应该写脚本检查rtc衔接处的数值。
如果action chunk较平滑，衔接处跳变，则后期离线平滑衔接处即可。


目前更准确的结论是：

POLICY曲线崎岖
        │
        ├── 普通chunk内部波动
        │      大多数较小
        │      但存在少量长尾尖峰
        │
        └── chunk boundary 14→0
               跳变显著更严重
               典型幅度约放大4倍



6，好像是rlinf需要把pi0.5的jax模型转换成pytorch模型，pytorch的rtc版本推理耗时约600ms，远高于pi0.5的230ms

SetFlow/OpenPI JAX：

15 Hz
prefetch @ 6


JAX π0.5 + RTC
client RTT ≈ 230 ms


230 / 66.7 ≈ 3.45 step
        ↓
按4步左右


6 + 4 ≈ 10
        ↓
新 chunk 正好能在 requery boundary 附近接上

所以：

0 1 2 3 4 5
            ↓ query
6 7 8 9
        ↓
      ready
        ↓
new 0 1 2 ...

而 RLinf Round 1：

prefetch @ 6


PyTorch CFG+RTC
        ↓
约530~600ms有效等待
        ↓
8~9 step


6 + 9 = 15
        ↓


old:
0 ... 14
        ↓
new:
0 ...
SetFlow/OpenPI JAX RTC 的约 230 ms 与 prefetch=6 → requery=10 的 4-step 窗口是匹配的；RLinf 当前 PyTorch CFG+RTC sampler 的计算路径明显更重，导致它错过第 10 步，通常拖到第 15 步才能切换。


所以导致pi0.5和setflow都是第六步申请rtc推理，第十步给出新的动作
而rlinf第六步申请，第十五步左右才给出新的动作
排除法需要先知道十五步开始平滑导致的动作差异大，还是就是单纯policy动作差异一直大
十步开始的新动作是否还会造成这么大的动作差异


rlinf平均第15，16步给出第六步的对应推理，把旧的第十六步和新的第九，十步进行平滑。
理论还是较平滑的，只是比setflow，pi0.5推理输出慢了五帧。
只要把配置从SetFlow：

request=6
ready≈240ms
switch=10


old_action_index=10
real_delay=4
rtc_delay=4

改成RLinf：

request=6
ready≈590ms
switch=15


old_action_index=15
real_delay=9
rtc_delay=4

输出终端就会是正常打印，而非黄色警告，rtc也在起作用。


如果可以确定rtc连贯，只是一次执行15个动作才开始平滑的话，不会造成曲线跳变的话，那就是其他问题。

即：
当前 RLinf 的 RTC 功能本身已经正常执行；日志里的首次 warning 并不代表 RTC 整体失效。当前真正的问题是继承自 OpenPI/SetFlow 的 3–4 step latency 配置不适合 RLinf 约 590 ms 的实际推理速度，导致 RTC guidance 使用的 delay 与客户端真实 handoff delay 不一致。

当前 RLinf 在旧 chunk 执行到约第 6 个 action 时，用当时的 observation 发起下一 chunk 推理；因为推理约需要 590 ms，机器人继续执行旧 chunk，通常到约第 15 个 action 时新 chunk 才返回。客户端会丢掉新 chunk 前 9 个已经过时的动作，从 new_chunk[9] 开始执行。问题在于 RTC server 仍按 4-step latency 做新旧 chunk 一致性 guidance，而真实 latency 是约 9 steps，因此实际 handoff 比 RTC 预期晚约 5 steps，这会削弱 RTC 对 chunk boundary 连贯性的保证。