粘贴的文本 (1)(20260819-074713).txt
文档

这次输出非常关键。现在已经有了直接的源码证据：RLinf 慢不只是“PyTorch 版本可能慢”，而是当前 PyTorch CFG + RTC sampler 的计算量本身就比 SetFlow/OpenPI JAX RTC 更重。

最关键的是这三点。

第一，当前 RTC 每一个 flow 去噪 step 都在做 autograd/VJP：

with torch.enable_grad():
    differentiable_x = x_t.detach().requires_grad_(True)


    base_velocity = base_velocity_fn(differentiable_x)


    ...


    correction = torch.autograd.grad(
        outputs=x1_estimate,
        inputs=differentiable_x,
        grad_outputs=error,
    )[0]

所以这不是普通 inference：

forward → forward → forward ...

而是每一步：

forward
  ↓
构建计算图
  ↓
autograd.grad / VJP
  ↓
RTC correction

如果 num_steps=10，那么就是 10 次这样的 VJP。

第二，而且更关键：如果当前 guidance_type 是 positive 或 negative，那么 每一个 denoise step 还会先算两遍 velocity：

unconditional = model.denoise_step(...)


conditional = model.denoise_step(...)


scale = float(model.config.cfgrl_guidance_scale)


return (1.0 - scale) * unconditional + scale * conditional

也就是说，即使：

guidance_scale = 1.0

这段代码也不会跳过 unconditional。

仍然是：

unconditional forward
        +
conditional forward
        ↓
CFG mixing
        ↓
autograd.grad 再反传穿过这个 CFG velocity

所以如果 Round 1 当前真的是：

guidance_type = positive/negative
guidance_scale = 1.0
num_steps = 10

那么一次 RTC inference 大致是：

prefix unconditional forward
prefix conditional forward


然后 10 个 flow step：


step 1:
    unconditional denoise
    conditional denoise
    VJP backward


step 2:
    unconditional denoise
    conditional denoise
    VJP backward


...


step 10:
    unconditional denoise
    conditional denoise
    VJP backward

也就是至少：

20 次 denoise forward + 10 次穿过 denoiser 的 VJP/backward + 2 次 prefix/cache forward。

这个计算量已经非常大了。

第三，我们之前查：

torch.compile

在当前这几个关键文件里完全没有结果。

而这个 sampling loop 是：

while time >= -dt / 2:
    ...
    velocity = apply_rtc_velocity_guidance(...)
    x_t = x_t + dt * velocity

也就是一个 Python eager while loop。

因此当前很可能是：

PyTorch eager
    ×
10 flow steps
    ×
CFG 双 denoise
    ×
每一步 autograd/VJP

这已经足以解释为什么它会明显慢于以前的 JAX OpenPI RTC。

和 SetFlow 的 JAX RTC 对比就很清楚了

之前 SetFlow/OpenPI JAX：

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

所以你之前的理解现在可以进一步升级成：

SetFlow/OpenPI JAX RTC 的约 230 ms 与 prefetch=6 → requery=10 的 4-step 窗口是匹配的；RLinf 当前 PyTorch CFG+RTC sampler 的计算路径明显更重，导致它错过第 10 步，通常拖到第 15 步才能切换。

而且这里可能存在一个非常直接的“冗余计算”

这个我要重点标出来。

假设 Round 1：

guidance_scale = 1.0

数学上：

v=(1−s)v
u
	​

+sv
c
	​


当：

s=1

就是：

v=v
c
	​


也就是说 theoretically 根本不需要：

unconditional

但是当前代码还是：

unconditional = model.denoise_step(...)


conditional = model.denoise_step(...)


scale = 1.0


return 0.0 * unconditional + 1.0 * conditional

因此如果当前 guidance_type != no_guide：

Round 1 即使 guidance_scale=1.0，也可能每个 flow step 白算一遍 unconditional denoise。

这很可能是一个相当大的性能损失。

而且不仅是 forward 白算，因为：

torch.autograd.grad(...)

是在 CFG 混合之后做的，理论上计算图里 unconditional 分支也已经建立了。即便乘数为 0，是否被 PyTorch 自动彻底裁掉不能想当然依赖；从当前代码结构看，它至少明确产生了 unconditional forward 的计算成本。

现在只差最后一个信息

我们需要确认你 Round 1 实际配置到底是什么：

guidance_type = ?
cfgrl_guidance_scale = ?
num_steps = ?
dtype = ?

特别是第一个。

你执行：

cd /home/lixiang/PROJECT/RLinf


echo "========== ACTUAL CFG CONFIG =========="


grep -RInE \
'guidance_type|cfgrl_guidance_scale|guidance_scale|num_steps|positive_only_conditional' \
toolkits/recap_r1pro \
rlinf/models/embodiment/openpi_cfg \
--include='*.py' \
--include='*.sh' \
--include='*.yaml' \
--include='*.yml' \
2>/dev/null | head -300

再执行：

cd /home/lixiang/PROJECT/RLinf


sed -n '1,280p' \
rlinf/models/embodiment/openpi_cfg/r1pro_policy_adapter.py

把这两个输出给我。

如果我们最后确认是：

num_steps = 10
guidance_type = positive
guidance_scale = 1.0

那我基本可以判断：

当前 RLinf 500～600 ms 的主要原因已经找到了：不是网络，不是 15 Hz client，也不是 requery_steps 设置错，而是当前 PyTorch RTC 路径每一步在执行 CFG 双 denoise + VJP/autograd，并且没有看到 JAX/XLA 那样的整体 JIT 编译优化。

尤其如果 scale=1.0 仍做双 forward，这里还有一个很明确的优化机会：Round 1 基座推理完全可以 fast-path 到单 conditional velocity，同时保留 RTC；不需要修改机器人执行逻辑。

这一步先只确认，不改代码。确认后我们再判断怎样优化到接近 SetFlow 的 230 ms。

粘贴的文本 (1)(20260819-074930).txt
文档

对，这次基本把“为什么 RLinf 明显比 SetFlow/OpenPI JAX 慢”查到了，而且已经不是单纯猜测“PyTorch 比 JAX 慢”。

你当前这套 RLinf 推理路径里，有两个非常明确的额外计算开销。

第一，RTC 每个去噪 step 都明确执行一次 VJP：

with torch.enable_grad():
    differentiable_x = x_t.detach().requires_grad_(True)


    base_velocity = base_velocity_fn(differentiable_x)


    ...


    correction = torch.autograd.grad(
        outputs=x1_estimate,
        inputs=differentiable_x,
        grad_outputs=error,
    )[0]

所以 RTC 的每一步不是普通前向，而是：

denoiser forward
      ↓
构建关于 x_t 的计算图
      ↓
torch.autograd.grad / VJP
      ↓
RTC correction

这本身是 RTC 算法需要的，不是 bug。问题在于当前是 PyTorch eager 做这件事，而你之前 SetFlow/OpenPI 是 JAX/XLA RTC。

更重要的是第二点：你现在 guidance scale = 1.0 时，代码仍然白算了一整条 unconditional 分支。

当前 sampler 明确写的是：

unconditional = model.denoise_step(...)


conditional = model.denoise_step(...)


scale = float(model.config.cfgrl_guidance_scale)


return (1.0 - scale) * unconditional + scale * conditional

而 Round 1 启动时我们用的是：

--guidance-scale 1.0

所以数学上：

v=(1−1)v
u
	​

+1v
c
	​

=v
c
	​


也就是说当前真正需要的只是：

conditional velocity

但程序实际上做的是：

unconditional forward   ← 完整算一遍
          +
conditional forward     ← 再完整算一遍
          ↓
0 × unconditional + 1 × conditional

unconditional 那一遍 forward 对最终数值完全没有贡献。

并且源码还显示 positive_only_conditional=True 是由 R1Pro server 设置进去的，默认模型配置里的：

num_steps = 10
cfgrl_guidance_scale = 1.0
guidance_type = "positive"

也和我们当前 Round 1 的工作方式吻合。

所以一次 RTC inference 大致就变成了：

先构建：
unconditional prefix/cache
conditional prefix/cache


然后 10 个 flow steps：


step 1
  ├─ unconditional denoise
  ├─ conditional denoise
  └─ RTC VJP


step 2
  ├─ unconditional denoise
  ├─ conditional denoise
  └─ RTC VJP


...


step 10
  ├─ unconditional denoise
  ├─ conditional denoise
  └─ RTC VJP

也就是大致：

20 次 denoise forward
+
10 次 VJP/autograd
+
2 次 prefix/cache forward

而且目前关键 sampler/adapter 中我们没有看到 torch.compile。

这就很好地解释了为什么：

SetFlow / OpenPI JAX RTC
≈ 230 ms


          ↓ 大约 2.3~2.6×


RLinf PyTorch CFG+RTC
≈ 530~600 ms effective latency

这里的差距不是单纯因为“PyTorch 天生慢一倍”。

更准确的原因是：

SetFlow / OpenPI JAX
π0.5
+ RTC VJP
+ JAX/XLA JIT
+ 单策略 velocity
          ↓
≈230 ms




RLinf
π0.5
+ CFG 双 velocity
+ RTC VJP
+ PyTorch eager
          ↓
≈500~600 ms

还有一个非常重要的细节。

R1ProCfgPolicy.__init__() 虽然做了：

self._model.eval()
self._model.requires_grad_(False)

但这并不能消除 RTC 的 autograd 开销。

因为 RTC 后面主动：

differentiable_x.requires_grad_(True)

它不需要算模型参数梯度，但必须算：

∂x
t
	​

∂x
1
	​

	​


所以计算图仍然必须建立，VJP 仍然需要执行。

这正是 RTC 的原理。

现在最值得优化的不是先把 RTC 去掉

因为 RTC 是我们为了 chunk 连续性加的，直接删 RTC 会改变部署算法。

第一优先级应该是：

guidance_scale == 1.0 时增加 mathematically exact fast path，完全跳过 unconditional 分支。

也就是从当前：

unconditional
      +
conditional
      ↓
0 × uncond + 1 × cond

变成：

conditional only

同时连：

unconditional prefix/cache

也可以不构建。

这不是近似优化。

在 scale=1.0 下：

(1−s)v
u
	​

+sv
c
	​

=v
c
	​


对 RTC VJP 同样成立：

∇
x
	​

[(1−s)v
u
	​

+sv
c
	​

]=∇
x
	​

v
c
	​


因为：

1−s=0

所以理论上 action 输出和 RTC 数学目标都不应该改变，只是把系数为零的分支真正删掉。

如果这一项优化后，原本每 step：

2 forward + VJP

变成：

1 forward + VJP

那么 500～600 ms 很可能会明显下降。

是否能直接恢复到 230 ms，我现在还不会保证，因为仍然存在：

PyTorch eager VJP
vs
JAX/XLA compiled VJP

的差距。

但从当前源码看，这是第一处必须处理的明显冗余。

现在我建议先不要马上改，我们再做一个很小的确认，把服务器实际参数默认值彻底打印出来：

cd /home/lixiang/PROJECT/RLinf


echo "===== SERVER ARGS ====="
sed -n '1,120p' \
toolkits/recap_r1pro/serve_r1pro_policy.py


echo
echo "===== SERVER LAUNCH ====="
sed -n '1,160p' \
toolkits/recap_r1pro/run_r1pro_policy_server.sh

我主要确认最终是不是：

num_steps       = 10
guidance_type   = positive
guidance_scale  = 1.0

如果这三个全部确认，那么可以正式定性：

Round 1 在 guidance_scale=1.0 下每个去噪 step 做了本可省掉的 unconditional forward；再叠加 10-step RTC VJP 和 PyTorch eager，是当前 RLinf 比 SetFlow/OpenPI JAX RTC 慢很多的首要机制性原因。

然后我们再做 fast-path 优化，并且优化前后直接比较 policy_timing.infer_ms。因为你这个 adapter 已经原生返回了：

"policy_timing": {
    "infer_ms": inference_ms,
    ...
}

所以甚至不用另外加测速代码，就能非常干净地做优化前/后的 A/B 延迟测试。