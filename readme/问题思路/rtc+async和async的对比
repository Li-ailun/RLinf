结果出来了，而且这次比之前只看 `Δaction` 更清楚。需要把结论分成两部分：**正常 POLICY 运行时 RTC 的收益**，以及 **VR 后 RTC 的异常**。两者不能混在一起。

### 1. VR 后 RTC 异常现在基本被二阶动力学坐实了

Exp2 RTC 一共有 101 个有效 `9→0` boundary，其中 31 个普通非 post-VR boundary，VR 后 rank1/2/3 各 8 个。

看最关键的三个量：

| Exp2 RTC             |  rank1 |  rank2 |      rank3 |
| -------------------- | -----: | -----: | ---------: |
| `Δaction` median     | 0.0482 | 0.1209 |     0.1843 |
| `Δ²action` median    | 0.0533 | 0.1200 | **0.2925** |
| velocity jump median | 0.7956 | 1.7971 | **4.3645** |



这已经不是单纯的位置 jump。

从 rank1 到 rank3：

```text
Δaction       ×3.82
Δ²action      ×5.48
velocity jump ×5.49
```

所以 RTC 的问题表现成：

```text
VR release
   ↓
第一轮 RTC：已经略差
   ↓
第二轮 RTC：明显恶化
   ↓
第三轮 RTC：速度趋势/二阶连续性严重恶化
```

这一点现在非常强。

而且 Exp2 最大的二阶差分事件几乎集中在 rank2/rank3，最大的 `d2=0.6302`、`velocity jump=9.4358` 就是 rank3。

---

## 2. Exp4 NoRTC 完全没有同等级的 post-VR 累积

Exp4 有：

```text
401 boundaries
31 handback
rank1/2/3 各31
```



对应结果：

| Exp4 NoRTC           |  rank1 |  rank2 |  rank3 |
| -------------------- | -----: | -----: | -----: |
| `Δaction` median     | 0.0239 | 0.0377 | 0.0319 |
| `Δ²action` median    | 0.0279 | 0.0458 | 0.0414 |
| velocity jump median | 0.4162 | 0.6833 | 0.6174 |



确实从 rank1 到 rank2 有一点增加，但 rank3又下降，完全不是 RTC 那种持续放大的结构。

特别是 rank3：

```text
RTC / NoRTC

Δaction:
0.1843 / 0.0319 ≈ 5.78×

Δ²action:
0.2925 / 0.0414 ≈ 7.07×

velocity jump:
4.3645 / 0.6174 ≈ 7.07×
```

这个结果非常有力。

所以现在可以比之前更加确定地说：

> **RTC 的 post-VR 问题不只是动作位置上的 discontinuity，而是 trajectory 的速度趋势也在第二、第三轮 RTC replacement 中逐轮恶化。**

这正符合你视频里看到的“接管结束后过一会开始跳/抖”。

---

# 3. 但有一个结果和我们的预期不完全一样

我们原本预计：

> 正常运行时 RTC 的二阶指标会远好于 NoRTC。

数据没有显示“远好”，只能说**有小幅优势**。

只比较真正公平一些的 **rank0，即非 VR 后普通 replacement**：

### RTC

```text
d1 median = 0.035123
d2 median = 0.048436
velocity jump median = 0.720365
```



### NoRTC

```text
d1 median = 0.042516
d2 median = 0.052280
velocity jump median = 0.779516
```



RTC相对 NoRTC：

```text
一阶 boundary jump       约低 17.4%
二阶 boundary jump       约低 7.4%
velocity jump            约低 7.6%
```

因此数据方向确实与视频一致：

```text
RTC normal replacement
<
NoRTC normal replacement
```

但只低 **7～17%**，没有达到“视频里明显顺很多”那么大的数值差异。

所以这里必须严谨：

> **当前统计能够支持 RTC 正常 replacement 略优于 NoRTC，但还不能仅凭这三个指标解释你肉眼看到的显著连贯性差异。**

---

# 4. 为什么视频差异明显，但这个指标只差约 7%？

这里有一个非常重要的混杂变量。

Exp2 RTC 的普通运动本身明显比 Exp4 更激烈。

RTC 的 chunk 内：

```text
internal Δaction median = 0.023914
internal speed median   = 0.359934
```



Exp4：

```text
internal Δaction median = 0.015644
internal speed median   = 0.234362
```



也就是说 Exp2 RTC 的正常 POLICY 本身运动速度大约就是 Exp4 的：

[
0.360 / 0.234 \approx 1.54\times
]

所以直接比较绝对：

```text
Δ²action
velocity jump
```

会受“这条轨迹本来运动得快还是慢”影响。

因此当前两个数据集不是严格 paired A/B：

```text
Exp2：
4 episodes
Shadow RTC
不同真实机器人状态/trajectory

Exp4：
15 episodes
No Shadow
不同 rollout
```

这也是为什么不能简单看到：

```text
RTC internal d2 > NoRTC internal d2
```

就得出“RTC反而更抖”。

这个结论是不成立的，因为 RTC 那组机器人本来就在动得更快。

---

# 5. boundary/internal ratio 也不能直接拿来证明哪种方案更顺

现在得到：

```text
RTC:
d2 boundary/internal = 4.231×

NoRTC:
d2 boundary/internal = 3.370×
```

以及：

```text
RTC velocity jump ratio = 4.195×
NoRTC                     = 3.335×
```

 

乍一看像 NoRTC 更好。

但这里 RTC 的全部 boundary 集合已经被大量 **post-VR rank2/3 异常污染**了。

所以不能拿“全部 RTC boundaries”去评价 RTC 正常工作性能。

应该只看：

```text
rank0 normal RTC
vs
rank0 normal NoRTC
```

而这一项反而是 RTC 略好。

---

# 6. Exp4 的大跳依旧确认是另一种现象

Exp4 最大的二阶跳变：

```text
rank8
rank6
rank5
rank16
rank9
rank6
rank5
rank7
rank8
rank5
```



几乎都不是 rank1～3。

这和我们之前一阶统计完全一致。

因此现在能更明确地区分：

### NoRTC 的问题

```text
正常 fresh trajectory replanning
↓
偶尔 B trajectory 和 A trajectory 差很远
↓
随机出现大 jump

通常发生在 rank5、6、8……
没有固定 handback 早期模式
```

### RTC 的问题

```text
VR handback
↓
rank1
↓
rank2 更差
↓
rank3 极明显
```

是**有结构的、handback-dependent degradation**。

这是两个不同的问题。

---

# 7. 现在最重要的新结论

目前我会正式把问题表述更新成：

> **RTC 在普通非干预后的 POLICY→POLICY replacement 中，右臂一阶跳变、二阶差分和速度跳变均较 NoRTC 略低，方向与视频中 RTC 更连贯的观察一致；但现有非配对数据只能证明有限的统计优势，尚不足以量化视频中的全部连贯性收益。**

而另一条结论要更强：

> **VR intervention 后，RTC 的前 3 次 replacement 出现非常显著的递进式动力学失稳：从 rank1 到 rank3，二阶差分和 velocity jump 均放大约 5.5 倍；相同现象在 Async+NoRTC 的 31 次 handback 中不存在。**

这一条已经非常扎实。

---

# 8. 我建议再做一个“归一化轨迹连贯性”分析，然后再去查代码

因为现在视频告诉我们 RTC 确实明显顺，而当前 absolute `Δ²a` 只抓住一部分。

下一步不需要实机，也不用改代码。

在这两份 RAW 上再加两个指标：

[
C_t=
\frac{|v_t-v_{t-1}|}
{\frac12(|v_t|+|v_{t-1}|)+\epsilon}
]

这个是**速度变化相对于当前运动速度的比例**。

还有一个特别适合描述“一顿一顿”的指标：

[
\cos\theta=
\frac{v_t\cdot v_{t-1}}
{|v_t||v_{t-1}|}
]

它直接看：

```text
上一帧运动方向
        vs
下一帧运动方向
```

比如：

```text
cos ≈ 1
方向基本没变 → 很顺

cos ≈ 0
运动方向突然拐弯

cos < 0
直接反向 → 肉眼非常容易看到“顿一下/折返”
```

这两个指标**会消除“RTC那组本来运动得更快”这个主要混杂因素**。

我认为应该先把这个分析跑完。这样我们就能分别拿到：

```text
① absolute discontinuity
② speed-normalized discontinuity
③ trajectory direction change
④ post-VR rank1→3 degradation
```

然后再进入 RTC 源码检查，会更完整。

目前这次统计最重要的收获已经很明确：**RTC 的核心价值没有被 Exp4 推翻；真正异常高度集中在 RTC 的 post-VR continuity chain。**




####################################################################################3
