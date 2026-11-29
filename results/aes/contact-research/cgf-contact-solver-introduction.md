# 同一组接触方程，能确定零件往哪边转吗？

## 给 CGF 读者的开场

一个带着顺时针转速的零件滑入偏心夹具。接触在哪里、朝哪个方向、总共承受多少法向冲量，都可以给定。动画引擎解出下一步，零件继续顺转。**它一定会顺转吗？** 在下面这个六自由度夹具中，同一组方程也允许零件反转。两种结果代回方程，残差都恰好为零。区别来自夹紧冲量分到哪一侧，以及那一侧的力臂有多长。

接触求解器据此可以多回答一个有用的问题。给定用户关心的单步运动量，例如角速度在铰轴方向的分量，计算所有合法解必须遵守的上下界。若上界小于零，任何合法解都只能向负方向转。若能分别给出正转、反转的速度和配套接触冲量，两种结果就都可实现。上下界跨零而只找到一种转向时，证据仍不足以确定另一种转向是否可达。

后续计算发现，静止支撑时原能量球总包含零速度。要证明严格单向，需要利用动量平衡和摩擦方向进一步收紧界限。新查询在 216 个多垫输入中证明了 54 个严格单向运动。[精确计算、同输出对照与未判定输入](cgf-motion-sign-audit.md)

## 四篇几何论文怎样让优势落地

| 工作与原始证据 | 作者给读者的问题 | 可借鉴的写法 |
| --- | --- | --- |
| Yang 与 Jia，TOG / SIGGRAPH Asia 2025。作者以有重叠面的实体布尔运算开场。 | 两张 NURBS 面在一片区域内贴合时，一条交线不足以切分实体。作者给定几何容差，求出整个近似重叠区的边界，把它用于决定并集、差集与交集该保留哪些面。 | 先展示下游必须做的决定，读者自然明白为何现有输出的信息量不够。这与一次求解能给出一个转速、设计者却要判断反转能否发生最为相似。[作者报告，开场与问题定义](https://yangjieyin.github.io/homepage/SIGA2025/SigA25-slides.pdf) · [作者机构说明](https://amss.cas.cn/kyjz1/202509/t20250924_7977762.html) |
| Chen 等，TOG 2024。图 1 展示含有理 Bézier 面片的圆环，表 1 对照传统包含法与新方法。 | 两片运动曲面最早何时相撞？把时间保留在包围函数中，可省去沿时间维度的递归细分。对 1,000 组三阶四边形面片，采用定向包围盒、容差 \(10^{-6}\) 时，平均每次查询从 10,962.40 ms 降至 79.40 ms，约 138 倍。传统法为作者的匹配实现。 | 先说明仍回答哪一个问题，再指出省了哪一步，最后把倍数钉到表中的一行。对我们的后端，只有在界限恰被合法状态达到时，才可以说省去对其他接触模式的搜索。[作者论文，图 1、算法与表 1](https://xw-c.github.io/publications/siga24TDIF.pdf) |
| Wang 等，CGF，2025 年在线发表。作者以 OCCT、ACIS 为对照。 | 两张参数曲面各得到了一条交线，把两条线分别映回三维空间，裁剪后的接缝还差多远？作者把这个直接影响水密性的间隙设为控制量，联合使用距离和切向信息优化两条曲线。 | 一条曲线自身拟合得多好，无法单独说明接缝能否闭合。对应到求解器，要单独计算用户关心的运动范围。这里根据出版方摘要核对方法和对照对象。[出版方摘要](https://doi.org/10.1111/cgf.70298) |
| Spainhour 与 Weiss，TOG 2026。作者对裁剪 NURBS 直接计算广义绕数，在近场处理贴近曲面时的跳变。 | 齿面旁一个点究竟在零件里面还是外面？图 12 在同一组 \(500\times500\) 查询点上逐点标出误判。该齿轮细分到近千万个三角形后，最窄视窗内仍有错判。直接在 CAD 曲面上查询正确分类了图中所测各点。 | 把“更精确”落实为一个会改变下游决定的符号。我们最有意义的符号是沿给定轴继续转动还是反转。[作者论文，图 12 与 §4.3](https://kennyweiss.com/papers/Spainhour26.tog.pdf) |

早期工作的分工也很清楚。Snyder 等在图 1 中画出圆环碰到圆锥时形成的一整圈接触，算法返回覆盖同时接触区域的代表点，并将碰撞响应留给后端。几何检测的输出正好是我们的起点。CGF 的征稿范围同时包含几何建模与动画仿真，本工作的应用问题属于刚体动画的接触响应。[Snyder 等，SIGGRAPH 1993，图 1 与引言](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/01/p321-snyder.pdf) · [CGF 官方范围](https://onlinelibrary.wiley.com/page/journal/14678659/homepage/productinformation.html)

## 从 CAD 接触到后端的工程收益

后端读取每个接触区域的位置、法向和深度。位置决定力臂 \(r\)，法向决定局部接触坐标系，两者进入速度雅可比。即使世界坐标中的接触冲量 \(j\) 已知，接触位置偏移 \(\delta r\) 也会造成 \(\delta r\times j\) 的角冲量变化。这解释了精确几何对求解器的价值。再把几何误差彻底拿掉，仍剩下另一个问题：力臂都知道了，各处实际传递多少冲量？当前未正则化的 SOCCP 分支在一组冲量的自然残差达到容差后返回一次速度更新。独立研究实现使用相同的离散接触律，另外验证运动界限与达到这些界限的冲量。[后端装配与停止条件](../../../src/surface_impulse.cpp) · [有理数验证实现](../../../benchmarks/contact_validation/verify_coulomb_motion.py)

对存在相容参考速度的支撑构形，先做一次无摩擦投影，用动量和摩擦耗散约束所有解，再沿所问的速度分量取界。对预测的滑动方向做最小化、最大化两个线性规划，所得速度与冲量要满足原始圆锥库仑律。若达到外界，就证明没有其他接触模式能给出更极端的结果。一般情形允许保留“已经证明的界限”与“已经达到的值”之间的差距。

偏心夹具提供了可严格量化的工程结论。固定一步 10 ms、总法向冲量 0.10 N·s 和相同的输入接触方程，绕竖轴的可达角速度是整个 \([-1.00,+0.50]\) rad/s。任何把运动压成一个数 \(q\) 的算法，都有

\[
\max\{|q+1.00|,\ |q-0.50|\}\ \geq\ 0.75\ \mathrm{rad/s}.
\]

两端都是合法解，中点 \(q=-0.25\) 使上式取等号。因此 **0.75 rad/s 是任何单值预测覆盖全部合法答案时能达到的最小最坏偏差**。两个极端运动的质心平移相同，距中心 0.20 m 的标记点在步末却有约 3.00 mm 的横向位置差。这些量度描述离散模型允许的差异。夹具的两种内部解更有说明力：四个接触点全部受载并向同一方向滑动时，仍可分别得到 \(-0.50\) 与 \(+0.25\) rad/s。即使接触模式已经判对，也要做载荷或运动范围分析才能裁决转向。

这个结果还指导补测。对每侧上下两垫等分法向冲量的载荷族，记长臂承担总冲量的比例为 \(\alpha\)，则 \(\omega_z=-1+1.5\alpha\) rad/s。比例大于 \(2/3\) 才会反转。已知总冲量时，测出一侧的份额就能在该条件下决定转向。这比再测一次总冲量多回答了一个问题。[精确推导、适用条件与两个端点的冲量](cgf-clamped-motion-range.md) · [与后端方程匹配的夹具输入](inclined-clamp-impulses.json)

最直接的求解器对照是 Song 等的 CGF 工作。他们迭代求解精确库仑律，用库仑残差与模拟表现评价一次求解。拿同一个角速度作为读数，一次收敛解给出一个可接受的读数，我们为这个读数补上对全部合法解成立的界限。集合值接触动力学已有先例。Halm 与 Posa 研究不同同时冲击次序产生的结果集合。这里固定同一个隐式步，最有区分度的现象是连滑动模式都固定了，转向仍会相反。现有证据来自解析推导和独立验证器。一般场景的区间紧度、能判定转向的步数占比以及整步成本尚无数据，这三项决定了能否推广成通用 CGF 求解器贡献。[Song 等，CGF 2026](https://doi.org/10.1111/cgf.70576) · [Halm 与 Posa，IJRR 2024](https://doi.org/10.1177/02783649241236860)

## Manuscript opening

**Which Way Can It Turn? Certified Motion Bounds for Rigid Frictional Contact**

A rigid part slides into an asymmetric clamp, spinning clockwise. A contact solver advances the animation by one step and the part keeps turning clockwise. Could the same contact equations have sent it the other way? Even with exact contact locations and a known total normal impulse, the answer can be yes. The same impulse distributed between a short and a long lever arm can produce opposite torques. A vanishing solver residual establishes that the displayed motion satisfies the contact law. It leaves open whether the direction on screen follows from the inputs.

We ask which values of a chosen velocity component are consistent with one rigid-body time step under Coulomb friction. For contacts admitting a common reference motion, a frictionless projection and a dissipation inequality bound the component over all solutions. We then construct contact impulses that realise candidate values. When an attained value meets a bound, the corresponding extremum is exact. In a six-degree-of-freedom clamp with a fixed total normal impulse, we obtain the full yaw interval from −1.00 to +0.50 rad/s. At the two extremes, the centre translates identically, yet the lateral positions of the same surface marker differ by 3.00 mm after 10 ms. Even with all four pads loaded and sliding in the same direction, both signs of rotation remain possible.
