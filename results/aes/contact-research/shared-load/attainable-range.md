# 有公差时，怎样求可达载荷的上下界

## 论文算法和新增输出

Pedrero 等在已知啮合位置由轮齿几何和材料得到各齿刚度和间隙，最小化弹性能，在总载荷约束下求共同趋近量与逐齿载荷。这里复用第 3 节式 (10)–(16) 中同时承载齿对的线性、单自由度分摊方程。输入为总标量载荷 \(F>0\)、固定投影力臂 \(h_i\) 以及相互独立的区间 \(0<k_i^-\le k_i\le k_i^+\)、\(g_i^-\le g_i\le g_i^+\)。所求是在整个参数盒中真实可达的 \(T=\sum_i h_i f_i\) 的两个端点，并为每端给出一组可代回的刚度、间隙和力。取单位坐标投影也可得到单个齿的载荷范围。[Pedrero 等，2024，式 (10)–(16)](https://doi.org/10.1016/j.mechmachtheory.2024.105800)

固定参数时联合解满足 \(f_i=k_i(\delta-g_i)_+\) 和 \(\sum_i f_i=F\)。左边的总力在第一个接触发生后连续严格递增，平衡解唯一。独立区间是此处新增的假设。齿面误差由同一安装误差驱动、齿间有弹性耦合或局部刚度随负荷非线性变化时，端点证书的适用条件会改变。Im 等 2025 年的斜齿轮模型纳入实测齿廓误差和切片刚度，属于物理验证的重要参照。Yang 等 2025 年已经研究了装配误差区间向面齿轮动态响应的传播。这两项工作讨论的输出和不确定量与下述定姿标量问题不同。[Im 等，2025](https://doi.org/10.1038/s41598-025-90010-6) · [Yang 等，2025](https://doi.org/10.1177/09544062251318933)

## 可达性与有限计算的证明

1. 固定 \(\delta\)。每个 \(f_i\) 的可达集合是闭区间 \([L_i,U_i]\)，其中 \(L_i=k_i^-(\delta-g_i^+)_+\)，\(U_i=k_i^+(\delta-g_i^-)_+\)。这是连续函数在连通矩形上的像，两端分别由相反顶点达到。各齿独立，所以同时实现指定力的充要条件是每个力都在其区间内且和为 \(F\)。可行 \(\delta\) 恰在 \(\sum U_i=F\) 与 \(\sum L_i=F\) 的两个唯一根之间。
2. 求最大值时按 \(h_1\ge\cdots\ge h_n\) 排序。从各 \(L_i\) 开始按此顺序分完剩余力。任意将载荷从较小力臂移到尚有容量的较大力臂只会增加目标，由此得到固定 \(\delta\) 的最优解。前 \(j\) 齿载荷和为 \(S_j=\min(\sum_{i\le j}U_i,F-\sum_{i>j}L_i)\)。目标等于 \(h_nF+\sum_{j<n}(h_j-h_{j+1})S_j\)。倒序同理得到最小值。
3. 该目标关于 \(\delta\) 连续分段线性。斜率只可能在间隙端点，或在 \(\sum_{i\le j}U_i+\sum_{i>j}L_i=F\) 处改变。每个混合总力对应一次确定参数的平衡求解，正载荷根唯一。两侧可行端点、至多 \(2n\) 个间隙端点和 \(n-1\) 个混合根，共至多 \(3n+1\) 个候选趋近量。逐点求值即得全局极值。这是候选点数的上界；当前实现对每个混合根分别排序和平衡，算术操作数为 \(O(n^2\log n)\)，精确数的位长还影响耗时。
4. 对取得极值的 \((\delta,f)\)，若 \(f_i=0\)，选择 \(k_i^-,g_i^+\)。若 \(f_i>0\)，令 \(d_i=\max(\delta-g_i^+,f_i/k_i^+)\)，取 \(g_i=\delta-d_i,\ k_i=f_i/d_i\)。第一步的充要条件保证二者落在给定区间内。代回每个单边方程并复算共同趋近量，即验证端点能达到。平衡解随输入连续，参数盒连通，因此两端之间也无空洞。不同投影或不同齿的各自极值可以需要不同的参数组合。

## 只检查公差端点会怎样

三个区的刚度都为 1，总力为 6，投影系数为 \((1,0,-3)\)，间隙为 \((0,s,4)\)，其中 \(0\le s\le4\)。当 \(0\le s\le2\)，第三个区未承载，\(T=3+s/2\)。当 \(2\le s\le4\)，三个区的平衡给出 \(T=(16-2s)/3\)。全局最大值为 **4**，在内部 \(s=2\) 取得，此时各区载荷为 \((4,2,0)\)。只计算 \(s=0,4\) 会得到最大值 3，漏掉 25%。最小值为 \(8/3\)。这个反例针对公差端点枚举；Pedrero 等原文求解给定参数的载荷，并未将端点枚举作为区间算法。

## 同一输出的对照

独立对照把趋近量按全部间隙端点分段，在每一小段用仿射约束 \(L_i(\delta)\le f_i\le U_i(\delta)\)、\(\sum_i f_i=F\) 建立线性规划，用 SciPy 的 HiGHS 对偶单纯形分别最小化、最大化。它跳过两端总载荷已证明不可行的区间，并对力臂全部相等直接返回 \(hF\)。专用方法用有理数求解并验证每个端点见证。比较指标为每例上下界误差，以及为同一例求两个端点的时间，包含建模和求解器调用。区间分段由我们为两法的共同任务建立，线性规划内核来自已发表算法。[Huangfu 与 Hall，2018](https://doi.org/10.1007/s12532-017-0130-5) · [SciPy 的 HiGHS 对偶单纯形入口](https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs-ds.html)

25 个减速器姿态只提供真实 STEP 投影力臂和按压入差换算的名义相对间隙。每齿刚度范围 80–120 N/µm、间隙偏差 ±0.5 µm、总载荷 1,000 N 均为统一设定。力臂量化至 0.001 mm，名义间隙量化至 0.01 µm；证书针对这些数值。另用一个解析反例和 12 个固定种子的 2–16 区算例，覆盖有符号力臂、重复间隙和接触切换。完整记录保存输入、分量端点、实现极值的参数、逐轮耗时与对照误差。[程序](../../../../benchmarks/aes/load_sharing_range.py) · [逐例结果](attainable-range.json)

第二个外部对照直接用 SCIP 解参数区间约束内的原方程。对每齿引入非负压缩量 \(d_i\) 和非负分离量 \(s_i\)，约束 \(d_i-s_i=\delta-g_i\)，用 SOS1 要求二者至多一个非零，保留非凸等式 \(f_i=k_i d_i\)。这样可直接给任一固定投影求上下界，无需专用范围公式。采用 Bestuzheva 等公开的全局优化流程，通过 SCIP 10.0.0 实现其预求解、松弛和分支定界；论文介绍 SCIP 8。数值可行容差 \(10^{-9}\)，绝对停止间隙 \(10^{-8}\)，每端上限 2 s，计入两次建模。两种方法交替计时四轮；逐轮保存状态、原始界和对偶界。SCIP 按数值容差工作，有理数端点证书另由前述证明提供。[Bestuzheva 等，Journal of Global Optimization，第 91 卷](https://doi.org/10.1007/s10898-023-01345-1) · [直接建模程序](../../../../benchmarks/aes/load_sharing_scip.py) · [逐轮原始结果](scip-range.json)

## 哪个输出对公差最敏感

25 个 STEP 姿态的六轮交替计时显示，专用有理数算法的逐例中位数合计 **68.19 ms**，分段 HiGHS 合计 **477.44 ms**，相差 **7.00 倍**。24 个多区姿态逐一均较快；唯一单区姿态的轴矩恒为 \(hF\)，对照直接返回。38 个主算例的两个端点与 HiGHS 返回值的最大绝对差为 \(1.46\times10^{-11}\)（各例的原始输出单位）；这衡量独立实现的一致性。端点的数学正确性来自可达性与穷尽性证明。计时体现两个 Python 入口在这台主机上的建模、求解和调用开销。

在这 25 帧和所设参数下，轴矩全范围最宽只有 **0.289 N·m**。若所有齿共享同一投影力臂，平衡条件甚至直接给出 \(T=hF\)。沿不同方向投影则得到可观察的差异。二级第 25,000 步，关于从动轴中心、沿世界 \(x\) 轴的力矩可从 **−1.928 到 +1.986 N·m**；二级第 12 步，第三个区可从 **251.50 到 567.43 N**。二者均在总力 1,000 N 下取得。150 个空间分量区间逐一与独立线性规划核对，所有端点均保存了可复算的参数。各分量端点属于各自的投影，六个端点可以对应不同的参数组合。[逐姿态端点、见证与独立对照](attainable-range.json)

对单个齿，最大值可直接以该齿最硬、间隙最小而其余齿最软、间隙最大的参数求点平衡，最小值反之。因此单齿区间只需两个原论文的点求解。多个力臂不同的齿合成一个轴矩或支承力矩时，会出现上面的内部极值，这才需要额外的极值算法。这里计算的宽度来自设定的公差，尚未用实测逐齿公差和受力记录检验其物理预测精度。

在同一批 25 个 STEP 姿态上，直接解原方程的 SCIP 与专用算法分别用时 **8,048.65 ms** 和 **95.82 ms**（四轮配对、逐例中位数之和，**84.0 倍**）。SCIP 的 200 个端点运行中，172 次报告最优，28 次达到绝对间隙阈值；全部原始界和对偶界与精确端点的差均小于 \(1.24\times10^{-7}\) N·mm。本数据组中更强的数值对照是上述利用分段结构的 HiGHS，性能差为 7.00 倍。扩展至 38 个主算例，304 次 SCIP 端点运行有 20 次超时，均为 8 区或 16 区的生成算例。超时运行保留原始界、对偶界和空缺状态，不计作同精度成功。两组比较独立运行，专用方法的绝对耗时分别随配对批次报告。

## English description of the measured result

For a prescribed total load and independent tooth stiffness and clearance intervals, we compute the attainable range of any fixed linear projection of the contact forces. The extrema occur at a finite set of common approaches, and each endpoint is accompanied by parameters that reproduce it. In a three-contact example the largest projected load occurs inside the clearance interval and exceeds the larger endpoint value by one third. Across 25 reducer poses using prescribed tolerance boxes, the sum of median runtimes was 68.19 ms for the exact solver and 477.44 ms for a piecewise linear-programming reference. The widest shaft-torque interval was 0.289 N·m, while an off-axis moment ranged from −1.928 to +1.986 N·m at one pose.

## 复现

在仓库根目录运行以下命令。该研究工具只处理定姿、给定总载荷的准静态分摊问题。

~~~powershell
python benchmarks/aes/load_sharing_range.py results/aes/contact-research/shared-load/attainable-range.json
python -m pip install --target build/contact-research/paper-baselines/scip --no-deps pyscipopt==6.0.0
$env:PYTHONPATH=(Resolve-Path build/contact-research/paper-baselines/scip).Path
python benchmarks/aes/load_sharing_scip.py results/aes/contact-research/shared-load/scip-range.json
~~~
