# 四项候选贡献的算法、证明和发表算例

若面向 CGF，后续[同一几何、同一输出的对照](cgf-matched-comparison.md)已将有理曲线的段数比较与齿轮载荷从独立贡献中移出，并核查了分区高阶算法可以取得相同精度的情形。下文记录原候选及其各自的适用任务。

下列数值来自已发表的算法、作者发布的几何，或对这些输入的解析推导。前三项依次回答当前姿态下应查询哪些区域、如何积分、何时必须返回两个方向导数。第四项研究同一姿态在制造公差下允许哪些载荷。英文表述见文末。

## 1. 求一个载荷分量，至少要判定几个区域？

Tang 等的 MCCD 从上一帧的包围体遍历前沿继续搜索，更新后在叶节点执行精确碰撞测试。Elandt 等算法 1 在当前姿态筛选四面体对、裁剪等压面并积分力与矩。这两种流程分别提供历史复用和载荷计算的起点。我们考察一个更窄的接口问题：已知候选区域的几何矩时，调用方为了取得指定精度的一个载荷分量，还必须重新确认哪些区域的归属？[Tang 等，§4](https://doi.org/10.1016/j.gmod.2010.01.001) · [Elandt 等，算法 1](https://doi.org/10.1109/IROS40897.2019.8968548)

**条件与算法。** 当前姿态的保守覆盖已证明完整。在该覆盖内，每个待判区域只能整体纳入或整体排除，其带符号的标量贡献 $a_i$ 已知。一次精确分类揭示一个区域的二值状态 $b_i$，各状态可独立取值，分类成本相同。设已确定的部分为 $q_0$，待判集合为 $U$，则 $q=q_0+\sum_{i\in U}b_i a_i$ 的最小包围区间为

$$
[q_0+\sum_{i\in U}\min(0,a_i),\quad q_0+\sum_{i\in U}\max(0,a_i)] .
$$

两端分别按各贡献的符号选取状态即可实现。返回区间中点，最坏绝对误差恰为 $\sum_{i\in U}|a_i|/2$，任何单值的最坏误差都至少这么大。按 $|a_i|$ 递减依次分类，剩余绝对值之和首次不超过 $2\varepsilon$ 就停止。任查 $k$ 项能消去的宽度至多等于前 $k$ 大绝对值之和，且剩余不确定性与已查项的取值无关，因此这个停止步数在该接口里最少，自适应改变查询顺序也不能再少。两次历史在同一物理状态各自达到同一绝对容差时，输出相差至多 $2\varepsilon$。[当前姿态覆盖的运动条件](architecture-and-algorithms.md)

**公开几何上的判别。** Gunderman 等三孔支架的三个名义圆孔半径均为 $1/4$，两个孔心的横坐标为 $-1/2$，另一个为 $3/2$。用这三个圆盘作为待判整环，规定均匀正 $z$ 方向压力 $p>0$，以穿过 $x=-1/2$ 的平行 $y$ 轴求力矩。三个圆盘对该轴的力矩贡献绝对值为 $0,0,2p\pi/16$，对法向力均为 $p\pi/16$。在零容差下分别恰需 **1 次和 3 次**归属查询；若力矩容差达到 $p\pi/16$，中点已足够，可以零次返回。这里改变的是下游可见的归属信息。作者原算例提供已知的完整积分域。曲线被部分裁剪、单次测试可揭示多个状态、分类成本不等或法向压力未知时，上述最优次数不直接成立。前沿维护、获取几何矩及覆盖检查的成本也须另计。[作者支架数据](https://github.com/davidgunderman/QuaHOG/blob/90e52409cfd497813d037d5fc0bc36f5669ab436/TESTS/Produce_Test_Objects/l_bracket.spline) · [均压完整域的已发表谱积分](https://doi.org/10.1016/j.cad.2020.102944)

实际复用时，可先用保守的运动或包围体判据排除远区，并确认保留的模板没有被当前交线截断。一个随刚体运动、法向均压保持不变的完整面片，只需缓存局部合力 $F_c$ 与关于局部原点的矩 $M_c$。在姿态 $x=R x_c+t$ 下，其当前几何载荷为 $F=RF_c$、$M_o=RM_c+(t-o)\times F$，直接投影即得 $a_i$。这是由刚体变换保持面积和叉积得出的精确更新。新旧交线截断模板或作用压力改变时，要先重建该项。Chen 等的时变包容函数为参数曲面的运动排除提供了已发表的途径，其比较指标是首次碰撞查询。[Chen 等，ACM TOG 2024](https://xw-c.github.io/publication/siga24/)

## 2. 原始有理边界给几何载荷积分带来多少表示收益？

Feng 在三角面片间求交线段，用三角扇的有向面积及形心求力与矩。Gunderman 等已能在给定有理裁剪边界上做高精度积分。Yang 等的布尔流程则构造水密 CAD 结果。这里保留两实体求交后的曲线及相邻面归属，仅为所需的均压几何矩组装有向边。对已完整分割的闭壳，面权在两个独占面上为 $+1,-1$，共享面为 $0$。对每个面应用 Stokes 定理，内部同权边相消，保留下来的边的系数是相邻权重之差。因此普通横截边可取重数 2，共面端缘可取重数 1，得到与该面权约定下完整面求和相同的面积向量和几何矩。物理载荷须指定实际受压面和压力。边归属、整段正则性、拟合精度未知时须补判或返回未决。[Feng，§4](https://doi.org/10.1016/j.cma.2020.113493) · [Gunderman 等](https://doi.org/10.1016/j.cad.2021.103093) · [Yang 等，2025](https://doi.org/10.1145/3730908) · [边链公式](contour-bounds/section-chain.md)

**相同精度的定量对照。** 固定支架外环，单独考察孔引起的法向力修正 $p\pi r^2$。名义圆孔可以用作者给定的 4 段有理二次曲线表示。在不做面积外推、顶点在真圆上且按圆周顺序相连的 $m$ 段内接折线中，正 $m$ 边形面积最大。固定相邻两点时，第三个夹在它们中间的顶点取圆弧中点可最大化该三角形面积；面积最大者的相邻弧长因此全部相等。故任何这种折线的相对力误差至少为 $1-\sin(2\pi/m)/(2\pi/m)$。取每孔相对容差 $10^{-4}$，256 段仍有 $1.0039578\times10^{-4}$ 的误差，257 段可达 $9.9616037\times10^{-5}$。三个孔逐孔达标至少需要 **771 条直边**，名义有理表示为 **12 段**。这是给定压力下孔载荷修正的边界表示成本。与同样保留有理曲线的 SPECTRAL PE 相比，该例不产生这一段数差距。两实体的边归属及避免交集壳装配是另一项收益，需要根据输入能否完成分类来判断。作者公开文件的控制点与权重按浮点数存储。[几何与高阶算法，§3.3](https://kennyweiss.com/papers/Gunderman20.cad.pdf)

## 3. 能否一次判定所有刚体微动可以共用一个线性化？

Wang 等从随机纤维交长估计重叠体积导数。Feng 的体积接触模型把变化率与瞬时力、矩及相对运动联系起来。对于同一集合的纯平移，Galerne 已给出单侧导数。下面的判据处理具有有限组平面重合片、其余边界规则横截的有界分片光滑实体，输出所有六维刚体运动是否可共用一个一阶预测。采用已有两侧扫掠公式，其余退化的贡献须为高阶小量。[Wang 等，2026](https://link.springer.com/article/10.1007/s00466-026-02822-6) · [Feng，2026](https://link.springer.com/article/10.1007/s00466-026-02853-z) · [Galerne，定理 13](https://doi.org/10.5566/ias.v30.p39-51) · [局部公式与正则条件](contour-bounds/directional-rates.md)

**判据。** 按无向法向将重合片分组。每组选择单位法向 $n$，将片沿 $n$ 正投影至同一垂面，按面积逐点带重数计数。两实体外法向相同的片记 $+1$，相反的记 $-1$，令净覆盖重数为 $d_n(y)$。所有微动共用一个线性预测的充要条件是：**每一组的净覆盖重数在几乎处处为零**。对于已精确构造的有限多边形片，只需叠加各组二维边界并检查每个正面积单元的计数。它决定是否有共同的线性预测；若需非零误差的最大值，还须优化方向或做有界近似。

**证明。** 取参考点为坐标原点，给定尺度 $\ell>0$，写 $w=(u,\ell\omega)$、$a_n(y)=(n,y\times n/\ell)$。沿法向移动点不会改变 $a_n$。两侧导数差为

$$
J(w)=\sum_n\int d_n(y)\,|a_n(y)\cdot w|\,dy .
$$

两侧导数的中点本身线性，故所求条件等价于 $J(w)$ 恒为零。把各组有符号面积测度 $d_n(y)\|a_n(y)\|\,dy$ 映到 $S^5$ 上的 $a_n(y)/\|a_n(y)\|$，再将质量均分给该点和它的对径点。所得有限偶符号测度的余弦变换恰为 $J$。球面余弦变换对有限偶符号测度单射，故 $J$ 恒为零等价于该测度为零。从球面点的前三个分量可恢复原无向法向；选定该组法向的符号之后，从后三个分量与前三个分量长度之比恢复 $y\times n/\ell$，进而恢复垂面上的 $y$。因此不同组、同组不同投影位置都不能相互抵消。剩下的恰是同组同位置的净重数，且权 $\|a_n(y)\|$ 严格为正，结论成立。[余弦变换的单射性，式 (9)](https://www.dmg.tuwien.ac.at/haberl/blaschkevaluations10.pdf)

**CGF 的图怎样读。** 在已发表的立方体–棱台场景的理想首次面接触姿态，唯一的正面积投影片是反向片，判据直接返回不能共用。绕方形面内中轴的最优单斜率最坏误差为 $a^3/8$，切向平移则为零。在两个公开九格非凸轮廓上，完整的平移重叠函数相同，而形心旋转右导数相差 $31/18$；这给出了限制输入时的另一种下界。两例都验证了单姿态下的几何性质。[Du 等，图 6](https://doi.org/10.1111/cgf.15187) · [Benassi 等，图 6](https://doi.org/10.1112/S0025579310000549) · [算例推导](venue-cases.md)

也可用公开支架的圆孔单独核对投影抵消。给一张半径 $r=1/4$ 的圆盘掩膜加权 $+1$，给同样的投影加权 $-1$，两片沿法向相距多远都能在所有方向抵消。再令正片取支架右上孔、负片取左下孔，纯法向平移仍然抵消，绕穿过左下孔心、平行 $y$ 轴的轴倾转则有 $J=2\pi r^2-4r^3/3=\pi/8-1/48$。前项来自右孔在轴同一侧、形心距轴为 2；后项是左孔 $\int_{D}|x-x_c|\,dA$。可见两张投影的面积和法向完全相同，仍需对照面内位置。这个复核使用发表几何检查公式的两个符号分支，未把支架假设为作者做过的两体接触试验。[圆孔控制点](https://github.com/davidgunderman/QuaHOG/blob/90e52409cfd497813d037d5fc0bc36f5669ab436/TESTS/Produce_Test_Objects/l_bracket.spline)

## 4. 有制造公差的浮动四行星传动能取到哪些载荷？

Singh 给出相同支路刚度下、指定行星位置误差与输入扭矩对应的分摊，后续工作处理多行星误差。Kakiuchi 的式 (36)–(38) 也已给出等效刚度下四个位置误差的组合及对置等载关系，并做了台架验证。Pedrero 等从固定刚度、间隙和载荷求解共同趋近量。这里保留准静态单边支路律，允许四条支路各有独立的正刚度区间和间隙区间，求可实现的端点及其参数。以下解析解还覆盖一对支路刚好脱开或已经脱开的状态。[Singh，2010，表 1–10](https://doi.org/10.1016/j.mechmachtheory.2009.10.009) · [Singh，2011](https://doi.org/10.1016/j.mechmachtheory.2011.01.001) · [Kakiuchi，2010](https://doi.org/10.69239/hondatechnicalreview.2010_22_1_22) · [Pedrero 等，2024](https://doi.org/10.1016/j.mechmachtheory.2024.105800)

**模型及约化。** 四支路共用输入趋近量 $\delta$ 和同一有效力臂。它们在浮动平面内的受力方向为 $n_A,n_B,-n_A,-n_B$，其中两轴线性独立。中心可自由平移 $v$，没有横向外力或支承反力。支路载荷 $f_i=k_i(\delta+n_i\cdot v-g_i)_+$，总载荷 $F>0$。横向平衡强制 $f_1=f_3=q_A,\ f_2=f_4=q_B$，且 $q_A+q_B=S=F/2$。对置两支路均受载时相加其压缩量，得到

$$
K_A=\frac{2}{1/k_1+1/k_3},\quad G_A=(g_1+g_3)/2,\qquad
q_A=K_A(\delta-G_A)_+ .
$$

对 $B=(2,4)$ 同理。若 $q_A=0$，需同时满足 $\delta-g_3\le n_A\cdot v\le g_1-\delta$，恰等价于 $\delta\le G_A$。若 $q_A>0$，由第一支路回算 $n_A\cdot v=g_1+q_A/k_1-\delta$，第三支路随即满足。两个方向独立，任意这样得到的两组分量都能恢复同一个 $v$。因此约化是双向的，包含卸载边界。

**两个端点。** 写 $\Delta=G_B-G_A$。消去 $\delta$ 可得

$$
q_A=\operatorname{clip}_{[0,S]}
\left(\frac{K_A(S+K_B\Delta)}{K_A+K_B}\right),\qquad q_B=S-q_A .
$$

在 $0<q_A<S$ 内，对 $K_A,K_B$ 的偏导分别为 $K_B(S+K_B\Delta)/(K_A+K_B)^2\ge0$、$K_A(K_A\Delta-S)/(K_A+K_B)^2\le0$，且随 $\Delta$ 单调递增。连续截断延续这些单调性。$K$ 对两个成员刚度均递增。故最小值取 $A$ 组最低刚度、最大间隙和 $B$ 组最高刚度、最小间隙，最大值反向取值。只需代入两次，八个物理输入的两组端点就构成见证。任意固定投影 $\sum h_i f_i=(h_2+h_4)S+(h_1+h_3-h_2-h_4)q_A$ 的两个极值随即得到。若浮动行程受限、存在外部侧载或两组刚度公差相关，上述四行星结论须重建可行集。一般的单共同趋近量、多接触区模型另有有限扫描证明。[多区可达性及复杂度](architecture-and-algorithms.md)

**发表数据的同口径核查。** Singh §5.5 给出太阳轮输入扭矩 1000 N·m、P1 位差 $+70$ µm 对应的标定 $X_e=0.2625$，由七行星 GSAM 载荷比 2.05 取得；论文按相同有效刚度将它用于四至六行星。保持作者的刚度、仅 P1 有带符号位差 $e$ 时，取 $g_1=-e$，其余间隙为零。四行星公式在全部承载时退化为 $4q_A/F=1+X_e,\ 4q_B/F=1-X_e$，与 Singh 相同。用论文列出的位差两端 $-70,+70$ µm 界定连续输入区间，按原文式 (35) 标定，$X_e\in[-0.2625,0.2625]$；两组均保持正载。故每条支路的**输入扭矩份额**可达区间为 **18.4375%–31.5625%**，即 **184.375–315.625 N·m**，同一对的两支路同时取同一端点，另一对取相反端点。正误差端对应载荷比 $(1.2625,0.7375,1.2625,0.7375)$，原文表 10 中四个 GSAM 值为 $(1.25,0.75,1.24,0.76)$。以上区间是已标定模型在连续误差区间上的精确输出；表中数字是作者的仿真对照。该发表工况检验等刚度退化式，独立的非等刚度公差端点由上面的单调性及可达性证明支持。[Singh，§5.5、表 10 与式 (35)](https://doi.org/10.1016/j.mechmachtheory.2009.10.009)

## 投稿取舍与英文贡献表述

CGF 首选第 3 项作理论主线，用两个不等价的公开轮廓和立方体–棱台场景说明计算机图形学中的方向查询。AES 可围绕第 1、2 项组织从输入几何、区域判定到指定载荷的调用过程，并以三孔支架给出可判定的中间错误。若 AES 稿件主问题是公差设计，第 4 项足以独立组织成“给定几何、输出能实际取到的载荷范围”的研究。文中可比较精确分类次数、边界段数、方向误差和端点可达性。当前文献证据不足以给四项填写本软件的运行时间提升，也没有覆盖所有后来工作的优先权证明。

1. For a scalar load query with known regional contributions and independent whole-region membership tests of equal cost, we derive the minimum number of tests needed to meet a prescribed absolute tolerance. On the published three-hole bracket geometry, one membership test suffices for the selected bending moment, whereas the normal force requires all three at zero tolerance.
2. We recover uniform-pressure geometric moments from classified intersection curves by weighting each curve with the difference of its incident face weights. On the three nominal bracket holes, 12 rational quadratic arcs represent the circular boundaries exactly. Any inscribed straight-edged representation requires at least 771 segments to meet a relative tolerance of $10^{-4}$ on each hole's normal-force correction.
3. For rigid overlap queries with regular transverse intersections and finitely many planar coincidence patches, we characterize when all motion directions admit a common first-order prediction. This holds exactly when the signed projected multiplicities cancel almost everywhere within each unoriented normal class.
4. For a freely floating, diametrically paired four-planet model with independent stiffness and clearance intervals, we derive attainable bounds on every fixed linear load projection from two explicit endpoint evaluations. The equal-stiffness specialization recovers the published load-sharing relation and assigns each branch 18.4375–31.5625% of input torque across the published positional-error span.
