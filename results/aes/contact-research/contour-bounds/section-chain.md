# 直接从 STEP 相交边求面积向量与压力几何矩

给定两个已定位的封闭 STEP 实体和一个固定参考点 \(o\)，求所有相交区合计的六个几何分量。每个分量沿用项目既有的面归属约定：只属于第一物体的面取正，只属于第二物体的面取负，两物体共用的面取零。输入与完整布尔对照使用相同的曲面、位姿和 OCCT 曲线拟合设置。这组输出可用于均匀面压的几何计算；如需逐区压入深度、体积、质心或不同的压力权重，需另外求这些量。

## 哪一步可以省掉

梁思立等的 B-Rep 布尔算法研究了曲面配对、相交边两侧的局部信息与面分类，同时实测了 OCCT、Parasolid 和 ACIS。常规布尔求交须得到可供后续查询的实体。我们要的是两个定积分，可以保留相交和原边分割，直接计算边的符号与重数，省下装配交集面、壳和实体的工作。本文计时的实际布尔程序是 OCCT。梁等的新实现未参与本试验。[梁等，B-Rep 模型高效布尔运算算法](https://doi.org/10.3724/SP.J.1089.2024-00367) · [OCCT 布尔运算规范](https://dev.opencascade.org/doc/overview/html/specification__boolean_operations.html)

令 \(r=x-o\)。在有界、可定向、分片光滑的面上应用 Stokes 公式，并对上述面归属求和，可写为

\[
A=\frac12\sum_e m_e\int_e r\times dr,\qquad
M_o=-\frac12\sum_e m_e\int_e \|r\|^2\,dr.
\]

同一壳上相邻面沿共享边诱导相反方向。因而 \(m_e\) 等于该边两侧的面归属权之差，乘以与所选边参数方向对应的符号。这个差值解释了两类实际情况。

- **横截交线。** 两个母面分别来自两物体。第一物体的受限面片朝第二物体外部的切面内余法向，等于第二物体外法向在该切面内的投影。故正向边切线平行于 \(n_A\times n_B\)。沿该方向，第一面贡献 \(+1\)，第二面改变符号后再贡献 \(+1\)，重数为 2。
- **同向共面端盖的边缘。** 一侧是两物体共用的端面，权为零。另一侧由一物体的侧面提供，权为 \(+1\) 或 \(-1\)。边方向继承该侧面原有的有向边，故重数绝对值为 1。辨认它需要内核保存的原始边、分割边和对侧端面的关系。仅凭一条空间曲线的形状无法决定其符号。

算法处理相交内核已经完整分割的横截边，以及在两物体同向共面端盖上的单侧原始边。每条端盖边须有可辨认的原始边、对侧平面及相邻侧面。程序检查有向平面、子边参数方向和带权端点平衡。对普通交线，在三个内部位置检查两面法向及边切向。三点检查有助于发现输入异常，区间内处处横截属于理论前提。遇到未分类边、未闭合、相切或重合的未决情形，程序复用已有相交数据走完整布尔分支。证书覆盖给定曲线上的积分；OCCT 生成交线的几何误差另列。[边归属实现](../../../../benchmarks/aes/pressure_section_chain.py) · [几何量推导](README.md)

## 实体相交与数值积分各贡献多少

四种配对来自仓库 STEP 零件，即球与平板、两球、滚子与内滚道、滚子与外滚道。每种指定 0.006、0.035、0.110 mm 三种压入量，改变位置或方位，得到 12 个真实三维交集。它们是定姿构造的算例，未记录为实验载荷。独立解析参照从原始球面、平面或圆柱面直接积分。球–板的有向面积模为 \(2\pi h(2R-h)\)。两球以交圆半径代入 \(2\pi r^2\)。滚道上若覆盖半角为 \(\beta\)，面积模为 \(4HR\sin\beta\)，其中 \(H\) 为滚子高度。三类面均可由对称轴得到独立的几何矩。四种配对的面积和矩分量最大偏差分别为 \(1.44\times10^{-11}\) mm²、\(5.69\times10^{-11}\) mm³。[全部几何、解析参照和逐轮结果](boolean-comparison.json)

**积分本身。** 以每个分量 \(10^{-7}\) mm² 或 \(10^{-6}\) mm³ 的绝对半径为限，在 12 个输入上各方法均成功。公开 Arb 方法逐段计时合计 637.72 ms，上一轮统一参数并归并后是 157.26 ms。Moir 等的有理积分流程先求有理部分，再求对数或反正切部分。我们对至多二次分母复现这一流程的专门情形，用精确有理系数和球算术给出定积分包围。逐段计算并缓存相同分母的原函数项只需 **51.50 ms**。在这个较强对照上，先按原参数的相同分母归并再求积为 **34.55 ms**，加速约 **1.49 倍**；增加统一参数步骤反而升至 46.31 ms。这里没有测试 BPAS 全程序的运行速度。[Johansson 的 Arb 算法](https://arxiv.org/pdf/1802.07942) · [Moir 等，Numerical Algorithms 2020](https://doi.org/10.1007/s11075-019-00726-6) · [逐分量实现](../../../../benchmarks/aes/conic_pressure_moments.py)

**完整几何查询。** 两条路径都从内存中的已定位实体出发，读取 STEP 和设置位姿不计时。每一轮重新计算一次两实体的几何干涉，向两条路径计入同一段耗时。两路独立生成边链，使用相同的积分代码，每轮交换下游先后。布尔对照给定同一矩参考点，跳过体积、质心及已消去边的几何转换。计时数字来自逐姿态中位数之和。交线后处理的耗时已经包括积分。只报后处理会夸大节省的比例。[比较程序](../../../../benchmarks/aes/pressure_section_comparison.py)

最初三个减速器姿态的带符号控制点序列均与事先归档的布尔边界完全相同。第一级第 6251 步有 20 段绝对重数 1、4 段绝对重数 2。第二级第 16 步对应 34、35 段。拓扑相同通过逐一比较所有有理 Bézier 段的二进制控制点、权重和正反方向净重数来验证。两边在同一表示上相等，因此这些曲线的精确积分也相等。[初始 15 个姿态](section-comparison.json)

Requicha 与 Voelcker 给出了实体边界求值、分类与合并的布尔算法流程。Yang 等 2025 年改用具有误差控制的三角网格定位曲面交线，再处理退化与拓扑问题。2026-11-29 核对 Yang 等的公开仓库，主分支 `5c574e5` 仅有说明和许可证，无已发布版本。本试验复测的现代标准内核为 OCCT，比较结果不能推出快于 Yang 等或梁等的方法。[经典边界合并算法](https://doi.org/10.1109/PROC.1985.13108) · [Yang 等，ACM TOG 2025](https://doi.org/10.1145/3730908) · [作者仓库快照](https://github.com/ying-yu-yang/SolidBoolean/tree/5c574e5ed21b3ec04dee0ba447b836541f309a98)

四个留出姿态取自冻结轨迹，先排除开发所用的三个姿态，再按每级姿态编号的固定 SHA-256 键选前两个。首次求交后，为每个留出姿态另起一组三维实体，重新执行默认布尔运算并对比有向曲线。四个姿态均吻合。为了减少布尔对照的 Python 开销，又改用 OCCT 的 BOPAlgo_BOP 反向查询面来源，关闭高层历史收集。下表是这个较强对照，单位为秒，每种方法均包含生成干涉数据的时间。[原生内核对照，19 个姿态](native-section-comparison.json) · [首次留出验证](heldout-section-comparison.json)

| 输入 | 完整布尔与积分 | 交线与积分 | 总查询加速 | 节省的总查询时间 |
| --- | ---: | ---: | ---: | ---: |
| 四种球、板和滚道配对，12 个姿态 | 0.469 | 0.218 | 2.15 倍 | 53.5% |
| 减速器，3 个开发姿态 | 52.307 | 41.638 | 1.26 倍 | 20.4% |
| 减速器，4 个留出姿态 | 58.272 | 44.907 | 1.30 倍 | 22.9% |

留出组中，剔除几何干涉后的时间分别为 13.872 s 和 1.428 s。原高层接口的完整查询则为 62.055 s 和 44.695 s。以上按各姿态中位数求和，逐姿态快慢均可在原始记录中复核。单点相切、完全分离、实体重合及反向端面对接均进入完整布尔分支并给出零向量。带孔圆环的两条交线围成一个相交实体，直接计算的矩与理想值最大相差 \(4.17\times10^{-13}\) mm³。这些结果限于已定位的实体与几何量，多齿区采用不同面压时还需要逐区归属。

## 最接近的接触算法与折线误差

Feng 2021 第 4.2 节已经用三角形对求交线段，按两面法向的叉积定向，并允许逐段累加。式 (64) 求面积向量，式 (67) 用三角扇质心和有向面积求矩。因此，“从交线直接求接触量”及其普通交线方向均有明确先例。这里检验的差异是保留裁剪 CAD 曲线、给共面边缘正确计重，并对曲线积分给出误差界。Feng 2026 还已讨论残余法向扭矩及多区合并。[Feng 2021，第 4.2–4.4 节](https://doi.org/10.1016/j.cma.2020.113493) · [Feng 2026，Computational Mechanics](https://doi.org/10.1007/s00466-026-02853-z)

**同篇论文两种公式的核对。** 在单位方形、向上单位面压、参考点位于左下角时，直接面积分得到 \(M=(1/2,-1/2,0)\)。按 Feng 式 (67) 的三角扇求和得到相同结果。按式 (70) 印出的线积分系数计算，结果是 \((1/3,-1/3,0)\)。对任意分片光滑闭链，Stokes 公式给出的系数为 \(-1/2\)，因此式 (70) 印出的 \(-1/3\) 只给出该矩的三分之二。适用对象是该式所写的均匀面压几何矩。后续精度和速度对照全部使用正确的式 (67)。[作者稿式 (64)、(67)、(70)](https://cronfa.swan.ac.uk/Record/cronfa55381/Download/55381__18373__61542b81c8004d37907144d974798735.pdf) · [复现代码](../../../../benchmarks/aes/pressure_polyline_comparison.py)

**相同面积精度需要多少条边？** 对半径 \(r\) 的圆盘，将内接凸多边形的顶点直接给在真实圆周上，已经免去了从三角化曲面求交产生的位置误差。给定 \(m\) 条边，面积最大的是正 \(m\) 边形。证明可取一个面积最大者，将任意三个相邻顶点的外侧两点固定，中间顶点必须位于该段圆弧的中点以使三角形高度最大。依次应用这一必要条件，各相邻圆弧等长。最大面积遂为 \(m r^2\sin(2\pi/m)/2\)。分别在相邻整数处以 192 位球算术验证可达与不可达，得到下表。下界适用于未外推的内接凸折线，用任意选点都无法减少这个数目。

| 球压入平板的深度 | 面积绝对误差至多 \(5\times10^{-8}\) mm² 所需的最少直线段 |
| --- | ---: |
| 0.15 µm | 2,612 |
| 6 µm | 16,518 |
| 35 µm | 39,890 |
| 110 µm | 70,692 |

CAD 路线在同四个姿态各使用 3 段有理二次曲线，最大实测面积误差为 \(1.65\times10^{-12}\) mm²。此结果比较曲线表示的代价。若工程只要求 5%、1% 或 0.1% 的相对面积误差，最优内接折线分别只需 12、26 或 82 段，与半径无关。球冠有解析解，已知圆心与半径时可直接计算。对九个形状不规则的真实齿面区，向量化式 (67) 且直接给定达到相同误差的首个二次幂细分层级，合计用时 199.66 ms，CAD 精确或有界积分用时 138.56 ms。九区中 CAD 仅在四区更快，两个近直线区用一段弦即已达标。为保证比较同一种曲线积分，对导出的曲线端点微隙显式扣除了两种原函数相差的端点项 \([\|x\|^2 x]/6\)。折线的精度由事后真值核验，此处计时未向它收取搜索细分级别的成本。[折线精度、定理阈值与逐区计时](polyline-comparison.json)

## 与已发表的压力梯度离散比较

Allard 等在 SIGGRAPH 2010 的式 (11) 用规则像素柱累加重叠体积，并在第 3.2 节求位置梯度。对平板的刚性法向平移，每条穿过有载投影圆盘的法向射线贡献一个像素面积 \(s^2\)。单物体的平移体积梯度因此估为 \(N_{\rm hit}s^2\)。我们直接用精确圆盘判定和整数格点计数重建该离散量，排除了三角化和深度舍入误差。与其比较的 CAD 输出是单物体的法向面积，等于上述带符号面积分量的一半。这里只比较该几何量的精度。[Allard 等，2010，式 (11) 及第 3.2 节](https://www.cs.mcgill.ca/~kry/pubs/sig10/sig10ldi-preprint.pdf) · [逐格复现程序](../../../../benchmarks/aes/pressure_gradient_pixels.py)

对 70 mm 视域，取每边 64 至 4096 像素的七种分辨率，以及每轴八个亚像素偏移，共 64 种网格位置。半径 55 mm 的球压入 0.15 µm 时，256 像素的规则在 **19/64** 种偏移返回零。由于任何输出都是像素面积的整数倍，\(\mathrm{dist}(\pi r^2/s^2,\mathbb Z)s^2\) 是所有网格位置共用的绝对误差下界。四个深度和七种分辨率的全部 **28** 种组合，这一下界均超过相同的 \(5\times10^{-8}\) mm² 目标。CAD 边界计算在四个姿态相对独立圆盘公式的最大绝对差为 \(1.65\times10^{-12}\) mm²。该下界只针对固定像素面积的单样本网格；论文的 GPU 速度、其他抗锯齿策略及更高分辨率均不在这个数字中。[逐分辨率的 64 个计数及误差下界](pixel-gradient.json)

## 与 2026 年纤维蒙特卡洛算法的同量比较

Wang、Xu 与 Xue 的式 (22) 对每条随机短线段内部的相交长度求导，然后平均。附录 A 在三维空间均匀取起点，方向为归一化的各向同性高斯向量；附录 B 通过隐函数求端点变化。对同一个球冠，仅平板沿法向平移时，只有在接触圆盘内穿过平面的线段贡献梯度。设圆半径为 \(r\)，给对照指定长度 \(\ell=r\) 以及预先知道接触位置的局部采样盒 \([-2r,2r]^2\times[-r,r]\)，体积 \(D=32r^3\)。盒子够大，能容纳任一方向上会命中圆盘的全部起点。以解析平面与圆盘求交消除体素、三角化及求根误差。[Wang、Xu 与 Xue 2026，式 (22)、附录 A/B](https://doi.org/10.1007/s00466-026-02822-6) · [几何特例的独立复现](../../../../benchmarks/aes/pressure_fiber_gradient.py)

令 \(\mu=|u_z|\)，各向同性三维方向给出 \(\mu\sim U[0,1]\)。固定方向时，能命中圆盘的起点集合是圆盘沿反向线段扫过的斜柱，体积 \(\pi r^2\ell\mu\)。每个命中样本对导数的贡献为 \(Y=D/(\ell\mu)\)，其他样本为零。因此 \(\mathbb E[Y]=\pi r^2\)，而 \(\mathbb E[Y^2]=(D\pi r^2/\ell)\int_0^1 d\mu/\mu=\infty\)。这个结论描述式 (22) 在指定连续、未截断的各向同性采样下的单姿态法向导数。其均值存在。截断近切方向、混合确定性方向或采用其他估计量均会改变计算。

32 个固定随机种子中，100,000 根纤维的相对误差中位数为 1.31%，14/32 次达到 1% 相对误差。800,000 根时中位数降至 0.714%，22/32 次达到 1%；在四个深度均无一次达到同一 \(5\times10^{-8}\) mm² 绝对误差。不同深度按半径缩放后使用相同的随机样本，因此有效独立重复数为 32。四个 CAD 查询相对圆盘公式的最大偏差是 \(1.65\times10^{-12}\) mm²。该对照衡量指定梯度的精度及误差性质；它与纤维方法处理一般可变形体的计算成本、GPU 吞吐量及整个非线性求解的收敛速度是不同的问题。[逐种子值与各精度门槛](fiber-gradient.json)

## English manuscript wording

For two positioned STEP solids, we compute the aggregate area vector and its first pressure moment about a prescribed point. We assign opposite owner signs to the two skins. Transverse intersection edges then enter twice, whereas the rim of a shared, equally oriented planar cap enters once. On four held-out reducer poses, the resulting signed rational curves matched those recovered by independently rebuilding the Boolean intersection. The summed median query time decreased from 58.27 to 44.91 s against an OCCT Boolean implementation with native reverse face ownership. On four sphere–plane poses, three rational boundary spans sufficed in each case. The maximum discrepancy in the normal volume gradient was \(1.65\times10^{-12}\) mm² against the analytic disk area. An inscribed polygon required at least 2,612 to 70,692 edges to meet a \(5\times10^{-8}\) mm² area tolerance over this depth range. These results concern a prescribed geometric query. Separate contact pressures in disconnected regions require region-specific loads and moments.

## 复现

PowerShell 下从仓库根目录运行。使用 Python 3.12、cadquery-ocp 7.8.1.1.post1、NumPy 2.1.2 及 python-flint 0.8.0。开始计时前将各输入读入内存。齿轮的完整重复运行需要数分钟。

~~~powershell
python -m pip install cadquery-ocp==7.8.1.1.post1 numpy==2.1.2 python-flint==0.8.0
$results='results/aes/contact-research/contour-bounds'
$env:OPENBLAS_NUM_THREADS='1'
python benchmarks/aes/boolean_moment_comparison.py "$results/boolean-comparison.json"
python benchmarks/aes/pressure_section_comparison.py "$results/section-comparison.json"
python benchmarks/aes/pressure_section_comparison.py "$results/heldout-section-comparison.json" --holdout
python benchmarks/aes/pressure_section_comparison.py "$results/native-section-comparison.json" --native-control --rounds 3
python benchmarks/aes/pressure_gradient_pixels.py "$results/pixel-gradient.json"
python benchmarks/aes/pressure_polyline_comparison.py "$results/pixel-gradient.json" "$results/polyline-comparison.json"
python benchmarks/aes/pressure_fiber_gradient.py "$results/pixel-gradient.json" "$results/fiber-gradient.json"
~~~
