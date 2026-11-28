# 给定切向力，接触面还能承受多少扭矩？

给定平面接触域、压强 \(p\)、各向同性库仑系数 \(\mu\) 和指定切向合力 \(F=(F_x,F_y)\)，求同一分布接触能平衡的扭矩区间。每个上限都有两份可独立核验的依据。一份给出恰好产生指定合力、且各点都满足摩擦约束的切向力密度。另一份给出超过该扭矩后任何力密度都无法满足的功率不等式。实际实现把两者的扭矩差也算出来。这个输出回答的是给定法向载荷后的静态承载能力。齿轮实测压强、启滑瞬态和摩擦材料识别需要各自的试验。

## 论文中的计算流程

| 文献 | 论文实际计算的量 | 同问题的对照 |
| --- | --- | --- |
| Goyal、Ruina 与 Papadopoulos，从局部库仑圆出发，用给定滑动方向上的最大功率描述摩擦极限面；Lynch 等用纯平移与纯扭转两个截距拟合椭球。 | 指定面压与运动后求极限合力、力矩，或用椭球判断输入载荷。 | 椭球用连续模型独立积分所得的纯扭转载荷和精确的纯平移上限校准。中心对称面上，给同模切向力时，椭球预言相同的剩余扭矩。 [极限面原文](https://bdml.stanford.edu/twiki/pub/Main/NoeEsparza/Goyal1989_LimitSurface_powerMethod.pdf) · [Lynch 等，式 (1)–(3)](https://publications.ri.cmu.edu/storage/publications/pub_files/pub2/lynch_kevin_1992_2/lynch_kevin_1992_2.pdf) |
| Arslan Waltersson 与 Karayiannidis，IEEE Transactions on Robotics，2024。式 (19)–(20) 对网格局部摩擦求和，式 (21) 在瞬时转动中心附近用四角双线性插值。 | 指定速度后计算分布式摩擦力及扭矩；还讨论了预计算极限面与降阶动力学。 | 实际运行作者 Python 和 C++ 的分布式稳态入口。取 \(\mu_s=\mu_c=1\)，黏性为零；用相同的两变量反求程序匹配指定的切向合力。部分覆盖的格子按真实覆盖面积分配载荷。 [正式论文](https://doi.org/10.1109/TRO.2024.3410455) · [作者稿，第 IV-C、IV-D 节](https://arxiv.org/pdf/2308.01123) · [复测的作者版本](https://github.com/Gabrieleenx/FrictionModelling/tree/f4c23f2fa882bd85c1a7c443cd03e51cb6ad35db) |
| Jia 与 Erdmann 在第 2.2 节用极坐标把面摩擦积分降为一维，多边形有闭式。Chervinskiy 也给出了多边形均压下的耗散、合力及力矩。 | 已能准确计算给定运动的多边形摩擦。 | 另运行双精度边界公式加合力反求，并用独立的径向积分验证。本文可主张的是连续域上给定合力的可行力场、排除超载的上界及二者间隙；多边形正向积分和摩擦极限面均有先例。 [Jia 与 Erdmann，第 2.2 节](https://faculty.sites.iastate.edu/jia/files/inline-files/IJRR99.pdf) · [Chervinskiy，2017](https://doi.org/10.23670/IRJ.2017.60.045) |

## 证明与计算

令 \(d\nu=\mu p\,dA\)，\(W=\int d\nu>0\)，\(c_p=\int r\,d\nu/W\)，\(J(x,y)=(-y,x)\)。以 \(\|t(r)\|\le1\) 表示归一化切向力密度。于是 \(F=\int t\,d\nu,\ M=\int (Jr)\cdot t\,d\nu\)。若 \(\|F\|>W\)，任何力场都不能产生该合力。若 \(\|F\|=W\)，三角不等式取等迫使 \(t=F/W\) 几乎处处成立，唯一可行扭矩为 \(c_p\times F\)。

对 \(\|F\|<W\)，任取 \(\lambda\in\mathbb R^2\)。记 \(b=\lambda+Jr\)，\(S=\int\|b\|\,d\nu\)，\(t_0=b/\|b\|\)，在零速度单点可任取单位圆内的值。计算 \(f=\int t_0\,d\nu,\ m=S-\lambda\cdot f\)。由逐点不等式 \(b\cdot t\le\|b\|\)，**任何**产生 \(F\) 的力场都满足 \(M\le S-\lambda\cdot F\)。

反向构造取 \(e=\|F-f\|\)，任选 \(\eta\in[e/(e+W-\|F\|),1]\)，令

\[
t_*(r)=(1-\eta)t_0(r)+\frac{F-(1-\eta)f}{W}.
\]

积分立即给出指定合力 \(F\)。均匀项的分子范数至多为 \((1-\eta)e+\eta\|F\|\le\eta W\)，从而 \(\|t_*\|\le1\)。这个场的扭矩为 \((1-\eta)m+c_p\times[F-(1-\eta)f]\)。它给出最大可行扭矩 \(M_+(F)\) 的下界，上段的功率不等式给上界。利用反向力场，最小扭矩 \(M_-(F)=-M_+(-F)\)。两个可行场的凸组合实现其中间的每一个扭矩。程序分别返回可承受、超过极限或给定误差下未决。

这两份证据可任意逼近同一个极限。对有界正面积接触域与面积可积的压力，\(S(\lambda)-\lambda\cdot F\ge(W-\|F\|)\|\lambda\|-\int\|r\|d\nu\)，故有最小点。零速度点的面积测度为零，求导得 \(\nabla S=f\)；在最小点 \(f=F\)，此时 \(\eta=0\)，两界相等。实现使用浮点法寻找乘子，再以有理数和向外舍入的球算术重算上下界。即使寻优提前结束，两界仍有效；实际间隙超过目标会明确返回较宽的区间。[多边形实现和载荷分类](../../../../benchmarks/aes/friction_torque_capacity.py)

对均压分片，令 \(c=J\lambda,\ d=\|r-c\|\)。由 \(\nabla d=(r-c)/d\) 和 \(\nabla\cdot[(r-c)d]=3d\)，有

\[
\int_D t_0\,dA=\oint_{\partial D}d\,(dx,dy),\qquad
\int_D d\,dA=\tfrac13\oint_{\partial D}d\,[(x-c_x)dy-(y-c_y)dx].
\]

去掉零速度点周围半径 \(\epsilon\) 的小圆后应用散度公式，新增边界的积分随 \(\epsilon\to0\) 消失。直线段有平方根与反双曲函数的原函数。对有理 Bézier 边，将相对坐标的两分子先除以公因子 \(g\)，使剩余平方和在实区间上严格为正。隔离 \(g\) 的实零点，在符号确定处积分，在窄根区间用绝对值包围。孔沿反向边界计数。这样可直接处理瞬心在边上及孔内的情形。输入是具有已知方向及拓扑的闭合面域；归档的齿轮查询使用水平端面及给定的均匀压强。[有理曲边计算](../../../../benchmarks/aes/friction_cad_capacity.py) · [圆周零速度点及旋转、平移、饱和载荷的独立解析核验](controls.json)

## 哪些载荷会被判反

取 20 × 0.5 mm 的中心对称矩形，\(\mu\int p\,dA=10\) N。按两个纯运动校准的椭球，对 8 N 切向力给出 \(30.03260\) N·mm 的扭矩上限。

| 8 N 的施加方向 | 本方法的上限，N·mm | 椭球的误差 | 会被判反的一组载荷 |
| --- | ---: | ---: | --- |
| 沿短边 | 18.04901 | 高估 66.39% | 25 N·mm 被判为可承受，实际超过模型极限 |
| 沿长边 | 33.31148 | 低估 9.84% | 32 N·mm 被判为超限，实际存在满足约束的力场 |

这两个问题的纯平移极限、纯扭转极限、接触形状和压强完全相同。任何对这两个方向输出同一扭矩的估计至少有一处误差达到 **7.63123 N·mm**。几何细长使差异容易观测。设长、短边半长分别为 \(a,b\)，短边方向载荷为 \(fW\)。取 \(t_y=\mathrm{sign}(x+af)\)、\(t_x=0\) 得可行扭矩 \(M_0=Wa(1-f^2)/2\)。对任何可行场，\(\int x t_y\,d\nu\le M_0\)，因为 \((x+af)t_y\le|x+af|\)，且 \(\int t_y\,d\nu=fW\)。另外 \(-\int y t_x\,d\nu\le Wb/2\)。因此真实上限位于 \([M_0,M_0+Wb/2]=[18,19.25]\) N·mm。这个独立不等式已能证明第一种误判，无需信任反求程序。[原始输入、全部区间与判别结果](strip.json)

## 独立验证

五种正面积接触共 45 次定力查询，包含方形、狭长矩形、方框、分离双垫以及偏置、不同压强的双垫。最大区间宽度为 \(2.57\times10^{-12}\) N·mm。独立的扇形面积积分与区间下端的最大数值差为 \(2.59\times10^{-12}\) N·mm。另一条无误差界的高精度对照把双精度多边形边界公式和普通非线性反求联用，在这组数据上也达到 \(2.63\times10^{-12}\) N·mm。严格区间的意义在于判定临界载荷时能核验上下两侧。[方形](square.json) · [带孔](square-frame.json) · [分离面](two-pads.json) · [非均匀压力](unequal-pads.json)

在三个齿轮姿态上各取面积最大的一个端盖，共四种给定力，统一把该端盖的 \(\mu\int p\,dA\) 归一为 1 N。扭矩关于记录的面内参考点。另从输入曲线重建折线，水平切片、按奇偶填充，对每条内部横截线解析积分，再独立求根满足给定合力。每段 128 条弦时，12 项容量与 CAD 曲边结果的最大相对差为 **0.000600%**。这些是端盖几何在假定压力下可承受的切向载荷。现有数据未测量齿面摩擦或减速器实际启滑扭矩。

| 每个端盖的摩擦力预算均为 1 N | 零切向合力的扭矩上限，N·mm | \(F=(0,0.8)\) N | \(F=(0.8,0)\) N |
| --- | ---: | ---: | ---: |
| 一级开发姿态 6251 | 0.123959 | 0.054844 | 0.080813 |
| 一级留出姿态 34981 | 0.128014 | 0.056753 | 0.083528 |
| 二级斜齿留出姿态 2740 | 0.222728 | 0.099752 | 0.144568 |

圆环另外验证了整圈曲边和孔的方向；零切向合力的独立理想圆环公式为 \(\tfrac23(R^3-r^3)/(R^2-r^2)\)，半径为 10 和 8 mm 时得到 9.037037 N·mm。对准确有理表示的单位圆盘，瞬心在圆周时合力的模为 \(8/(3\pi)\)，关于瞬心的支撑值为 \(32/(9\pi)\)；两者可在该点设置极坐标、沿弦 \(0\le\rho\le 2\cos\theta\) 对面积直接积分。解析核验覆盖有理圆弧的端点和段内零速度点。[圆环结果](cad-annulus.json) · [一级留出独立切片](slice-held-stage1-34981.json) · [二级留出独立切片](slice-held-stage2-2740.json) · [原始曲边的定力结果](cad-held-stage2-2740.json)

## 与 2024 年作者程序的同量比较

下表对同一批 45 次定力反求分别计时，每次取三次运行的中位数，再将 45 个中位数相加。五个面域提前准备；作者网格的准备时间另存。另给式 (21) 加了一个较强的实现：对固定面域按需要缓存插值四角的合力与力矩，跳过零压格，允许不同载荷复用缓存。其 101 × 101 结果与作者 Python 版本最大相差 \(1.87\times10^{-12}\) N·mm。以下误差均相对独立面积积分。[比较与计时程序](../../../../benchmarks/aes/friction_capacity_comparison.py)

| 同一批定力查询 | 时间和，s | 最大扭矩绝对差，N·mm | 返回连续压力场的上下界 |
| --- | ---: | ---: | --- |
| 作者 Python，101 × 101，双线性插值 | 9.522 | 0.02033 | 无 |
| 作者 C++，101 × 101，双线性插值 | 44.099 | 0.02033 | 无 |
| 缓存四角，101 × 101 | 0.645 | 0.02033 | 无 |
| 缓存四角，201 × 201 | 1.446 | 0.00852 | 无 |
| 双精度连续多边形边界，加定力反求 | 0.781 | \(2.63\times10^{-12}\) | 无 |
| 本文连续可行场及功率上界 | 0.880 | \(2.59\times10^{-12}\) | 有 |

在相同输入上，101 × 101 的缓存网格更快，最大误差约 0.020 N·mm。即便用 101 与 201 两级事后做二阶外推，最大绝对差仍为 0.00559 N·mm。相比双精度连续多边形计算，返回可验证的可行场和上界多用约 13% 的时间。这组查询没有覆盖动力学时间推进、预计算整张极限面后的摊销性能或连续变化的几何。

[沿两个方向加载的完整容量曲线（PDF）](strip-capacity.pdf)

## English manuscript wording

We bound the torque that a prescribed planar contact pressure can sustain at a specified tangential force. A feasible traction field supplies the lower bound, while a virtual-power inequality excludes torques above the upper bound. The construction applies to piecewise-uniform polygonal patches and oriented rational boundaries. For a 20 × 0.5 mm patch with a 10 N Coulomb force budget, an 8 N load transverse to the long axis left 18.049 N·mm of torque capacity. Rotating the same load through 90° increased the capacity to 33.311 N·mm. The axis-calibrated ellipsoid predicted 30.033 N·mm in both cases and reversed the admissibility decision for two test loads. Independent area integration agreed with the predicted capacities to within 0.00060% across twelve normalized gear-cap queries.

## 复现

使用 Python 3.12、NumPy、SciPy、Matplotlib 和 python-flint 0.8.0。作者版本另存在本地构建目录。下面的可选原生对照通过 pybind11 编译同一版本的 distributedModel.cpp 与 utils.cpp，模块名为 FrictionModelCPPClass；Windows 的 MSVC 使用优化 /O2，并预包含 cmath、定义 _USE_MATH_DEFINES、提供类型别名 using uint = unsigned int。构建出的模块目录须加入 PYTHONPATH。常规 Python 对照和证书可直接运行。

~~~powershell
$r='results/aes/contact-research/friction-capacity'
$c='results/aes/contact-research/contour-bounds'
$a='build/contact-research/paper-baselines/friction-lugre'
git clone https://github.com/Gabrieleenx/FrictionModelling.git $a
git -C $a checkout f4c23f2fa882bd85c1a7c443cd03e51cb6ad35db
$env:OPENBLAS_NUM_THREADS='1'
python benchmarks/aes/friction_capacity_controls.py "$r/controls.json"
foreach ($caseName in 'strip','square','square-frame','two-pads','unequal-pads') {
  python benchmarks/aes/friction_capacity_comparison.py $caseName $a "$r/$caseName.json"
  python benchmarks/aes/friction_capacity_comparison.py $caseName $a "$r/$caseName.json" --cached --grids 21 51 101 201
  # Optional author C++ module
  python benchmarks/aes/friction_capacity_comparison.py $caseName $a "$r/$caseName.json" --native
}
foreach ($fixture in 'annulus','stage1-6251','held-stage1-34981','held-stage2-2740') {
  python benchmarks/aes/friction_cad_capacity.py "$c/tilt-$fixture.json" "$r/cad-$fixture.json"
  python benchmarks/aes/friction_capacity_slices.py "$c/tilt-$fixture.json" "$r/cad-$fixture.json" "$r/slice-$fixture.json"
}
python benchmarks/aes/friction_capacity_figure.py
~~~
