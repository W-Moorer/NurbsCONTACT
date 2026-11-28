# 多接触区的夹持、倾转和预紧力算例

同一副有高度差的八垫夹具可以问三个不同的问题。给定总预紧力时，哪些垫在承载、支承力矩可能落在哪里？新的一对垫刚接触时，沿两个方向倾转会怎样改变重叠体积？给定侧向力后，这副夹具还能平衡多大的扭矩？另用八个不同大小的球冠考察曲边积分和力矩抵消，再用已归档的两级减速器姿态复算多载荷下的范围。下面的数值来自几何与力学模型。[八垫结果图（PDF）](eight-pad.pdf) · [运行程序](../../../../benchmarks/aes/complex_contact_cases.py)

## 八垫夹具

每块垫的工作面为 2 × 1 mm。上排垫心为 \((x,2)\) mm，其中 \(x=-9,-3,3,9\)，下排是对应垫心绕原点旋转 180° 的位置。四对垫的名义间隙依次为 0、4、11、21 µm。每垫名义法向刚度 12 N/µm，公差试验取独立的 10–14 N/µm，间隙各允许 ±1 µm。法向载荷遵循 \(f_i=k_i[\delta-g_i]_+\)。公差只进入支承力矩范围计算；下表摩擦查询固定名义反力，每个受压垫内按面积均布，取 \(\mu=0.25\)。这样可在两种摩擦算法中使用完全相同的压力场。

| 预紧力 | 名义承载垫数 | 支承力矩 \(M_y\) 的可达范围，N·m | 给定侧向力 | 沿 x 加载的剩余扭矩，N·m | 沿 y 加载的剩余扭矩，N·m | 校准椭球，两个方向，N·m |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 120 N | 4 | [−0.4143, 0.4143] | 24 N | 0.1543 | 0.0663 | 0.1560 |
| 600 N | 6 | [−0.9700, 0.9700] | 120 N | 0.6075 | 0.3327 | 0.5952 |
| 1,200 N | 8 | [−1.6136, 1.6136] | 240 N | 1.1221 | 0.6734 | 1.0963 |

**载荷判断。** 在 600 N 下，三对承载垫的逐垫反力依次为 160、112、28 N，第四对为零。对 120 N 侧向力和 0.450 N·m 扭矩，沿 x 施力存在满足局部库仑约束的力场，沿 y 施力超过上界。由纯平移和纯扭转校准的椭球会接受两个方向。固定几何和受压垫数，改成各垫等载，可隔离载荷分配的影响。在 1,200 N、沿 y 加载时，这项改动将容量从 0.6734 提至 0.7363 N·m，约高估 9.3%。[反力、端点参数、力场证书和逐项对照](clamp.json)

**复测较强的论文算法。** 三档预紧力、三个切向力比例（50%、80%、95% 摩擦力预算）、四个方向、二十档扭矩构成 720 个确定性判定。二十档取 \(0.05,0.10,\ldots,1.00\) 倍的 \(\mu N\times10\) mm。按连续力场证书，椭球有 64 次把超载判为可承受，1 次反向误判。实际调用 Arslan Waltersson 与 Karayiannidis 的分布式稳态程序，保留式 (21) 的双线性插值，101 × 101 格在这些判定上的误判数为 **0**。它在 36 个扭矩上界上的最大绝对差为 0.511 N·mm；相同规则的 201 × 201 缓存实现在此组降至 0.075 N·mm 以内。极坐标独立面积积分核查了连续方法乘子所产生的合力和扭矩。720 项共享夹具和连续阈值，计数适用于所列载荷网格，不能据以估计现场故障概率。[2024 年论文，式 (19)–(21)](https://arxiv.org/pdf/2308.01123) · [椭球的截距校准公式](https://publications.ri.cmu.edu/storage/publications/pub_files/pub2/lynch_kevin_1992_2/lynch_kevin_1992_2.pdf)

**接触切换。** 用相同的垫位置和间隙建立刚体 CAD，在趋近量 0、4、11、21、25 µm 处测试三个面内倾转轴。每弧度倾转叠加 0.5 mm 轴向抬升。21 µm 时最后一对垫刚好接触，绕 y 轴的左右体积变化率为 −25 和 +11 mm³/rad，任何单斜率至少有一侧误差达到 18 mm³/rad。到 25 µm，同一运动给出 −8 和 −8，单斜率足以描述这一姿态。独立参照按每块矩形上移动底平面的实际高度积分正厚度，直接取得有限转角的体积。15 组工况的最大单侧差，在步长 \(10^{-4},10^{-5},10^{-6}\) rad 下依次约为 \(6.00\times10^{-8},6.00\times10^{-10},6.01\times10^{-12}\) mm³/rad。此处给出刚体几何变化率；表中的静态反力还使用了法向刚度。[全部姿态和三个角步长](transitions.json) · [Wang 等的体积梯度及分方向对照](../contour-bounds/directional-rates.md)

## 八球冠与微小不对称

八个分离的球冠组成四对，球半径为 1–3 mm，初始压入量为 1–80 µm。首先使对称球冠的力矩抵消，再让单个球多压入 2 µm。在单位面压下，独立圆盘公式 \(A_i=\pi h_i(2R_i-h_i)\) 和力臂给出总面积和关于原点的矩。对称时总几何矩为零，此时报告绝对误差。扰动后 \(M_y=0.35115466\) mm³。原始 CAD 的 24 段曲线与解析值一致到 \(3\times10^{-15}\) mm³ 以内，重新构造完整布尔交集得到相同结果。球面和工作平面已知时可直接用圆盘公式；在本例中它提供了独立真值。为对应单侧单位压力，取两组相反归属表面的有向差的一半。

给两种方法相同的绝对误差预算，各面积分量 \(10^{-6}\) mm²，各几何矩分量 \(10^{-6}\) mm³。在已测试层级中，Feng 三角扇直接求和首次同时达标的是每曲段 2,048 条弦，两种状态均为 49,152 条弦。对相邻两级允许二阶外推后，每曲段 16 和 64 条弦的组合已可达标。就扰动工况的已准备边界查询而言，七次运行的中位数分别约为 11.3 ms（有理曲线）、19.7 ms（直接折线）、2.79 ms（两级外推）。两级对照从事后真值选择细分级别。该数据支持同一精度下的表示成本，以及已知圆滑工况上外推的效率；几何求交和外推级别搜索均在这组计时之外。[原始误差、层级和逐次计时](sphere-array.json) · [Feng 的网格接触算法](https://doi.org/10.1016/j.cma.2020.113493)

## 两级减速器的载荷复扫

在 25 个既有 STEP 姿态上统一改用 200、600、2,000 N 三档总载荷，保留先前固定的几何力臂和逐区独立公差。对横向支承力矩 \(M_x\)，75 次精确极值与逐间隙分段的 HiGHS 线性规划独立核对，最大端点差 \(2.3\times10^{-12}\) N·mm。三档载荷下可取正负两种符号的姿态数分别为 19、18、17。在二级姿态 25000，2,000 N 时的范围为 **[−3.0214, +3.1732] N·m**，两个端点各有一组可回代的刚度和间隙。新变化量是载荷，几何姿态沿用已有数据。论文的固定参数法用于算名义分摊，同输出的区间计算另用 LP 核查。[75 个区间与见证](gear-sweep.json) · [Pedrero 等的原始载荷分摊模型](https://e-spacio.uned.es/entities/publication/005c50dc-d2c6-4bf6-9d08-3fb55cbb2bc9/full)

## 最值得补做的物理验证

制作可独立调高度的八垫夹具，用压缩加载曲线标定每垫刚度、用轮廓仪记录实际高度，用相同材料与表面状态单独测摩擦系数。记录每块垫的反力或压力图，并将校准件和最终加载件分开。把实测输入同时交给椭球、分布式网格和连续方法，在采集启滑数据前冻结三条预测。优先测表中 600 N 预紧、120 N 切向力的 x 与 y 两个方向，以六轴力传感器记录实际扭矩和切向力，以光学位移测量确定启滑，另扫到各自启滑阈值。每次重装后随机化方向与顺序，并依据预实验的重复性给出阈值差的不确定度。如果两方向的实测阈值跨不过 0.450 N·m 或重复性不足以区分，就报告预测与实物的偏差。微观摩擦影响启滑阈值，尤其值得同时留存压力图及表面状态。[Dahmen 等的力–扭矩联合启滑实验](https://arxiv.org/abs/cond-mat/0502358)

另选独立齿廓或不同齿宽的一副齿轮，冻结原方法和公差获取流程，覆盖单齿/多齿啮合交替的完整周期。逐齿载荷宜用有标定关系的齿根应变核查；若只有传动误差传感器，验证量应限于传动误差。本文的算例可检验具体机制、收益以及它们失效的条件。创新性的文献判断还应对照最近邻方法是否已经给出同一输出、同样的保证。[Im 等，实测齿廓与传动误差](https://www.nature.com/articles/s41598-025-90010-6)

## English figure caption

**Load redistribution and torque capacity in an eight-pad fixture.** (a) Nominal pad reactions under a 600 N preload. (b) Maximum sustainable torque at a prescribed tangential force equal to 80% of the Coulomb force budget. The distributed grid resolves the directional difference, while the calibrated ellipsoid predicts the same capacity along both axes. (c) Left and right overlap-volume rates for tilt about the y-axis with axial lift. The rates coincide after the final pad pair has engaged.

## 复现

按[已有基线说明](../friction-capacity/README.md)配置 OCCT、python-flint、NumPy、SciPy、Matplotlib、mpmath 及作者代码。从仓库根目录运行。

~~~powershell
$out='results/aes/contact-research/complex-cases'
$authors='build/contact-research/paper-baselines/friction-lugre'
$env:OPENBLAS_NUM_THREADS='1'
python benchmarks/aes/complex_contact_cases.py clamp "$out/clamp.json" --author-source $authors
foreach ($case in 'transitions','sphere-array','gear-sweep') {
  python benchmarks/aes/complex_contact_cases.py $case "$out/$case.json"
}
python benchmarks/aes/complex_contact_figure.py
~~~
