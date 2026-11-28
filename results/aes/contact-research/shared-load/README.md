# 承载区出现时的罚刚度分摊

论文对照复核。删除浅区的实验测量罚力律的切换敏感性。逐齿刚度不同时，等深对称势会丢失齿间分摊差异。基于 2024 年论文方程的替代方向见[载荷可达范围](attainable-range.md)。

冻结的两种 CPU 方法都把每个正深度区的弹性载荷除以正深度区数。独立弹簧累加则保留各区完整刚度。两者在一个有效区上相同，四个同深区并联时总力分别为单区的 1 倍和 4 倍。连续压力场和面积加权的接触势给出了不同的物理模型。本文研究分区深度罚力在换区时怎样同时控制单区标定、连续性和能量一致性。已有研究用光滑范数近似最大值；本文的结论是接触标定条件的冲突、显式放宽量及其可测代价。[压力场接触](https://arxiv.org/abs/1904.11433) · [面积加权接触势](https://arxiv.org/abs/2307.15908) · [范数聚合](https://pure.tudelft.nl/ws/portalfiles/portal/9821531/postprint.pdf)

## 输入、要求和证明

Xu 和 Barbič 按接触法向及力矩方向调整刚度，以控制六自由度触觉接触的刚度；Tang 等沿运动特征积分连续罚力。本文考察可互换深度坐标在区数改变时的标定误差。单调、幂等、零元下的最大值唯一性也与已有聚合算子理论一致。此处将该性质用于深度势，导出总法向力的可达误差界，并在同一组齿面上分离区数切换的影响。[Xu 和 Barbič](https://viterbi-web.usc.edu/~jbarbic/stiffnessScaling/) · [Tang 等](https://gamma-web.iacs.umd.edu/CPF/paper.pdf) · [聚合算子的最大值性质](https://www.sciencedirect.com/science/article/abs/pii/S0020025510004135)

考虑有限个可互换的无摩擦弹性区，深度坐标为非负数，刚度系数统一为 $k>0$，单区力为 $kd^a$，$a>0$。讨论能量对这些深度的偏导和各法向力**标量之和**。将梯度用于机构广义力还需要真实的功共轭运动学映射。

1. 旧区共享后的力矩为 $T$，新增区自身的未分摊力矩为 $w$，旧区数为 $m>0$。新的轴矩减去旧轴矩恰为 $(w-T)/(m+1)$。若力臂有界且新深度趋于零，则有限跳量为 $-T/(m+1)$。
2. 设对称势 $U$ 对每个深度单调不减，零深度区可删除，且要求在同深情况下对共同位移的总力与单区严格相同。由零点积分得 $U_n(D\mathbf1)=U_1(D)=kD^{a+1}/(a+1)$。对任意向量取 $D=\max d_i=d_j$，有 $De_j\le d\le D\mathbf1$。两端势相等，故唯一可行的势为 $U_1(\max d_i)$。在两个正的最大深度并列时，分别增加或减少其中一个深度得到不同单侧导数。由此，满足全部要求的处处可微势不存在。
3. 将严格标定放宽为相对偏差 $\epsilon$。取 $U_p(d)=k\lVert d\rVert_p^{a+1}/(a+1)$，$p>1$。令 $r_i=d_i/D$，$S=\sum r_i^p$，得到 $F_i=kD^a S^{(a+1)/p-1}r_i^{p-1}$。在原点取零力，各分量随新增区深度连续趋于相应旧值。对至多 $N$ 个有效区，由 $S\le\sum r_i^{p-1}\le N^{1/p}S^{(p-1)/p}$ 和 $1\le S\le N$ 可知 $1\le\sum F_i/(kD^a)\le N^{(a+1)/p}$。只激活单区和全部同深时分别取等号。选择满足 $N^{a+1}\le(1+\epsilon)^p$ 的整数即可。以四区、线性弹性和 5% 标定预算为例，最小整数为 57，最坏上偏为 4.9844%。计算以最大深度缩放，避免直接对微米深度取 57 次幂。

## 同几何对照

使用 25 个真实减速器姿态的 STEP 载荷区，每区记录质心、压力向量、压力力矩臂及侵入深度。重新组合的八个载荷量逐项与原 STEP 对照相同。对每个姿态固定其余几何，只删除最浅区，或让它的深度从正值趋于零。二级第 16 步，旧区域的分摊变化为 −92.254 N·m，而新浅区自身只承担 +2.314 N·m。实际有限删除效应绝对值为 89.940 N·m。在具有至少两区的所有姿态中，删除最浅区造成的最大绝对轴矩变化，共享法为 89.940 N·m，连续势为 4.543 N·m，单纯按深度加权为 36.934 N·m。它们衡量相同几何下的模型敏感性。[逐区 STEP 输入](step-regions.json) · [各力律逐姿态结果](results.json)

对 $k=1.6\times10^8$ N/m 的两并联深度做一次矩形加载卸载，角点为 (0,0)、(20,0)、(20,5)、(0,5) µm。共享律闭合路径做功 0.015 J，深度加权为 0.007843 J，独立弹簧和连续势的绝对积分残差均低于 $6\times10^{-18}$ J。另在非对称和并列最大深度处用中心差分计算势梯度，最大归一化偏差为 $5.59\times10^{-11}$。力律替换相对原 STEP 共享模型的单帧轴矩最大变化达到 193.14 N·m。该值体现明显的载荷重分配。真实齿刚度、不同齿对的弹性耦合和全机构机械功还需材料或实测数据；冻结动力学继续使用原有共享法。

## English description of the measured result

We identify a discontinuity in count-normalized patch stiffness and isolate its contribution to shaft torque on identical STEP contact regions. Exact equal-depth calibration, zero-depth deletion, and a nonnegative conservative response force the depth potential to depend only on the maximum penetration, which precludes differentiability at positive ties. A power-norm potential relaxes calibration by a prescribed amount while preserving single-patch response and continuous patch entry. With at most four patches and a 5% allowance, the maximum torque sensitivity to removing the shallowest patch decreased from 89.94 to 4.54 N·m across the multipatch reducer poses. The alternative also changed the nominal torque distribution, which requires independent mechanical calibration.

从仓库根运行 `python benchmarks/aes/shared_load_calibration.py build/shared-load-check.json` 可重算全部模型对照、路径功及差分验证。
