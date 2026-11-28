# 端盖共面时，轴向移动会让重叠体积怎样变化？

后续已完成倾转、反向外接和多区抵消的方向性试验。[完整推导、第三项贡献及外部对照](directional-rates.md)

这是对第三项候选的初步检验。前一项几何查询按面归属求均匀压力的面积向量和矩。即使那六个积分全部精确，也需要检查它们能否代表任意运动方向的体积一阶变化。实际减速器的一级齿轮端盖位于同一平面，给出了一个可以直接验证的情形。

## 已有算法和可检验的差异

Wang、Xu 与 Xue 2026 的式 (22) 平均每条纤维的相交长度导数，得到重叠体积的梯度。Feng 2026 从平移与自旋计算接触体积变化率。两者都使人自然地问：在当前姿态，能否用一组固定梯度系数预测下一次任意方向的位移？Galerne 的定理 13 早已给出一个已知的非光滑特例，即一个集合与其自身的平移交集在零位移处的单侧导数。这里检查的是两个不同的实体，只在端盖上共享部分边界。原论文均未给出下列齿轮输入上的数值结果。[Wang 等 2026，式 (22)](https://doi.org/10.1007/s00466-026-02822-6) · [Feng 2026](https://doi.org/10.1007/s00466-026-02853-z) · [Galerne 2011，定理 13](https://doi.org/10.5566/ias.v30.p39-51)

## 对等高直棱柱的证明

设两实体分别为 \(P\times[0,H]\) 和 \(Q\times[0,H]\)，其中截面可以非凸、含孔或不连通。固定横向位姿，仅将后一实体沿轴平移 \(z\)。记 \(C=|P\cap Q|\)。由截面不变和两个轴向区间的交长直接得到 \(V(z)=C(H-|z|)_+\)。当 \(C>0\) 时，\(V'(0^-)=C\)，\(V'(0^+)=-C\)。用任意单个梯度 \(g\) 代表两侧，最大绝对误差至少是 \(C\)，因为两侧目标相距 \(2C\)。用共面上下端盖的面积之和可直接得出斜率跳变量 \(2C\)。这给出了输入条件、结果和可独立检查的精确解。

当目标是接触势 \(U(V)\) 的方向变化率，且 \(U\) 在 \(V(0)\) 可微，两侧结果只需各乘 \(U'(V(0))\)。所测数值的单位为 mm²，真实载荷还需要确定势函数或面压。一般斜齿轮、共同端盖上转动产生的非恒定法向速度，以及相反朝向的外接面都需另行分析。

## 两个 STEP 姿态的独立复算

程序先以母面归属查找共面端盖，并从面直接积分面积。另一路沿轴各移正、负 0.1 mm 和 0.01 mm，在四个新位姿重算完整三维布尔体积，两路共享输入实体和基准位姿。表中数值是 0.01 mm 的左右割线，符号按同一轴正方向定义。[程序](../../../../benchmarks/aes/coincident_cap_derivative.py)

| 一级减速器姿态 | 由端盖预测的左右斜率之差，mm² | 体积左割线，mm² | 体积右割线，mm² | 斜率差的相对偏差 |
| --- | ---: | ---: | ---: | ---: |
| 开发姿态 6251 | 0.006990772 | +0.003495385 | −0.003495385 | 0.0000127% |
| 留出姿态 34981 | 0.012827815 | +0.006417249 | −0.006417249 | 0.0521% |

留出姿态的 0.1 mm 割线给出约 0.0052% 的相对偏差，较小步长放大了数值体积差的影响。仅用一阶中心差分，两侧几乎抵消。两侧变形的实验载荷、任意三维刚体运动的适用条件，以及相对已有单侧形状微分算法的效率优势，仍待检验。本页记录轴向初步试验；倾转和外部同量对照由后续试验给出。[开发姿态各位移的体积](cap-slope-stage1-6251.json) · [留出姿态各位移的体积](cap-slope-held-stage1-34981.json)

## English research note

At two first-stage gear poses, positive and negative axial translations both decreased the overlap volume. The one-sided derivatives have opposite signs when expressed in the same axial coordinate. For aligned prismatic bodies of equal height, their difference is exactly twice the overlapping cross-sectional area. At the held-out pose, direct integration of the common cap faces predicted a slope jump of 0.0128278 mm². Rebuilding the Boolean solids after axial offsets of ±0.01 mm gave a jump of 0.0128345 mm².

## 复现

~~~powershell
$results='results/aes/contact-research/contour-bounds'
python benchmarks/aes/coincident_cap_derivative.py "$results/cap-slope-stage1-6251.json"
python benchmarks/aes/coincident_cap_derivative.py "$results/cap-slope-held-stage1-34981.json" --case held-stage1-34981
~~~
