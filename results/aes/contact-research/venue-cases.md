# AES 与 CGF 的复杂接触算例怎么选

目前最适合写成主结果的是共面接触时的方向导数。下列九格轮廓给出一个可以证明的精度差距，立方体与棱台将同一问题带到三维接触。若选工程软件方向，三孔支架能直接检验载荷接口应当保留哪些几何信息。本文只用发表文献、作者发布的几何及其解析推论。无新增接触仿真或计时。[CGF 期刊范围](https://www.eg.org/wp/eurographics-publications/cgf/) · [AES 期刊范围](https://shop.elsevier.com/journals/advances-in-engineering-software/0965-9978)

## CGF：哪些运动信息可以从当前几何恢复？

**同一个平移响应，两种旋转响应。** Benassi、Bianchi 与 D’Ercole 图 6 的两个轮廓各由九个单位方格组成。对每个轮廓 $P$，让它与自己的副本重合，再把副本平移 $u$。论文证明两个轮廓的 $g_P(u)=|P\cap(P+u)|$ 对所有二维平移均相等。沿水平方向移出 0、1、2、3、4 格，重叠面积依次为 9、4、3、1、0。全方向相等由引理 4.1 和命题 4.2 保证。[发表论文](https://doi.org/10.1112/S0025579310000549) · [作者稿，第 4 节和图 6](https://arxiv.org/pdf/1003.4122#page=12)

![Two nine-cell shapes, their centroidal rotation rates, and a common horizontal translation profile](published-polyomino.png)

我们改问一个问题。从重合位置开始，只把副本绕自身面积形心 $c$ 旋转，重叠面积 $A(\theta)$ 怎样变化？对图中分段直边，角度 $\theta$ 引起边界法向位移 $\theta (x-c)^\perp\cdot n+O(\theta^2)$。有限个顶点附近的扫掠修正为 $O(\theta^2)$。刚体运动保持面积，交集损失等于两域对称差面积的一半。角度反向时交集面积相同。因此

$$
D=\tfrac12\int_{\partial P}|(x-c)^\perp\cdot n|\,ds,\qquad A'(0^-)=D,\quad A'(0^+)=-D .
$$

令 $L=\{(0,0),(1,0),(0,1)\}$，把各离散点作为单位方格左下角。每条竖直暴露边积分 $|y-c_y|$，每条水平暴露边积分 $|x-c_x|$。用原函数 $z|z|/2$ 逐边求值即可得到下表。单位为格长平方每弧度。[精确分数计算和绘图脚本](../../../benchmarks/aes/published_polyomino_motion.py)

| 方格左下角集合 | 面积形心 | 左导数 | 右导数 |
| --- | --- | ---: | ---: |
| $2L+L$ | $(3/2,3/2)$ | $9$ | $-9$ |
| $2L-L$ | $(5/6,5/6)$ | $193/18$ | $-193/18$ |

两种几何的右导数相差 $31/18$。若预测器只接收完整的平移重叠函数，它在两例上的输入相同，必然给出相同的预测值。由三角不等式，至少一例的绝对误差达到 $31/36$；取两个真值的中点就达到这个二例下界。通过保留暴露边相对旋转轴的位置，两个真值都能直接求出。这是按论文几何推导的结果。能够访问边界或自行采样旋转的算法有更多输入，此下界不适用于它们。文献中可直接对照的算法是 Wang 等的随机纤维求导流程，其图 9 提供平移正方形；本例并未测定该算法在旋转上的误差。[Wang 等，2026](https://link.springer.com/article/10.1007/s00466-026-02822-6) · [原正方形算例](published-square/README.md)

**三维首次面接触。** Du 等的图 6 中，立方体落到顶面与其底面等大的棱台上。作者观察到 IPC 出现额外横移，其光滑表面方法保持对齐。取该场景中未变形、两面恰好对齐且其余部分分离的理想姿态。设面边长为 $a$，以穿过面心且平行于一条边的轴倾转，上下实体在接触平面两侧。令 $y\in[-a/2,a/2]$ 为离轴有符号距离。向任一侧倾转，半个面压入，另一半脱开，正向导数为 $a\int_0^{a/2}y\,dy=a^3/8$。首次接触的左右体积导数为 $(-a^3/8,+a^3/8)$，单位为长度³每弧度。沿法向单位压入则为 $(0,a^2)$，沿面平移或绕面法向旋转均为 $(0,0)$。三种情况使用同一几何，可以检验查询是否识别不同运动的接触类型。这些解析值描述瞬时体积；原文的横移是动力学结果。[Du 等，CGF 2024，图 6](https://doi.org/10.1111/cgf.15187)

**正文顺序。** 先用 Wang 等的平移对照说明何时需要两个斜率，再用九格反例说明获取更多平移数据仍会遗漏哪种信息，最后用三维棱台同时展示倾转和切向零响应。给两条分支分别报绝对误差，零响应具有明确单位，无需相对误差。若把实用性进一步写成“减少横移”或“改善 Newton 收敛”，还需要相同求解器与相同工况的下游证据。

## AES：一个接触合力能否验证力矩查询？

**首选三孔 L 形支架。** Gunderman 等第 3.3 节用 4 条闭环、20 段最高二次的有理 Bézier 曲线表达支架，图 8 比较已知积分域上的多项式积分。作者的 SPECTRAL PE 从有向边界构造求积规则，在选定次数内对多项式达到机器精度。这给出了强对照，均压合力及面内一阶矩也在该多项式范围内。双螺杆截面的 3 条闭环、128 段最高三次的曲线可作为扩大规模的发表算例；图 10 分列构造求积点和函数求值时间。[Gunderman 等，图 8、10](https://doi.org/10.1016/j.cad.2020.102944) · [支架的公开控制点与权重](https://github.com/davidgunderman/QuaHOG/blob/90e52409cfd497813d037d5fc0bc36f5669ab436/TESTS/Produce_Test_Objects/l_bracket.spline)

作者文件给出的三个名义圆孔半径均为 $1/4$。取右上孔心 $(3/2,3/2)$ 与左下孔心 $(-1/2,-3/2)$，坐标使用原模型长度单位。在同一个均匀法向压力 $p>0$ 下，检验两种候选积分窗口：第一个误把右上孔填实，第二个误把左下孔填实，其余完全相同。这是人为指定的错误对照。每种窗口相对于完整域的多余法向力都为 $p\pi/16$。对任一共同矩参考点，两窗口的力矩差为

$$
M_\mathrm{upper\ right}-M_\mathrm{lower\ left}
=((2,3,0)\times(0,0,1))\,p\pi/16
=(3,-2,0)\,p\pi/16 .
$$

这里按正 $z$ 方向加载，精确式针对名义圆，作者文件以浮点数存储曲线。算例可再加一个正对照：对同一完整孔域换矩参考点，应满足 $M_{o'}=M_o-(o'-o)\times F$。合力相等只能验证零阶矩；允许窗口复用于力矩查询还须验证一阶矩或几何覆盖。工程表应列出参考边界、孔的归属、合力与两个面内矩分量、参考点和单位。完整域的谱积分能给正确结果。我们能主张的架构收益是用逐输出的验收条件排除上述等合力错误；若要主张建域或复用更快，要另有相同输入、相同精度的端到端数据。

**三维工程对照。** Wang 等的 AES 双悬臂梁使用非匹配网格，上下梁分别为 $20\times6\times4$ 与 $13\times8\times3$ 个八节点单元。原文给出有限元流程及与 FEBio 的比较。对项目最有意义的量是同一变形位置、同一侧接触界面 $\Gamma$ 和同一牵引场 $t$ 的 $F=\int_\Gamma t\,dA$、$M_o=\int_\Gamma(x-o)\times t\,dA$。本文尚未核实可还原该积分的逐点牵引、变形坐标和权重。论文中的应力图可说明工况。给定常压力的几何求积与未知非均匀牵引的求解应分别评估。[Wang 等，AES 2025](https://doi.org/10.1016/j.advengsoft.2024.103798)

旋转阀可作为开度查询的应用图。Jia 等图 4 给出阀芯转至 $\pi/4$ 时约 40 mm² 的流通面积。表 1 的 $\alpha_1=42.2615^\circ,\ \alpha_2=45^\circ$ 代入式 (3)，其所印分支上限为 $43.63075^\circ$，小于起点 $45^\circ$。选用这一案例时可以引用开口面积的峰值和位置；分支公式需先校正才能作为精确斜率参照，流通面积也缺少转化为接触载荷所需的压力模型。[Jia 等，表 1、图 4 与式 (3)](https://mechanika.ktu.lt/index.php/Mech/article/download/30161/15183)

## 四个候选创新分别获得多少支持？

后续推导补上了表中三项待答问题。三孔支架给出查询次数与直边段数的下界，平面重合片给出全方向判据，Singh 的公开四行星数据提供同口径载荷对照。下表记录各算例本身支持的范围。[完整证明与四行星对照](contribution-proofs.md)

| 候选 | 发表的算法起点 | 复杂算例能支撑的结果 | 尚需的证据 |
| --- | --- | --- | --- |
| 按输出决定是否复用历史窗口 | Elandt 等按当前姿态裁剪等压面并积分 | 支架两窗口合力严格相等而力矩不同，说明验收条件要区分输出 | 历史窗口在实际装配上的覆盖证明、命中率与同精度总成本。[Elandt 等，算法 1](https://doi.org/10.1109/IROS40897.2019.8968548) |
| 用带方向与归属的边求均压载荷 | Gunderman 等对已给定有理边界进行高阶积分，Feng 在三角网格交线上累加力与矩 | 孔环给出一阶矩的解析校验；20 段支架和 128 段双螺杆提供两个公开规模 | 针对两个实体，从求交、边归属到积分的同口径总成本与误差界。[Gunderman 等](https://doi.org/10.1016/j.cad.2020.102944) · [Feng](https://doi.org/10.1016/j.cma.2020.113493) |
| 对指定刚体运动返回重叠量的两侧变化率 | Wang 等对随机纤维交长求导，Galerne 给出纯平移的单侧解析结果 | 九格轮廓给出平移信息的精确误差下界；棱台给出三维倾转的解析真值和同姿态零响应 | 更一般的曲面接触是否满足定理条件，以及求解器调用两侧结果后的收益。[Wang 等](https://link.springer.com/article/10.1007/s00466-026-02822-6) · [Galerne，定理 13](https://doi.org/10.5566/ias.v30.p39-51) |
| 在刚度和间隙公差下计算可达载荷极值 | Pedrero 等对给定齿刚度、间隙和总力求载荷分配 | 该模型提供多齿接触方程。独立区间、共同趋近量及固定力臂下，可由固定趋近量的载荷上下界和分段线性扫描得到极值及实现参数 | 支架与棱台均无齿刚度数据。若采用行星齿轮，须有同一工况的公差输入和相同层级的载荷结果；优先作为另一条工程论文主线。[Pedrero 等，2024](https://doi.org/10.1016/j.mechmachtheory.2024.105800) · [区间推导](architecture-and-algorithms.md) |

**English manuscript text.** The two nine-cell shapes of Benassi et al. have identical overlap areas under every translation of a shape against its own copy. Rotating the copy about its area centroid at coincidence gives right-hand overlap-area derivatives of $-9$ and $-193/18$ square cell widths per radian. Any predictor whose only input is the translation covariogram therefore incurs an absolute error of at least $31/36$ on one of the two shapes. [Published geometry](https://doi.org/10.1112/S0025579310000549)

For the three-hole bracket, filling either of two equal-radius holes adds the same normal force under uniform pressure. The added moments differ by $(3,-2,0)\,p\pi/16$ in the published coordinate system. Agreement between the two force estimates therefore leaves a known discrepancy in the bending moment. [Bracket geometry](https://github.com/davidgunderman/QuaHOG/blob/90e52409cfd497813d037d5fc0bc36f5669ab436/TESTS/Produce_Test_Objects/l_bracket.spline)
