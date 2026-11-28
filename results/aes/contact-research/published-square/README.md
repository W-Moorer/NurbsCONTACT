# 已发表算例复算：同一姿态能否只返回一个梯度？

Wang、Xu 和 Xue 的图 9 给出两个单位正方形相向平移时的重叠面积及其导数。本文把图中的几何和路径原样用于分析候选创新③。完全重合时，项目的 CAD 积分原型返回左导数 **+4**、右导数 **−4**。给两个方向返回同一个斜率时，最小可能的最坏绝对误差为 **4**。误差单位是重叠面积对原文位移参数 $\theta$ 的变化率。[Wang 等，2026，图 9](https://doi.org/10.1007/s00466-026-02822-6)

![Published derivative markers, the CAD results, and the unavoidable error of a single slope](square-rates.png)

| 原文路径参数 $\theta$ | 重叠面积 | 原文 FMC 标记，约 | 本项目 CAD 左导数 | 本项目 CAD 右导数 | 最优单斜率的最坏误差 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 0.25 | +1.9 | +2 | +2 | 0 |
| 0.50 | 1.00 | 图中未见该位置的蓝点 | +4 | −4 | 4 |
| 0.75 | 0.25 | −1.9 | −2 | −2 | 0 |

**数据与算法。** 从期刊图 9(c) 的蓝色数据标记读取 20 个 FMC 近似值，以横轴 0、1 和纵轴 0、4 的网格线定标。CSV 中的 FMC 值保留一位小数，中心位置留空。另外对图示路径的 21 个等距位置，分别按移动边的法向通量与解析面积公式求左右导数，两路有理数计算逐项相等。三个表列姿态还调用仓库已有的 CAD 面分类和单侧积分程序。程序将正方形沿垂直方向延伸一个固定单位高度，面内平移时，体积恒等于原图面积乘以 1，两侧导数同样相等。三个参数可以用二进制浮点精确表示，实际返回的六个导数区间均为单点。这次 CAD 路径使用完整布尔分割。[期刊原图](https://media.springernature.com/full/springer-static/image/art%3A10.1007%2Fs00466-026-02822-6/MediaObjects/466_2026_2822_Fig9_HTML.png) · [21 行结果](rates.csv) · [复算程序](../../../../benchmarks/aes/published_square_rates.py)

## 沿发表路径为什么得到 4？

左右导数都相对于同一个递增的 $\theta$ 定义。从重合姿态向任一侧移动，重叠面积均下降。

每个正方形的中心沿两轴各移动 $\theta$，方向相反，相对位移速度为 $(2,2)$ 或其相反数。每轴的重叠宽度是 $[1-|2\theta-1|]_+$，面积为宽度平方。在 $0<\theta<1/2$ 一侧，面积斜率为 $8\theta$；在 $1/2<\theta<1$ 一侧，为 $8(\theta-1)$。完全重合时两侧极限为 $+4,-4$。单斜率 $g$ 的最坏误差是 $\max(|4-g|,|-4-g|)=4+|g|$，故 $g=0$ 最优。若直接沿用左侧斜率预测右侧，绝对误差为 8。这个数值对照衡量输出一个斜率所丢掉的信息。图 9 已画出了导数跳变，图上没有作者算法在尖点的配对误差或计时。[原文第 2.4 节及图 9](https://doi.org/10.1007/s00466-026-02822-6)

## 从同一几何还能推出什么？

沿图 9 的路径得到的 4 与参数速度有关。若想让一个线性预测器服务于**任意平面刚体微动**，需先给平移和转动统一尺度。两正方形完全重合，取公共中心为旋转中心、边长为特征长度，使相对速度满足 $p^2+q^2+\omega^2=1$。此处 $p,q$ 是两轴平移速度，$\omega$ 是按边长换算后的转动分量。两侧导数为 $+D,-D$，其中分别累加两对相对边的法向速度可得

$$
D=\int_{-1/2}^{1/2}|p-\omega y|\,dy
+\int_{-1/2}^{1/2}|q+\omega x|\,dx .
$$

每条边长为 1，边坐标的二阶矩为 $1/12$。用 Cauchy–Schwarz 不等式，

$$
D\leq\sqrt{p^2+\omega^2/12}+\sqrt{q^2+\omega^2/12}
\leq\sqrt{2(p^2+q^2+\omega^2/6)}\leq\sqrt 2 .
$$

把论文的相对速度 $(2,2,0)$ 归一化后，得到 $(1/\sqrt 2,1/\sqrt 2,0)$，它恰好达到上界。任一线性预测器在这个方向上的最坏误差至少为 $\sqrt 2$，处处返回零则在所有单位方向上均不超过该值。因此**在上述归一化下，所有平面刚体微动共用一个线性化的最小最坏误差恰为 $\sqrt 2$**。程序通过有理运算核对了该上下界的平方均为 2。这是本文依据发表几何所作的推导，原文展示的运动是平移；旋转方向的上界来自不等式。

## 四项候选贡献的判断

| 候选贡献 | 这次复算给出的判断 |
| --- | --- |
| 查询架构 | 求解器可以用本文数字检验其接口是否能在一个姿态表达两个方向值。本次未测量缓存命中率、漏区或历史重放。 |
| 带归属的边界积分 | 二维边通量通过全部 21 个参考位置。三个 CAD 姿态走的是完整布尔分割，因此本例没有给出跳过装配的速度或压力矩证据。 |
| 单侧导数与线性化误差 | 对公开几何同时给出了两侧结果、沿原路径的不可避免误差，以及归一化后所有平面方向的精确最坏界。原文已经展示跳变。本例支持计算这些量的能力，尚无本方法与 FMC 在尖点上返回同一对量的实测精度比较。 |
| 公差下的载荷极值 | 图 9 没有刚度区间、间隙公差或总载荷，因而不为载荷极值算法的结果与效率提供依据。 |

**English manuscript text.** At full coincidence in the translating-square benchmark of Wang et al., the left and right overlap-area rates are +4 and −4 with respect to the published displacement parameter. The CAD integration routine recovered both limits. Any single slope used for both sides incurs an absolute error of at least 4 on one side. For unit planar rigid motions about the common center, with angular velocity scaled by the side length, the exact minimax error is $\sqrt{2}$, attained by the normalized translation in the published benchmark. [Wang et al., Fig. 9](https://doi.org/10.1007/s00466-026-02822-6)

## 复算

将上述期刊原图的完整 PNG 保存在本地；程序按原图的 SHA-256 校验读图标定。使用现有 CAD 原型的 OCP、python-flint，以及 SciPy、NumPy、Pillow、Matplotlib。从仓库根目录运行下列命令，第二个参数是生成 CSV 和 PNG 的目录。

~~~powershell
$env:PYTHONPATH = 'build/contact-research/paper-baselines/python'
python benchmarks/aes/published_square_rates.py build/contact-research/paper-baselines/wang-2026/Fig9.png results/aes/contact-research/published-square
~~~
