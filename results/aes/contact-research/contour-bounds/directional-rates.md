# 共面接触在给定刚体运动下的左右体积变化率

两个端面刚好相接时，正向倾转可能让一侧进入接触，反向倾转则让另一侧进入。一次查询输入两实体的当前姿态、一个转动参考点和一组平移与角速度，输出重叠体积沿这条运动的左右导数。即使当前重叠体积为零，这两个导数也可能各自非零。这与前一项给定均匀面压后的力矩积分有区别。

## 论文基线与新增输出

- Wang、Xu 与 Xue 的式 (22) 对均匀随机纤维的内部相交长度求导，再平均得到接触体积梯度。Feng 的 2026 年模型由当前合力与合矩计算给定平移和自旋导致的体积变化率。可微时，这给出同一个线性函数。两个方案均未在下列共面算例上公布左右导数。下文还给纤维方法补上按运动方向区分两侧的规则，作为可以输出同一对结果的对照。[Wang 等，2026，式 (22) 与附录 A–B](https://link.springer.com/article/10.1007/s00466-026-02822-6) · [Feng，2026](https://link.springer.com/article/10.1007/s00466-026-02853-z)
- Galerne 定理 13 将同一集合与自身平移的重叠体积单侧导数联系到边界方向变差。López 与 Hernández 给出了平面多边形与半空间的裁剪算法。Gunderman 等已用 Green/Stokes 公式沿裁剪曲线算积分。本项将两个不同实体的同向与反向共享面区分开，计算给定平移与转动下各共享面的法向速度正负部分，并判断不同接触区的斜率跳变是否抵消。上述数学工具和半空间裁剪各有先例。[Galerne，2011，定理 13](https://doi.org/10.5566/ias.v30.p39-51) · [López 与 Hernández，2024](https://doi.org/10.1016/j.cpc.2024.109167) · [Gunderman 等，2021](https://www.sciencedirect.com/science/article/pii/S0010448521001044)

## 计算对象与证明

固定 \(A\)，让 \(B\) 沿光滑刚体路径运动，在 \(t=0\) 的速度场为 \(v(x)=u+\omega\times(x-o)\)。记 \(V(t)=|A\cap B(t)|\)，\(L=V'(0^-)\)，\(R=V'(0^+)\)，两侧均以同一个有符号参数 \(t\) 定义。设边界分片光滑，正面积共面区可以分为外法向相同的 \(S\) 和相反的 \(O\)，其余交线分段横截，有限长的接缝及顶点没有一阶体积贡献。设 \(B_i=\partial B\cap{\rm int}(A)\)，令 \(s=v\cdot n_B\)。则

\[
 m=\int_{B_i}s\,dA+\tfrac12\int_{S\cup O}s\,dA,\qquad
 J=\int_S|s|\,dA-\int_O|s|\,dA,\qquad
 (L,R)=(m+J/2,\ m-J/2).
\]

沿面内点的局部法向取坐标。不与另一个边界重合时，移动面扫过的有符号厚度为 \(t s+o(t)\)。同向共享面取两面内侧的交，向右只有退入产生损失，贡献 \(\min(0,s)\)。反向外接面向右只有进入产生增量，贡献 \(\max(0,s)\)。令运动反向再换回有符号参数，便得到左侧相反的选支。以局部扫过体积对面积积分得到上式。对有限分片和规则横截，可以先删去边缘宽 \(\epsilon\) 的邻域，取 \(t\to0\) 后再令 \(\epsilon\to0\)。有界刚体速度使该邻域的一阶剩余随其面积消失。若用单一系数 \(g\) 预测两侧，\(\max(|L-g|,|R-g|)\ge |J|/2\)，中点 \(m\) 取等。跳变可在不同面之间抵消。

**如何从 CAD 求数值。** 取布尔内核分割后两组母面的公共子面。完整交集实体的壳只包含同向共面边界；通过两组输入面的分割结果还能找到只接触、没有正体积的反向子面。在交集壳上刚体速度的总通量为零，因此独占面的有向通量差可给出同向面的中点贡献，反向面再加半个有符号通量。实现遇到共享曲面、母面归属不唯一或共享平面无法核实时返回未决。[子面归属及边界导出](../../../../benchmarks/aes/cap_twist_cad.py)

向平面法向绝对值最大的坐标分量投影，以 \(x,y\) 为投影面内坐标。雅可比可并入法向速度，得到仿射函数 \(h=a+bx+cy\)，使 \(|s|\,dA=|h|\,dx\,dy\)。若 \(b\ne0\)，则 \(\partial_x(h|h|/(2b))=|h|\)，Green 公式把目标化为沿所有边界的 \(\oint h|h|\,dy/(2b)\)。实现选用幅值较大的 \(b\) 或 \(c\)，并采用相应的线积分方向；两者皆零时直接取面积。孔洞按反向边界计入。在每个正权有理 Bézier 段上，\(h=H/W\)，零点是有理系数多项式 \(H\) 的零点。控制值同号时直接积分，否则用 FLINT 隔离零点，以有理端点截取所有待判区间。在符号已定的开区间计算有理积分，在窄根区间用被积函数绝对值的上界包围遗漏量，重根无需假设符号翻转。每个返回的跳变积分都检查球算术半径。证书覆盖导出的投影曲线及显式连接的微小端点间隙；曲面布尔求交本身有独立几何误差。[边界公式、根区间及积分](../../../../benchmarks/aes/cap_twist_integral.py) · [33 项精确或解析核验](tilt-controls.json)

## 单个梯度会丢掉多少

| 当前接触与运动 | 左导数 | 右导数 | 任意单个梯度的最小最坏误差 |
| --- | ---: | ---: | ---: |
| 两方盒端面刚好相接，偏心倾转并同时轴向平移 | −6.25 | +1.00 | 3.625 |
| 两处接触，一处同向共面、一处反向外接，纯轴移 | −1.00 | −1.00 | 0 |
| 上一行的同一几何，改为绕横轴倾转 | +0.25 | +12.75 | 6.25 |

倾转行的单位是 mm³/rad，纯轴移行是 mm²。第一行的投影矩形宽 2 mm、高 3.5 mm，法向速度 \(s=-(0.75+y)\)，\(y\in[-1.75,1.75]\)。对其正负部分直接做一维积分得到右侧 1 和左侧 −6.25。独立三维布尔体积在角步长 \(5\times10^{-5}\) rad 给出的斜率差为 −7.250000007 mm³/rad。混合接触的后两行表明，只给出一个全局“共面”标记不足以决定该运动是否需要两个导数。[端面对接](tilt-touching-boxes.json) · [混合接触轴移](tilt-mixed-axial.json) · [混合接触倾转](tilt-mixed-tilt.json)

在方盒对接算例上，纤维对照沿用论文的各向同性采样与隐式端点导数，并在两个端点事件重合时分别取正负法向速度。给定方向时，穿过面积元 \(dA\) 的起点体积为 \(\ell|u_z|dA\)，单次命中权重含 \(1/(\ell|u_z|)\)，二者相消后，两个估计量分别无偏估计目标正负部分。使用紧包围采样盒、解析面求交和 32 个独立种子。每次 10 万根纤维，两侧同时达到 1% 相对误差的次数为 0/32；每次 80 万根为 9/32，左右误差中位数分别为 0.817% 和 1.042%。CAD 方法在这个有理多边形上给出两个精确值。这里测量同一几何导数的精度。[对论文算法的方向性扩展](../../../../benchmarks/aes/cap_fiber_rates.py) · [各随机种子](tilt-fibers.json)

## 对首次接触刚度的含义

要把几何量换成载荷，需要指定储能函数 \(U(V)\)。有正重叠且 \(U\) 可微时，同一运动上的两侧能量导数分别为 \(U'(V)L\) 与 \(U'(V)R\)。取常见的二次形式 \(U(V)=\kappa V^2/2\)，在 \(V(0)=0\) 处一阶广义力为零。由于 \(V(t)=tL+o(t)\) 或 \(tR+o(t)\)，\(2U(V(t))/t^2\) 的左右极限分别为 \(\kappa L^2\) 和 \(\kappa R^2\)。这个量给出从静止接触状态沿指定运动的单侧二阶能量系数。上述方盒得到 \(39.0625\kappa\) 和 \(1.0000\kappa\)。独立三维布尔在 \(5\times10^{-5}\) rad 的体积给出 \(39.0625000842\kappa\) 和 \(1.00000000046\kappa\)。因此仅在这个明示的力律下，相同幅值的反向微动出现不同的起始储能，分别由两侧几何斜率决定。[有限转角的原始三维体积](tilt-touching-boxes.json)

## 齿轮的独立复算

两个一级齿轮姿态均以最大共面区的形心投影为转轴经过点，轴方向为 \((0.6,0.8,0)\)。独立计算从两件原始齿轮各自的完整端面开始。倾转后，每个固定高度上的移动截面可表示为仿射变换后的齿轮截面，再裁去移动端面以外的部分。在高度上分割移动端盖边缘层并做 Gauss 积分，取得有限角度时的实际体积。两件齿轮的 STEP 侧面控制网沿齿宽的横向漂移至多 \(3.24\times10^{-9}\) mm，各列权重不变。这给出了以直棱柱作独立控制的几何偏差尺度。[独立切片与控制网检查](../../../../benchmarks/aes/cap_prism_slices.py)

| 姿态 | CAD 斜率差 \(L-R\)，mm³/rad | 独立参照，mm³/rad | 相对差 |
| --- | ---: | ---: | ---: |
| 一级，6251 | 0.0011153690 | 0.0011153303 | 0.00347% |
| 一级留出，34981 | 0.0135736333 | 0.0135734644 | 0.00124% |
| 二级斜齿留出，2740 | 0.0458877120 | 0.0458876297 | 0.000179% |

前两行以每个曲段 128 条弦重建原始截面，最后两个角步长为 \(10^{-7}\) 和 \(2.5\times10^{-8}\) rad，用两级一阶外推消除割线的主误差项。两姿态均另测曲线分辨率与高度积分阶次。第三行的斜齿沿高度发生扭转，以两层原始端面各自独立求交、按速度零线裁剪并积分；它核验斜率差，尚未独立核验斜齿两侧导数的中点。原生三维 OCCT 布尔体积差分保留在记录中：一级齿轮在 \(5\times10^{-5}\) rad 给出 105.72 和 689.97 mm³/rad，显示此步长的直接体积相减失去可靠性。[开发姿态切片](slice-stage1-6251.json) · [留出姿态切片](slice-held-stage1-34981.json) · [斜齿原始端面的独立裁剪](ends-held-stage2-2740.json) · [原生三维差分示例](tilt-held-stage1-34981.json)

## 与已有定向裁剪程序的效率比较

复测 López 与 Hernández 算法的作者包 VOFTools 6.0。对同一条速度零线，用原生 Fortran inte2d 裁剪保留多边形的正侧，再由面积及一阶矩求绝对仿射通量；带孔与非凸轮廓使用带符号多边形分块。另一个 NumPy 对照在有向三角扇上向量化计算相同截断积分。给予两条折线路径事后选择细分级别的条件，并允许用相邻两级外推。每个端盖测四个运动，目标绝对误差 \(10^{-8}\)，从相同给定端盖出发。下表单位为毫秒，表示各输入查询中位数之和。折线对照计入所选一级或两级的查询时间，提前采样与分块耗时另存。CAD 列包含曲线解码及误差包围计算。[2024 年论文](https://doi.org/10.1016/j.cpc.2024.109167) · [作者 2026 年软件](https://pypi.org/project/voftools/6.0/) · [对照程序](../../../../benchmarks/aes/cap_polytope_control.py)

| 已准备的端盖 | 查询数 | 有界 CAD 积分 | VOFTools，允许外推 | 向量化折线，允许外推 |
| --- | ---: | ---: | ---: | ---: |
| 带孔圆环两端 | 8 | 80.61 | 180.60 | 49.24 |
| 一级留出姿态 | 16 | 86.02 | 29.59 | 20.58 |
| 二级斜齿留出姿态 | 12 | 64.47 | 27.63 | 15.86 |

给定折线后，在两个留出齿轮姿态上，现有裁剪方法更快。在圆环上只有加入外推的折线结果达标。六组输入的 64 个面与运动组合均有达标的折线或外推结果。对折线方案，精度通过事后真值比较确定；CAD 路线返回给定原曲线上的误差界。未知软硬材料参数、姿态误差、物理接触力及完整时间步的运行速度都需要额外证据。[圆环](vof-annulus.json) · [一级留出](vof-held-stage1-34981.json) · [二级留出](vof-held-stage2-2740.json)

## English manuscript wording

We compute both one-sided rates of overlap-volume change for a prescribed rigid motion at planar boundary coincidence. Shared patches with aligned outward normals and patches that touch from opposite sides enter the slope jump with opposite signs. This distinction lets two contacts cancel under axial translation and produce different one-sided rates under tilt. For offset boxes at first contact, the exact rates were −6.25 and +1.00 mm³/rad. Every single linear wrench therefore incurs an error of at least 3.625 mm³/rad in one direction. On two spur-gear poses, independently extrapolated slice volumes agreed with the predicted slope jumps to within 0.0035%. The error enclosures concern integrals over the supplied cap curves. Prepared polygon clipping was faster on the tested gear caps.

## 复现

使用 Python 3.12、python-flint 0.8.0、cadquery-ocp 7.8.1.1.post1、NumPy 2.1.2、Shapely 2.1.2、VOFTools 6.0。从仓库根目录运行。

~~~powershell
$r='results/aes/contact-research/contour-bounds'
$env:OPENBLAS_NUM_THREADS='1'
python benchmarks/aes/cap_twist_controls.py "$r/tilt-controls.json"
python benchmarks/aes/cap_fiber_rates.py "$r/tilt-fibers.json"
foreach ($n in 'annulus','offset-boxes','touching-boxes','mixed-axial','mixed-tilt','stage1-6251','held-stage1-34981','held-stage2-2740') {
  python benchmarks/aes/cap_twist_comparison.py "$r/tilt-$n.json" $n
}
foreach ($n in 'annulus','offset-boxes','touching-boxes','stage1-6251','held-stage1-34981','held-stage2-2740') {
  python benchmarks/aes/cap_polytope_control.py "$r/tilt-$n.json" "$r/vof-$n.json"
}
foreach ($n in 'stage1-6251','held-stage1-34981') {
  python benchmarks/aes/cap_prism_slices.py "$r/tilt-$n.json" "$r/slice-$n.json"
}
python benchmarks/aes/cap_prism_slices.py "$r/tilt-held-stage2-2740.json" "$r/ends-held-stage2-2740.json" --end-faces
~~~
