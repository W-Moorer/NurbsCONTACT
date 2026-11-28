# 给定有向接触边界的压力几何证书

现已补测 12 个球、板和滚道相交姿态、7 个减速器姿态，并以 Feng 的折线积分和 2026 年的纤维蒙特卡洛算法作直接的精度对照。完整查询和同精度结论见[STEP 交线的压力几何量](section-chain.md)。本页保留首次试验及其输入范围。

论文对照复核。解析多项式积分与严格积分误差界在既有论文中均有先例。各算法在相同绝对半径下的实测、适用曲线和计算代价见[配对试验](paper-comparison.md)。

已有 STEP 后端对重叠实体逐面访问有向边，用自适应 Gauss–Kronrod 对面积向量和压力矩的六个分量分别积分。数值结果用于确定法向和压力力臂。Stokes 降维及裁剪几何上的精确多项式求积均有先例。本实验研究同一力律下的可验证输出：合并带符号的边，直接计算多项式段，给变权有理段返回严格区间，并在方向无法归一化时显式返回未决。[原实现](../../../../src/cad_solid_contact.cpp) · [Gunderman、Weiss 和 Evans](https://arxiv.org/abs/2101.06497) · [曲面实体多项式积分](https://www.sciencedirect.com/science/article/abs/pii/S0167839620301011)

## 可计算对象与证明

输入为相对于同一参考点 \(o\) 的分片有向边界、各边在各面的正负关联和正权有理 Bézier 控制点。坐标、权重和参考点以给定二进制浮点数所代表的精确有理数解释。对具有闭合边界链的定向分片光滑面片，令 \(r=x-o\)，两次 Stokes 公式给出

\[
A=\int_S n\,dS=\tfrac12\oint_{\partial S} r\times dr,\qquad
M_o=\int_S r\times n\,dS=-\tfrac12\oint_{\partial S}\|r\|^2\,dr.
\]

分别对任意常矢量 \(e\) 取点积即可验证。向量场 \((e\times r)/2\) 的旋度是 \(e\)，向量场 \(-\|r\|^2 e/2\) 的旋度是 \(e\times r\)。在两物体各自拥有的面上沿用基线的正负号；同一拓扑边的线积分只乘其带符号总重数。反向公共边正好抵消，重数为二的边仍保留二倍贡献。此步只按已共享的拓扑身份合并。给定曲线存在接缝间隙时，计算仍严格包围其形式边链积分，面片的物理解释另需闭合与几何误差条件。

令 \(r=P/W\)。对控制点减去参考点后取齐次坐标，\(P\) 的三个分量和 \(W\) 均为 Bernstein 多项式。面积与矩的有理被积函数（略去公共系数 1/2）分别为

\[
\frac{P\times P'}{W^2}, \qquad
\frac{\|P\|^2(PW'-P'W)}{W^4}.
\]

正控制权保证 \(W^2,W^4\) 的 Bernstein 系数为正。用 Bernstein 乘积和升阶公式形成每个分量的 \(N/D\)。常权时 \(D\) 为常数；基函数在单位区间上的积分均为 \(1/(m+1)\)，因此分子系数的平均除以 \(D\) 就是精确积分。

对于变权，令 \(q\) 为通过两端点和中点的二次插值，\(R=N-Dq\)。记 \(d_-,d_+\) 为分母系数的最小、最大值，\(s=(1/d_-+1/d_+)/2\)。若横线表示 Bernstein 系数的平均，则

\[
\left|\int_0^1 N/D\,dt-\left(\bar q+s\bar R\right)\right|
\le \tfrac12(1/d_- - 1/d_+)\,\overline{|R_i|}.
\]

因为 \(1/D\) 始终在两个倒数之间，且非负 Bernstein 基函数给出 \(\int |R|\le\overline{|R_i|}\)。未达误差预算时用精确 de Casteljau 二分；两子区间分别乘以半区间长度后求和。达到深度上限仍返回有效区间，实际宽度决定能否使用。对正、负重数分别按区间算术相加。合并前为每段按重数分配绝对误差，使达到局部预算时总误差半宽满足给定预算。

令 \(L^2=\sum_j {\rm dist}(0,A_j)^2\)，\(U^2=\sum_j \max(|A_j^-|,|A_j^+|)^2\)，\(A_j\) 是面积分量区间。平方根以整数开方作有向外包。若可证明 \(L>0\)，逐分量除以 \([L,U]\) 给出 \(A/\|A\|\) 和 \(M_o/\|A\|\) 的严格包围。否则返回未决。算法在整数分数上计算，输出 JSON 的二进制浮点端点向外舍入。法向无量纲，此处力臂以 mm 表示。

## 独立验证与实测

- 用双线性曲面 \(x(u,v)=(u,v,2uv)\) 的二维直接积分验证六个分量，得到 \((-1,-1,1,7/6,-7/6,0)\)，各分量区间均为单点。
- 用四段变权有理二次曲线表示平移单位圆。解析积分依赖 \(\pi\)，独立地用 Machin 恒等式和交错级数余项包围。六个报告区间均包含相应解析值，实际最大半宽为 \(3.44\times10^{-7}\)，预设预算为 \(10^{-6}\)。为边链加入反向副本后，面积和矩精确为零，归一化返回未决。
- 对减速器一级第 6251 步、二级第 16 和 43751 步，从真实 STEP 布尔交集的九个承载区导出边链。合并前按面访问曲线段 287 次，合并后计算 163 段，减少 43.2%。这些有效段全为常权，九个区域的六个未归一化积分均精确求得。以另一个 OCCT 构建直接在原 STEP 上运行已有逐面算法，匹配区中心后，法向矢量最大差为 \(4.56\times10^{-10}\)，力臂最大差为 \(1.45\times10^{-7}\) mm。这些差值是两个几何及积分流程的数值对照。[结果及各区外包](results.json) · [原始曲线及 STEP 对照](fixtures)

本结果对已交付曲线的积分提供保证。端点识别、STEP 布尔求交、曲线转 Bézier 与重叠域质心来自数值几何软件。真实实体的拓扑完备性、侵入弦深和整步净力仍各有误差来源。43.2% 衡量曲线段工作量；此实验没有测量生产闭环的提速。

## English description of the measured result

We accumulate the signed incidence of each trimming edge before bounding the pressure-area vector and its first moment. Constant-weight Bézier spans admit exact rational integration. For positive, variable weights, a Bernstein residual bounds the error of each scalar integral and yields enclosures for the resultant direction and pressure arm whenever the vector area is bounded away from zero. Across nine reducer contact regions, signed-edge accumulation reduced the number of span evaluations from 287 to 163. The certificate applies to the supplied boundary representation.

## 复现

从项目根目录执行。fixtures 中保存三个实际曲线输入和匹配的原始 STEP 程序输出。纯 Python 精确积分和解析核验可以直接重跑。重新导出需要 OCP（本次为 7.8.1.1）、原 STEP 零件以及对应的姿态文件；独立参照是仓库 STEP 7.9.3 程序以 --refined-pressure-patches 运行的结果，输入位姿和程序指纹随记录保存。

~~~powershell
python benchmarks/aes/pressure_contour_bounds.py results/aes/contact-research/contour-bounds/fixtures/stage2-16.json build/stage2-certified.json
python benchmarks/aes/check_pressure_contours.py results/aes/contact-research/contour-bounds/fixtures build/pressure-contour-check.json
python benchmarks/aes/export_pressure_contours.py results/aes/cpu-bezier/boundary/poses.json $solids 2 16 build/stage2-16.json
~~~
