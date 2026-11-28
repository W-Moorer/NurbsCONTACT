# 相同误差要求下的边界积分

现已补测 12 个球、板和滚道相交姿态、7 个减速器姿态，并以 Feng 的折线积分和 2026 年的纤维蒙特卡洛算法作直接的精度对照。完整查询和同精度结论见[STEP 交线的压力几何量](section-chain.md)。本页保留首次试验及其输入范围。

给定相同的有向曲线、参考点和边重数，所有方法都输出面积向量 \(A\) 的三个分量和压力几何矩 \(M_o\) 的三个分量。各分量严格区间的绝对半径分别不得超过 \(10^{-7}\) mm²、\(10^{-6}\) mm³。对照实际调用 Johansson 论文的公开 Arb 数值积分内核。拓扑消边、六分量几何公式、输入解码由项目提供。比较从给定边界开始，到返回积分结束。[Johansson，2018，第 2 节](https://arxiv.org/pdf/1802.07942) · [FLINT 积分 API](https://flintlib.org/doc/acb_calc.html) · [程序](../../../../benchmarks/aes/paper_quadrature_comparison.py)

## 对照与算法

- **逐段 Arb** 对每个非零分量分别做球算术积分，根据各项预算收紧内核请求，并检查累加后的严格半径。
- **逐段解析混合** 对常分母采用精确有理多项式原函数，变分母仍调用同一 Arb。多项式线积分已有解析算法，Antolin 与 Hirschler 在 Bernstein 基中给出系数求和公式。这里在 FLINT 的幂基实现同一解析运算。它是控制多项式快路径的对照，本次计时未调用两位作者的完整 IGA 求解器。[Antolin 与 Hirschler，2022，附录 A.1 式 (63)](https://doi.org/10.1007/s00366-022-01644-3)
- **统一参数后归并** 将每段正权多项式的系数变为 \(w_i'=w_i(w_0/w_1)^i/w_0\)，控制点不变。由 Bernstein 基的二项式表达式可知，新曲线是原曲线与 \(\phi(t)=\alpha t/(1-t+\alpha t)\) 的复合，其中 \(\alpha=w_0/w_1>0\)。\(\phi\) 保持两个端点、取向及曲线轨迹，因此有向线积分相等。现在每段参数域均为 \([0,1]\)；对同一分量、完全相等的分母系数逐项相加，再调用一次严格积分。空间位置不同的边可以共享同一参数分母，合并依据是积分线性。常分母直接用原函数。参数变换本身已有先例，所测的是它对本任务的积分调用数和实际时间的作用。[Ramanantoanina 与 Hormann 等的有理 Bézier 权重变换讨论](https://www.inf.usi.ch/hormann/papers/Ramanantoanina.2021.NSC.pdf)
- 两个单机制对照分别只统一参数、只按现有分母归并。原仓库的精确 Bernstein 实现作为第七组，额外传播了归一化方向与力臂的界；其绝对耗时包含 Python Fraction 运算。七组的逐轮时间、调用数和各分量有理端点均已归档。[原始数据](paper-baseline.json)

## 结果

单位为毫秒。每个输入预热一次，七个方法按循环顺序各测七次。齿面一行是九个区域各自中位时间之和，其余各行是单个输入的中位时间。计时包括精确输入转换、构造分量、归并和积分，不含文件读取和独立核验。一个场景内的七轮重复反映计时波动，场景数仍按几何输入计算。

| 输入 | 逐段 Arb | 逐段解析混合 | 只统一参数并逐段混合 | 统一参数后归并 | 归档 Bernstein |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 个减速器姿态，9 个齿面区 | 290.895 | 126.022 | 123.037 | 123.004 | 5,019.071 |
| 合成圆盘，共同权重 | 26.518 | 27.716 | 24.687 | 8.981 | 3,090.801 |
| 同一圆盘，四段采用不同参数化 | 74.850 | 70.542 | 27.006 | 8.673 | 6,397.150 |
| STEP 圆环实体上端面，含孔 | 169.974 | 158.609 | 66.791 | 23.417 | 50,077.986 |

全部 12 个输入的七种方法均达到半径要求。九个齿面区消边后共 163 段，全部是多项式。候选相对已有解析混合累计仅节省 3.018 ms（2.4%）；两种方法的 Arb 调用数均为零。真实 STEP 圆环内外径边界共六段变权有理曲线。在这个端面，169.974/23.417 = **7.26 倍**，逐段 Arb 的 31 次调用减至 7 次；与已经统一参数的逐段混合相比为 **2.85 倍**。圆环是零件端面计量试验，尚无多件变权接触区留出样本可估计一般加速。没有测量布尔相交、动态载荷、整机耗时或下游误差的变化。

九个齿面的精确有理真值逐分量位于输出区间内。合成圆盘使用平移单位圆的解析结果 \((0,0,\pi,2\pi,-\pi,0)\) 核查。STEP 圆环以单独 320 位逐段积分核查其导出曲线，并以源文件中 10 和 8 mm 的半径及轴线检查理想端面值 \((0,0,36\pi,72\pi,-36\pi,0)\)。对后者，面积分量差小于 \(10^{-14}\) mm²，矩分量差小于 \(2.1\times10^{-13}\) mm³。CAD 导出的二进制控制点与理想圆在此处单独比较。[STEP 输入](../../../contact_validation/insertion/models/ring.step) · [控制点和源文件指纹](fixtures/insertion-ring.json)

## 复现

使用 Python 3.12、python-flint 0.8.0 与 FLINT 3.3.1。以下命令从仓库根目录执行，依赖保存在构建目录。对圆环，归档方法单次约 50 s，完整复跑需数分钟。

~~~powershell
python -m pip install --target build/contact-research/paper-baselines/python python-flint==0.8.0
$env:PYTHONPATH=(Resolve-Path build/contact-research/paper-baselines/python).Path
python benchmarks/aes/paper_quadrature_comparison.py results/aes/contact-research/contour-bounds/paper-baseline.json
~~~

若需复核 STEP 提取，用 OCP 7.8.1.1 在仓库根目录执行下行。它重新选择最高的平面端面，提取内外环并逐项核对控制点与源文件指纹。

~~~powershell
python -c "import sys,json; from pathlib import Path; sys.path.insert(0,'benchmarks/aes'); from export_pressure_contours import annular_end_face; assert annular_end_face(Path('results/contact_validation/insertion/models/ring.step')) == json.loads(Path('results/aes/contact-research/contour-bounds/fixtures/insertion-ring.json').read_bytes())"
~~~

## English description of the measured result

On the annular end face of a STEP part, reparameterizing rational boundary spans and combining equal-denominator integrands reduced the median time for six certified geometric moments from 169.97 to 23.42 ms. A per-span control using the same reparameterization required 66.79 ms. All nine reducer contact regions had polynomial boundaries. On those regions, the summed median time was 123.00 ms with the proposed implementation and 126.02 ms with direct polynomial integration.
