# 有限平底从动件下的承载弧识别和逐弧峰值

论文对照复核。Dhande 与 Rajaram 的表 2 已经计算这组等宽凸轮的解析位移；51 个姿态均为一致性验证。有限工作面上相切与重合的保证另见下文。[论文对照总表](../README.md)

给定一个静态姿态，有限采样可以给出若干受压点；当接触区窄于采样间距时，同一查询可能返回零或低估侵入峰值。本方法在有限宽平底工作面上给出**每一条严格受压弧、弧内见证参数，以及逐弧法向压入上确界的包围区间**。接触轮廓来自输入几何。曲线求交和根隔离均已有成熟方法。Sederberg 和 Nishita 研究了 Bézier 裁剪，Xiao 等研究了直线与曲线或曲面的全交点，Dhande 和 Rajaram 给出了等宽凸轮族的解析位移。本项目研究有限工作面、承载连通性和力误差界的联合计算。[曲线裁剪](https://doi.org/10.1016/0010-4485(90)90039-F) · [直线与曲线求交](https://arxiv.org/abs/1902.01814) · [等宽凸轮原文](https://citeseerx.ist.psu.edu/document?doi=e8e3c38ff1d1e409f44a58886669295db63b14a9&repid=rep1&type=pdf)

## 输入契约与结果

输入是首尾顺序连接的有限段有理平面 Bézier 轮廓，控制点和权重为精确有理数，各权重严格为正。各相邻端点必须相等。每个半平面由有理数 $(n_x,n_y,h)$ 定义，内部取 $n\cdot x-h>0$。第一个半平面给出压入方向；其余半平面限定平底工作面的投影。若第一个法向为单位向量，第一残差就是长度。输出为**轮廓参数圆**上的连通区；对简单闭合物理截面对应其受压轮廓弧。正厚度的共同轴向覆盖且横截面沿轴不变时，可用于平行挤出体的工作面。侧壁碰撞、运动区间内的首次接触、三维齿轮间的全部实体交集另有几何条件。

## 完备性、峰值和终止性

1. 写一段轮廓为 $C=P/W$，$W>0$。第 $j$ 个半平面不等式的符号完全等于有理系数多项式 $G_j=n_j\cdot P-h_jW$ 的符号。若某一约束整段恒零或非正，该段内部没有严格受压点。Bernstein 系数全非负且至少一个为正时，段内严格为正，端点单独处理。
2. 取其余可能变号的 $G_j$，与非零的导数分子 $G_0'W-G_0W'$ 相乘并取平方自由部分。用精确有理多项式实根隔离获得 $(0,1)$ 内所有不同实根的互不相交区间，每个区间恰含一根。端点直接判定。重复根仍保留其位置，共根只出现一次。相邻根之间取有理数见证，所有约束符号恒定，一个判定足以决定整格。只在共有端点满足所有严格不等式时拼接相邻正格，同样处理参数环的接缝。因此只接触平面而深度为零的点、零区间和偶重根都得到与严格不等式一致的处理。
3. 每个正格的内部均无尚未划分的驻点，或者压入量整段为常数。因此其上确界由该格两端的单侧极限给出，开放的有限板边界也适用。精确 de Casteljau 限制到每个根区间；受限的有理 Bézier 标量仍为控制点比值的凸组合。其最小、最大控制比值便包围端点处压入量。不断缩小隔离区间直到这些包围的宽度满足输入预算。区间两端分别取最大再按连通区合并，得到逐弧上确界包围，乘以非负线性罚刚度即给出该峰值力律的力界。对固定有限次数、正权和正容差，非零多项式有有限个互异实根，彼此有正间距；有理函数在闭区间连续，细分区间的控制比值收敛。故上述过程在精确算术下终止。根分离度与数值位长会影响成本。

## 独立验证

- **偏心凸轮。** 用原 STEP 中圆柱半径 105 mm、偏心 24 mm 和宽 344 mm 的平底面建立四段精确有理圆弧。使用原有六个 STEP 核验姿态，另从冻结 CAD 的 32,001 帧响应中从第 137 步起每隔 509 步取一帧，共 63 帧。姿态以记录的半角正切构造精确有理旋转。独立解析支撑高度为 $105+24\sin\theta$ mm，整个轮廓落在从动件宽度内。69 个姿态中的 33 个有载、36 个无载，全部分类一致，69 个力区间全部包围对应的精确解析值。六个原姿态上的解析力与独立 STEP 积分最大差为 $7.69\times10^{-14}$ N。采用相同 69 姿态、相同输入及各自冻结的查询程序时，网格错判一帧负载状态，最大法向力误差 0.2673 N；预编译 CAD 负载状态全部一致，最大力误差 4.4723 N。这里比较的是逐姿态力，凸轮的一般动态摩擦和侧壁受力未进入试验。[姿态及轨迹指纹](poses.json) · [精确区间、见证和解析结果](results.json) · [网格原始记录](mesh.json) · [CAD 原始记录](cad.json)
- **非圆等宽凸轮。** 从 Dhande 和 Rajaram 的 Type I 参数族选取 $a,b,c,d=(5,4,3,2)$ mm，使六段圆弧可由有理控制点精确表示。按 7° 的增量从 3° 至 353° 取 51 个姿态，固定工作面高度 3.5 mm。独立使用原文表 2 的分段运动学公式，32 个有载和 19 个无载姿态均与计算相符，逐帧包围解析峰值。这是该公开参数族上的单独设置。[对应角度、解析值与包围](results.json)
- **窄区、重根和有限板边。** 构造已知严格正区宽度为 $2^{-38}$ 的多项式曲线，峰值为 $2^{-78}$。每段均匀取 16、96、384 和 4,096 个子区间时，所有节点均漏掉该正弧；证书识别一个连通区且包围精确峰值。将两根合并成相切点时没有正弧；将相切点两侧翻转为正深度时得到两个被零点隔开的受压区。半径 5 的圆受限于 $3<x<4, y>0$ 时，峰值上确界精确为 4，整圆支撑给出的 5 超出了有效工作面。另检查共线段和全圆周连通情形。[解析构造与断言](../../../../benchmarks/aes/check_profile_contacts.py)

## English description of the measured result

For an extruded rational profile against a flat follower with a finite working footprint, we compute every strictly loaded profile arc and enclose its supremal penetration. Joint isolation of footprint crossings and depth stationary points handles tangencies, coincident boundaries, and the periodic seam. The resulting force enclosures contained independent analytical values at all 69 eccentric-cam poses and the depth enclosures matched all 51 configurations of a noncircular constant-breadth cam. At the same eccentric-cam poses, the archived mesh and compiled-CAD controls exhibited maximum normal-force errors of 0.267 and 4.472 N, respectively. The certificate concerns the supplied profile and fixed pose.

## 复现

Python 3 和 SymPy 1.14 实现精确算术，输出的有理端点以分数字符串保留。通用入口读取包含 `profile`（逐段控制点 $(x,y,w)$）、`planes` 和 `target_width` 的 JSON。CLI 将十进制文本按精确有理数读入。回放程序另记录了从双精度姿态构造的精确旋转。Python 符号计算用作离线审计，本轮没有测量以它替换生产求解器后的实时性能。

~~~powershell
python benchmarks/aes/profile_contact_certificate.py input-profile.json build/profile-arcs.json
$f = 'results/aes/contact-research/profile'
python benchmarks/aes/check_profile_contacts.py check "$f/poses.json" build/profile-check.json
python benchmarks/aes/check_profile_contacts.py cad-compiled "$f/poses.json" build/cam-cad.json --exe $cad --assets $camParts
python benchmarks/aes/check_profile_contacts.py mesh-obb "$f/poses.json" build/cam-mesh.json --exe $mesh --assets $camMeshes
~~~
