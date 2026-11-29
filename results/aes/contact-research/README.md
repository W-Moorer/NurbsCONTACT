# 论文算法对照与创新点复核

[原生后端如何使用 STEP 和有理 NURBS](public-contact/native-cad-support/README.md)给出了本项目 C++ 求解器的完整轨迹对照。公开动力学算例使用解析 CAD 表面。四个不对称球形支脚单独验证有理 NURBS 曲面产生的支点与合载荷。

[公开六自由度轨迹上哪些接触迭代可以省](public-contact/patch-support/README.md)在 CGF 作者的 FBF 实现中实测支点预测。临界细高箱保持直立，超临界箱在第一步识别所需力矩越界后正常翻倒。在随盘共同转动的工况中，区分共同转动和摩擦不足的滑动后，六秒轨迹的求解耗时减少 48.6%，全程最大姿态差为 0.00027°。报告同时给出甩出时错误简化的反例和回退成本。

[通用六自由度求解器能省哪一步](public-contact/general-solver.md)在四类 FCLIB 公开问题上实测 Siconos。三个胶囊体快照在严格容差下按独立组求解合计快 7.57 倍；进一步在耦合组内只修正局部或只搜索滑动方向，尚无整批速度收益。

[公开算例上的动力学正确性](public-contact/README.md)对照 CGF 的斜面方块、反旋球和细高箱。两档步长的 14 条原生轨迹揭示了临界翻箱误判；参考接触几何上的逐帧检验给出了可核对的正确判断及适用范围。

[双半径制动器的完整动力学历程](brake-trajectory.md)从同一初态推进到停转或反转。含连续解析真值、未知载荷分配的可达范围、12 条原生求解轨迹，以及锁止后转角漂移的步长收敛。

[转向查询的精确计算对照](cgf-motion-sign-audit.md)核验 516 个空间单接触输入和 216 个多垫输入。给出原能量界的反例、同输出的精确查询耗时，以及多接触能裁决和不能裁决的范围。

[CGF 引言与 NURBS 几何论文对读](cgf-contact-solver-introduction.md)解释收敛的接触解对动画转向能说明什么。四篇论文展示如何按下游判断写优势，英文开场以偏心夹具的可达转速和步末位置差量化后端收益。

[夹持时，同一输入究竟允许哪些运动](cgf-clamped-motion-range.md)给出六自由度硬接触的可达转动范围。倾斜夹具与后端正重叠方程一致；四个接触均向同一方向滑动、总夹紧冲量相同时，零件仍可向相反方向转动。端点冲量和局部载荷可独立核验。[倾斜夹具的精确证书](inclined-clamp-impulses.json)

[六自由度硬库仑接触的一步运动误差界](cgf-hard-contact-motion-bound.md)是当前 CGF 主候选。它给出可计算的判据，决定何时能接受便宜的速度预测，并界定它与所有合法摩擦解的线速度、角速度和表面位置差异。下方两自由度转向曲线是另一类受限机构查询。

[从载荷区间判断下一步转向](cgf-rotation-boundary.md)把输出改为整个区间内是否可能反转，并返回触发反转的载荷。在一个平移和一个转动自由度下，给出精确临界曲线、查询复杂度及两个端点均会漏判的解析例子。

[部分卸载时的支撑力与偏心制动力矩 · 英文方法草稿](cgf-unloading-method.md)给出形心更新少报法向力的精确公式，并在同一次倾转与自转中求出漏掉的支撑力矩和制动力矩下界。与通用高阶边界求积相比，推导指出可解析消去的内层积分。

[一般偏心、非对称接触下的四个后端候选](cgf-general-backend-candidates.md)将主线转到速度更新后的分布式法向压力。给出倾转角速度和固定代表点误差的解析比较，并分别核对偏心摩擦力矩、硬库仑冲量消元和修正轨迹碰撞检查的条件性收益。

[接触降阶的同输出复核](cgf-contact-reduction-comparison.md)核对了 Caron 和 Huang 的实际算法。原对称题两端共需 5 点，兼顾任意法向输入时双方都需 7 点。偏心非对称的带容量算例有 38 点的最小共同见证，三方向结构允许直接给出力矩区间。

[CGF 后端选题评议](cgf-backend-results.md)从 2024–2026 年四篇 CGF 论文的结果出发，给出保留局部载荷读数的接触降阶、二维自转制动范围、SAP 黏着组复用和可观测误差界。含同一组约束上的严格比较与最接近的已发表算法。

**CGF 同题复核。** 在同一三孔支架、同一初触姿态、同一双侧体积导数输出下，分区高阶方法也能算对；目前可量化的差距是共享梯度的损失及固定求积点的表示误差。齿轮公差保留在工程研究线。[同题算法对照与当前投稿判断](cgf-matched-comparison.md)

[四项候选贡献的证明与英文表述](contribution-proofs.md)给出了按载荷分量判定区域的最少次数、圆孔的边界表示下界、所有刚体微动能否共用线性化的判据，以及浮动四行星的可达载荷端点。每项附有对应的发表算法和适用条件。

当前论文以 CAD 接触查询的软件架构与算法理论为主线。哪些中间结果可以复用、共面时如何选择线性化，以及怎样在公差下计算可达力矩，见[架构设计、定理与复杂度推导](architecture-and-algorithms.md)。支撑应用动机的齿轮台架、三维曲面积分、体积导数和圆盘启滑数据见[已发表算例的结果分析](published-results.md)。

## 项目早期计算记录

此前的项目计算围绕以下四个问题。第一，齿刚度及间隙有公差时，给出可达载荷、力矩范围及其参数见证。第二，在裁剪 CAD 曲线上直接求均匀压力几何矩，量化达到相同精度所需的边界段及留出姿态的几何查询耗时。第三，共面接触在给定微动下求重叠体积的两个单侧变化率，判定何时一个梯度会丢失方向信息。第四，在给定切向合力后，求接触面仍可承受的扭矩区间，给出可行切向力密度与超载判据。前三项分别处理法向载荷分摊、给定面压的积分和几何的一阶变化；第四项处理分布摩擦约束下的逆问题。论文中的材料和压力假设须随对应结果一并报告。[载荷范围](shared-load/attainable-range.md) · [压力几何矩](contour-bounds/section-chain.md) · [单侧变化率](contour-bounds/directional-rates.md) · [摩擦扭矩余量](friction-capacity/README.md)

| 研究问题 | 论文中实际执行的算法 | 同问题下的证据与取舍 |
| --- | --- | --- |
| 有限平底面下有哪些承载弧？ | Dhande 与 Rajaram 按当前转角选择六段圆弧之一，直接计算等宽凸轮的支撑位移。Gai 等 2026 年对一般平面 NURBS 曲线对用包围盒排除、存在性与切向锥唯一性检验求交，给出非奇异情形的完备性。 | 原表 2 和本项目在 51/51 个姿态对承载状态一致，解析峰值全部落在包围内。有限工作面上同时处理相切、重合和逐弧峰值有解析证明。尚无同输出、同输入精度下优于已有代数求交加区间分类的测量。[公开凸轮原文](https://doi.org/10.1115/1.3258582) · [Gai 等，2026，第 3 节](https://doi.org/10.1016/j.rinam.2026.100707) · [逐姿态核验](profile/README.md) |
| 缓存几何查询会不会改变当前姿态的轴矩？ | Elandt 等算法 1 按当前姿态找重叠四面体对，在对内构造等压面、裁剪三角化并积分接触力与矩。该算法已经能在不跟踪积分点的条件下确定性地构造接触面。 | 固定面组与阶次，仅交换积分窗口，轴矩改变 4.24 N·m。重建窗口后 48 个留出姿态重放差为零。500 步实测 36.31 s，仓库旧规则 34.77 s。该实验定位了本项目的历史依赖，其数字不能作为快于 Elandt 的证据。[Elandt 等，算法 1](https://arxiv.org/pdf/1904.11433) · [交换与留出验证](pose-local/README.md) |
| 怎样在已定位 STEP 实体上求有界的面积向量与压力几何矩？ | Feng 已在三角网格上沿相交折线累加面积与矩。Wang、Xu 与 Xue 2026 通过随机纤维长度的导数估计重叠体积梯度。完整 B-Rep 布尔算法先装配交集实体再取其边界。 | 保留有理 CAD 交线、区分普通交线和同向共面边缘的重数。四个留出齿轮姿态的有向曲线与完整布尔一致，原生 OCCT 对照 58.27 s，候选 44.91 s。四个球冠以各 3 段有理曲线达到给定面积精度，最优内接折线需 2,612 到 70,692 段。[Feng 2021，第 4 节](https://doi.org/10.1016/j.cma.2020.113493) · [Wang 等 2026，式 (22)](https://doi.org/10.1007/s00466-026-02822-6) · [定理、逐姿态结果及精度对照](contour-bounds/section-chain.md) |
| 齿刚度和初始间隙有公差时，哪些分摊载荷和轴矩真的可达？ | Pedrero 等从固定齿刚度、间隙及总载荷求共同趋近量，再求各齿载荷。Im 等进一步按切片计算刚度并计入实测齿廓误差。旧候选用对称深度势，等深两齿总是均分。 | 等间隙、刚度 4:1、总力 1,000 N 时，论文线性模型给出 800/200 N，对称力律按相同总力归一化为 500/500 N。现在保留论文的线性方程，求独立参数区间内真正可达的极值，输出可回代的参数。三接触区有严格反例，38 个算例有独立求解对照。[Pedrero 等，2024，式 (10)–(16)](https://doi.org/10.1016/j.mechmachtheory.2024.105800) · [Im 等，2025](https://doi.org/10.1038/s41598-025-90010-6) · [范围定理、证明与对照](shared-load/attainable-range.md) |
| 共面接触向两个方向微动，重叠体积是否由同一个梯度描述？ | Wang、Xu 与 Xue 抽取各向同性纤维，微分纤维交长，平均得到体积梯度。Feng 用当前力与矩给出体积变化率。 | 新方法按共享面的法向和局部速度分别积分进入与退出的面积。首次接触方盒两侧为 −6.25、+1.00 mm³/rad；对论文纤维流程补上两侧规则后，80 万根在 32 次中有 9 次两侧同时达到 1% 相对误差。[Wang 等，2026](https://doi.org/10.1007/s00466-026-02822-6) · [解析及真实几何验证](contour-bounds/directional-rates.md) |
| 给定二维切向力与法向压力，接触还能承受多少扭矩？ | 校准椭球用纯平移和纯扭转确定截距；2024 年 IEEE T-RO 算法在接触网格上求和，并在瞬心附近插值。再通过两个变量的反求匹配同一个给定合力。 | 新方法构造恰好给出指定合力的连续切向力场，并用功率不等式计算扭矩上界。同一 8 N 载荷转向后，狭长面扭矩上限从 18.049 变为 33.311 N·mm。椭球均给 30.033，可能高估或低估。45 项多边形查询的最大包围宽度为 2.57 × 10⁻¹² N·mm。[Arslan Waltersson 与 Karayiannidis，2024](https://doi.org/10.1109/TRO.2024.3410455) · [证明、作者代码复测与英文表述](friction-capacity/README.md) |

同一组 25 个定姿问题上，求轴矩可达范围的有理数方法比利用分段结构的 HiGHS 对照快 **7.00 倍**；直接让 SCIP 全局求解原单边方程，另一批配对计时相差 **84.0 倍**。在给定公差下，轴矩的最大范围宽度仅 0.289 N·m；一个横向力矩的区间则跨过零，说明支承方向值得单独考察。在最近的几何试验中，12 个球、板和滚道配对姿态的完整几何查询从 0.469 s 降至 0.218 s，减速器四个留出姿态的降幅为 22.9%。此前单一圆环端面上的 7.26 倍涉及另一种被积函数对照。对 12 个实际相交姿态，与已有 Hermite 有理积分的逐段缓存版本相比，归并只带来 1.49 倍的积分加速。积分和布尔的收益均来自同一几何方法，计为一项。[载荷范围与计时](shared-load/attainable-range.md) · [几何证据与适用范围](contour-bounds/section-chain.md)

第三项已从轴向直棱柱推广到规则交线与正面积平面重合并存时的刚体运动。一个首次接触的方盒算例左右导数为 −6.25 和 +1.00 mm³/rad，任何单一梯度的最小最坏误差为 3.625 mm³/rad。两个一级齿轮姿态与独立切片体积的斜率差偏差分别为 0.00347% 和 0.00124%。现有裁剪程序在已准备的齿轮折线上更快。第三项的收益是方向变化率和可核查的精度。[定理、论文算法对照与英文表述](contour-bounds/directional-rates.md)

八垫夹具把多区承载、倾转接触切换和剩余摩擦扭矩放在同一个几何上验证。另附八球冠的平衡与扰动对照，以及真实减速器 25 姿态的三档载荷复扫。[已归档的项目算例与计算结果](complex-cases/README.md)

## Archived contribution statements based on project calculations

1. **Attainable tooth loads under tolerances.** For independent intervals of tooth stiffness and initial clearance, we compute sharp bounds on any fixed linear projection of shared contact loads. Each endpoint comes with parameters that attain it. Across 25 reducer poses, the exact solver computed both torque bounds in 68.19 ms in aggregate, compared with 477.44 ms for a piecewise linear-programming reference. [Derivation and solver comparison](shared-load/attainable-range.md)
2. **Pressure resultants from trimmed CAD boundaries.** We retain rational intersection curves and assign their multiplicities from the incident faces when integrating uniform pressure. Three rational spans per spherical cap met an area tolerance of \(5\times10^{-8}\) mm² for which optimal inscribed polygons required 2,612–70,692 segments. Across four held-out reducer poses, aggregate geometry-query time decreased from 58.27 to 44.91 s relative to complete B-Rep intersection. [Curve and Boolean comparisons](contour-bounds/section-chain.md)
3. **Directional rates at coincident boundaries.** We compute both one-sided rates of overlap-volume change under a prescribed rigid motion, accounting for coincident faces with aligned and opposed normals. A first-contact example had exact rates of −6.25 and +1.00 mm³/rad, so every single linear prediction incurs an error of at least 3.625 mm³/rad in one direction. Independent volume slices agreed with the predicted slope jumps to within 0.0035% on two spur-gear poses. [Proof and directional controls](contour-bounds/directional-rates.md)
4. **Residual frictional torque at a prescribed force.** We bound the torque compatible with a prescribed tangential force by constructing an admissible traction field and a separate virtual-power bound. On an elongated contact patch, rotating an 8 N force through 90° changed the torque capacity from 18.049 to 33.311 N·mm. A calibrated ellipsoid predicted 30.033 N·mm for both orientations. Independent area integration agreed with twelve normalized gear-cap queries to within 0.00060%. [Feasibility construction and published solver comparison](friction-capacity/README.md)

## 基线怎样使用和更新

归档同姿态的几何、材料、目标力律、输出和单位。外部算法的版本、原文章节、实际复现的步骤及独立参照分别记录。端到端总耗时、积分子问题耗时、未达精度要求的次数和不同力律的物理误差各自有不同的含义。更新冻结基线前，使用相同输入回放并留存指纹。发表用的比较以能计算相同结果的论文算法为对象；决定写入贡献表时，复查最接近的专门方法是否仍有差距。
