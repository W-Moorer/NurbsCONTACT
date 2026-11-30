# 不构造交体的原生网格能否算准减速器轴力矩？

直齿、斜齿两级减速器的三个转轴独立积分。网格和 CAD 读取相同四件 STEP 的派生几何，使用同一套 C++ HHT 积分器、压力合力和关于从动轴的一阶矩、共享罚刚度、初始状态和外载。固定姿态的参考为原始 STEP 实体布尔求交与压力积分。闭环参考为独立归档的 RecurDyn 力矩时程。前者评价指定力律下的几何误差，后者衡量两套仿真的响应差异。[固定姿态参考](../../../../cpu-bezier/boundary/) · [RecurDyn 设置](../../../../cpu-foundation/reducer-physics/)

## 网格对照具体做了什么

Hippmann 的改进多边形接触模型直接检测从三角形重心沿内法线发出的有限线段与目标三角形的交点，省去了拼接交线和构造交多边形的步骤。本实验复用这个几何策略。为在相同输出和物理参数下比较，基面和目标面互换各查一次，保留分布压力力矩，并沿用项目的连通区弦深力律。原文的双树组织和逐元弹性地基力律与本实现有差别。[Hippmann 2023，第 2.1 和 3 节](https://doi.org/10.1007/s11044-023-09895-8)

六节点三角形按二次形函数在每边取 $n$ 段，得到 $n^2$ 个平子片。每个子片在均匀细分的小三角形重心发射 $q^2$ 条射线，每条承担相同面积。运行时用对侧齿轮的径向包络剔除远处子片，以材料坐标系中的规则网格查找有限线段的首个交点。局部顶点连通性用于分组，两侧采样面积、面积一阶矩和穿透柱体积用于估计压力方向、力臂和体心。无法确认体心的正向退出弦时由原积分器拒绝并细分。共面轴向端面沿用 STEP 参考中的排除规则。本次网格每步在 C++ 进程中直接返回载荷数据，运行时没有 Python 几何查询、实体求交或回查 CAD。这里评价的是六节点单元的采样代理；在原二次单元上直接求根可构成另一项对照。[原生实现](../../../../../../benchmarks/aes/reducer_penetration.cpp) · [六节点资产及旧的局部实体求交对照](../local-cycle.md)

四个零件的原始六节点归档共 3.98 MB，本次预展开的运行时顶点和索引在 $n=5,6,8$ 时分别为 33.19、47.79、84.97 MB。四个预编译 CAD 部件共 71.38 MB。单位均为十进制 MB，仅含磁盘几何资产。运行时网格索引和双侧几何加载计入闭环冷启动耗时。高阶单元与线性碰撞代理的组合也见于 Ferguson 等人的弹性动力学工作。[Ferguson 等，SIGGRAPH 2023](https://zferg.us/research/high-order-ipc/)

## 同一姿态、同一轴力矩

每列是 12 个两级齿轮姿态相对各自 STEP 参考的 RMSE，单位 N·m。括号内为承载区数与 STEP 相符的姿态数。所有列均交回 12 个有限力矩。原留出集用于选出精度接近的普通 CAD 和 $n=6,q=2$ 网格。新增的固定时刻跨越 0.0501–4.7001 s，其中 0.4001、1.4001、2.4001、3.4001 s 齿面相位接近；同一漏检会重复出现。另在五秒记录的六个等长时间窗内各用固定种子 20261130 抽一步，两级共 12 个姿态，单独报告。每个新增姿态的两套方法都读取同样的位置、转角和原始 STEP 参考。样本计数仅指各列内观测到的发生次数。[逐姿态汇总](pose-metrics.json) · [预定时刻](independent/poses.json) · [分层抽样时刻](stratified/poses.json)

| 几何与积分 | 原留出 | 新增固定时刻 | 新增分层抽样 |
| --- | ---: | ---: | ---: |
| CAD，边界补搜、普通积分 | 8.76 (12) | 1.53 (12) | 5.60 (12) |
| CAD，边界补搜、96 格积分 | 1.08 (12) | 1.94 (12) | 0.096 (12) |
| 网格，$n=6$，每片 4 条射线 | 8.63 (12) | 19.27 (5) | 9.80 (12) |
| 同一网格，每片 64 条射线 | 8.62 (12) | 9.36 (11) | 9.81 (12) |
| 更密网格，$n=8$，每片 4 条射线 | 6.50 (12) | 18.62 (6) | 7.47 (12) |
| 同一 $n=6$ 网格，局部实体求交 | 8.73 (12) | 6.56 (12) | 9.86 (12) |

将 $n=6,q=2$ 的射线力矩与**相同子片的局部实体求交**对齐，原留出集的 RMS 差仅 0.43 N·m；在新增固定时刻升至 25.77 N·m。分层抽样中两者均找全 12 个姿态的承载区，但相对原始 STEP 仍有约 10 N·m 的 RMSE。前一现象可以用射线覆盖和分组诊断，后一现象提示网格表面近似对这个力律的重要性。增加几何细分与增加同片射线数是两种不同操作。[同网格的逐姿态实体求交](independent/boolean-n6.csv) · [分层抽样的逐姿态实体求交](stratified/boolean-n6.csv)

## 一个能追溯到具体齿面的误差

一级直齿轮在 0.0501 s 有两个分离的承载区。较小区域在 $n=6$ 网格实体上的体积为 $2.60\times10^{-5}$ mm³，弦深为 0.242 µm。每片 4 条和 16 条射线时，两侧均无一个起点进入该区的包围盒。每片 64 条时，小齿轮侧有 240 条有效穿透线，这些起点沿齿宽重复，投影到截面后会重合。下图的绿色区域来自实际网格实体在齿宽中点的切片，标记来自原网格的真实采样坐标。两轴均以 µm 标注，横纵比例不同。[逐区体积、深度和双侧采样计数](independent/coverage-501.json)

![同一齿面截面上每片 4 条和 64 条射线的覆盖](independent/coverage-501.png)

在项目的共享罚刚度模型中，若各区单独承受全部刚度时的轴力矩是 $u_i$，合成力矩是 $\tau=(\sum_i u_i)/m$，其中 $m$ 是区数。该姿态在同一网格实体上有 $u_1=2.120$、$u_2=67.146$ N·m。两区都计入时得到 34.633 N·m；只保留大区时是 67.146 N·m。每片 4 条射线实测 67.15，每片 64 条实测 34.48，普通 CAD 为 44.48，原始 STEP 为 43.36 N·m。由此可分别量化漏检带来的载荷重分配和找回小区后仍存在的曲面近似误差。传统逐元弹簧模型各自累加力，不包含这里的 $1/m$ 放大机制。[射线载荷](independent/n6-q2.csv) · [密射线](independent/n6-q8.csv) · [普通 CAD](independent/cad-boundary.json) · [原始 STEP](independent/step-reference.json)

同一时刻的二级斜齿轮可隔离 CAD 边界补搜的作用。相同预编译零件和普通积分，沿原有面内起点搜索得到 2 区、129.41 N·m，增加裁剪边界起点得到 3 区、91.54 N·m。原始 STEP 为 3 区、93.59 N·m。该帧轴矩绝对差由 35.82 降至 2.05 N·m。一级的同一帧在两种 CAD 配置中都找到了小区。分层抽样中两种 CAD 的 RMSE 均为 5.60 N·m，区数均为 12/12。边界起点在特定啮合相位提供额外的发现机会，其收益取决于齿面和姿态。[有、无边界补搜的逐帧对照](independent/cad-compiled.json) · [补搜结果](independent/cad-boundary.json) · [抽样对照](stratified/cad-compiled.json)

在 0.0501 s 重新切换原 STEP 参照的积分容差，两级的区数分别仍为 2、3，轴矩变化的绝对值分别为 $4.9\times10^{-10}$、$3.5\times10^{-8}$ N·m。这个检验针对参考积分的数值敏感性。[较松容差的同姿态结果](independent/step-nominal-501.json)

## 闭环工况

共同的 0.14 s 启动段包含 1,400 个主步，输出轴实转约 1.05 圈。每种后端从共同初态自行积分，接触力矩反馈至下一步。冷启动墙钟从几何初始化计到轨迹写出并退出；几何资产的离线制备另列。所有一圈配置在同一 Release 可执行文件、逻辑 CPU 0–3、四线程设置下依次计时，每个配置一次。机器还承担姿态审计等工作，墙钟适合比较这批运行的量级。CAD 普通积分此次的逐帧输出指纹与原归档完全一致，两个批次各为 99.92、63.60 s。[一圈的力矩和速度](cycle/shaft-history.npz) · [逐项时间、指标及校验和](cycle/cycle.json) · [离线几何大小与校验和](assets.json)

| 配置 | 一圈冷启动时间，s | 轴矩相对 RecurDyn 的 RMS 差，N·m | 输出转速 RMS 差，rad/s |
| --- | ---: | ---: | ---: |
| 网格，每边 5 段、每片 1 条射线 | 51.70 | 47.55 | 0.506 |
| CAD，边界补搜、普通积分 | 99.92 | 40.56 | 0.457 |
| 网格，每边 6 段、每片 4 条射线 | 189.39 | 42.76 | 0.461 |
| CAD，边界补搜、96 格积分 | 407.64 | 35.97 | 0.426 |
| 网格，每边 6 段、每片 64 条射线 | 2105.45 | 37.98 | 0.436 |

密射线找回了 0.0501 s 一级齿轮的窄区，也将一圈的动态轴矩差由 42.76 降至 37.98 N·m。与这档均匀密采样相比，96 格 CAD 的轴矩差为 35.97 N·m，冷启动墙钟缩短 80.6%（约 5.16 倍速度）。这两个配置在三组同姿态比较中的误差和区数见上表。64 条射线是实际运行的细化档，这个比值衡量固定配置间的差异；自适应三角片积分、直接在原二次单元上求交等算法需要分别测试。

工程上有两个不同的选择。粗网格用 51.70 s 完成一圈，是一个真实的低成本选项。按原留出精度配平的两档中，普通 CAD 的一圈耗时比四射线网格低 47.2%，且动态轴矩 RMS 差较小。提高 CAD 积分密度增加耗时，但轴矩 RMS 差进一步降至 35.97 N·m。RecurDyn 换用其原商业模型网格时，两条商业参考自身相差 94.69 N·m RMS，这些动态数值应表述为与指定商业参考的差异。几何精度结论以同姿态 STEP 为准。[两种商业参考的完整对比](cycle/cycle.json)

将普通 CAD 和每片 4 条射线的 $n=6$ 网格换到逻辑 CPU 4–7，并将运行顺序反过来，冷启动时间分别为 99.33 和 179.56 s。CAD 用时降低 44.7%，原顺序为 47.2%。两种方法各自两次生成的完整响应 CSV 校验和分别相同。两个百分比对应各自的配对实测。[换序与另一组 CPU 的复测](cycle/repeat.json)

### 完整五秒载荷

五秒载荷记录另以快速网格和普通 CAD 在同一组逻辑 CPU 8–11 上依次跑完，每种各一次。两者均交付 50,001 帧、约 37.4998 输出轴圈。网格冷启动耗时 1,398.02 s，轴矩相对 RecurDyn 的 RMS 差为 39.40 N·m，输出转速 RMS 差为 0.398 rad/s；普通 CAD 分别为 1,620.58 s、35.43 N·m、0.368 rad/s。CAD 比快速网格多用 222.56 s，轴矩 RMS 差低 3.97 N·m。该组前 1,401 帧与各自的一圈单独运行相符；普通 CAD 的五秒轴矩与既有普通 CAD 归档逐帧相同。64 射线与 96 格的时间比对应一圈工况。[五秒计时与共同参考](duty/cycle.json) · [五秒逐帧力矩与转速](duty/shaft-history.npz)

五个 CTest 目标和三项原有六节点网格测试通过。额外的解析检验同时旋转和平移盒体，对一个、两个独立接触区域与分离姿态检查三种射线密度，核对区域数、压力中心、法向、力臂及穿透深度。从本次改动和父提交的其余原始代码重新编译后，12 个分层姿态的网格输出和前 31 个闭环时刻的全部响应字段与本次运行逐值一致。[解析检验入口](../../../../../../benchmarks/aes/check_reducer_penetration.py)

## 可用于英文论文的结果陈述

At 50.1 ms in the helical gear stage, adding search sites along the trimmed CAD boundaries recovered a third load-bearing region and reduced the absolute shaft-torque error from 35.82 to 2.05 N·m with the same integration rule. Across 12 separately sampled gear poses, both CAD searches recovered every reference region and produced nearly identical torque errors.

## 复算

使用仓库根目录、Release 模式和验收过的原始资产。复算独立 STEP 参照时按仓库 README 设置 OCCT 运行库路径。时间戳、程序和资产的 SHA-256 与原始轨迹一起保留。下列命令给出每类实验的入口。

```powershell
cmake -S . -B build/p2-local-cycle-obj -DNC_WITH_OCCT=OFF -DNC_WITH_CPU_MESH=OFF -DNC_WITH_TBB=OFF -DBUILD_TESTING=ON
cmake --build build/p2-local-cycle-obj --config Release --target nc_reducer_local nc_penetration_poses
$bin = 'build/p2-local-cycle-obj/Release'
$sc = 'build/compiled-contact/accepted-cycle/scene/common-200.scene'
$src = 'build/industrial-p2-root'
$cad = 'build/compiled-contact/validated-parts'
$w = 'build/reproduce-direct'
$env:OMP_NUM_THREADS = '4'
python benchmarks/aes/check_reducer_penetration.py "$bin/nc_penetration_poses.exe"
foreach($n in 5,6,8) {python benchmarks/aes/reducer_direct_rays.py prepare $src "$w/n$n" $n}
python benchmarks/aes/reducer_direct_rays.py replay "$bin/nc_penetration_poses.exe" "$w/n6" 2 "$w/n6-q2.csv"
python benchmarks/aes/reducer_direct_rays.py holdout build/cpu-scaling/fused-cad-compiled-4-50000/response.csv "$w/independent"
python benchmarks/aes/reducer_direct_rays.py holdout build/cpu-scaling/fused-cad-compiled-4-50000/response.csv "$w/stratified" --stratified
python benchmarks/aes/cpu_boundary_replay.py "$w/independent/poses.json" build/compiled-contact/tooling/nc_cad_distance_benchmark.exe build/cpu-contact/reducer-edge-compact step-refined "$w/independent/step-reference.json"
python benchmarks/aes/reducer_direct_rays.py replay "$bin/nc_penetration_poses.exe" "$w/n6" 8 "$w/independent/n6-q8.csv" --audit "$w/independent"
python benchmarks/aes/reducer_local_p2.py $src "$w/independent/boolean-n6.csv" --subdivisions 6 --poses "$w/independent/poses.json"
python benchmarks/aes/reducer_ray_coverage.py "$w/independent/poses.json" $src "$w/independent/coverage-501.json" --step 501
python benchmarks/aes/reducer_ray_section.py "$w/independent/poses.json" $src "$w/independent/coverage-501.png"
python benchmarks/aes/reducer_local_cycle.py "$bin/nc_reducer_local.exe" $sc "$w/n6" "$w/rays" --method mesh-p2-rays --subdivisions 6 --ray-order 2
python benchmarks/aes/reducer_local_cycle.py "$bin/nc_reducer_local.exe" $sc $cad "$w/cad" --method cad-boundary
python benchmarks/aes/reducer_local_cycle.py "$bin/nc_reducer_local.exe" $sc "$w/n6" "$w/dense" --method mesh-p2-rays --subdivisions 6 --ray-order 8
python benchmarks/aes/reducer_local_cycle.py "$bin/nc_reducer_local.exe" $sc $cad "$w/cad96" --method cad-boundary-96
python benchmarks/aes/reducer_cycle_comparison.py $sc results/aes/cpu-foundation/reducer-physics/closed-loop.npz "$w/report" "$w/rays" "$w/cad" "$w/dense" "$w/cad96"
python benchmarks/aes/reducer_local_cycle.py "$bin/nc_reducer_local.exe" $sc "$w/n5" "$w/duty-rays" --method mesh-p2-rays --subdivisions 5 --ray-order 1 --duration 5
python benchmarks/aes/reducer_local_cycle.py "$bin/nc_reducer_local.exe" $sc $cad "$w/duty-cad" --method cad-boundary --duration 5
python benchmarks/aes/reducer_cycle_comparison.py $sc results/aes/cpu-foundation/reducer-physics/closed-loop.npz "$w/duty-report" "$w/duty-rays" "$w/duty-cad"
```
