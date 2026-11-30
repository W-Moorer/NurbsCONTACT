# 两级减速器在相同轴力矩误差门槛下的三种接触表示

后续实验将六节点网格的直接穿透检测接入 C++ HHT 求解器，以同网格实体求交隔离采样误差，并在两个新增姿态集上验证轴力矩。[原生直接穿透与 CAD 对照](direct-rays/README.md)

冻结的五秒减速器轨迹给出 25 对齿轮姿态，一级为直齿，二级为斜齿。每条记录计算从动轴上的有符号力矩。参考解独立求原始 STEP 实体的交集和压力力矩。沿用原记录中的 12 个留出姿态，进行补充网格研究时已经知道 CAD 基线结果。四份输入 STEP 的 SHA-256 都与参考解匹配。[姿态](../../../cpu-bezier/boundary/poses.json) · [独立 STEP 参考](../../../cpu-bezier/boundary/step-reference.json) · [原有平网格和冻结 CAD 的逐姿态结果](../../../cpu-bezier/boundary/pose-loads.csv)

[双方均使用局部接触查询的闭环动力学对照](local-cycle.md)沿用这四份 STEP，在同一个原生 HHT 求解器中分别积分到输出轴转过一整圈，并与商业软件的输出轴接触力矩逐帧比较。

## 六节点能达到多高的力矩精度？

用 Gmsh 从 STEP 生成闭合六节点二次拉格朗日三角片，四个齿轮共 55,316 个单元。三角片的几何和节点在全部回放中保持固定。每条边分为 $n$ 段，在重心坐标网格上计算二次形函数，并用每个单元的 $n^2$ 个线性子片近似该曲面。接触时用双精度 Manifold 求实体交集，按连通区分别累加有向面积和面积的一阶矩，取过交集体心的两侧退出距离之和为压入量，使用项目原有的共享刚度和压力力矩汇总函数。当前实现针对这批有共同端面的平行轴齿轮。将高阶表面与用于接触的线性子网格分开，在高阶 IPC 中也有应用。这里采用本项目的刚体压力定律，计时对象为本仓库实现。[计算代码](../../../../../benchmarks/aes/reducer_curved_mesh.py) · [原有载荷汇总](../../../../../benchmarks/aes/cpu_cad_pressure_report.py) · [Ferguson 等，SIGGRAPH 2023](https://zferg.us/research/high-order-ipc/)

| 方法 | 有效姿态 / 25 | 区域数符合参考 / 25 | 留出 12 姿态力矩 RMSE (N·m) | 留出最大绝对误差 (N·m) |
| --- | ---: | ---: | ---: | ---: |
| 已有平网格 OBB，原生轮廓查询 | 25 | 21 | 33.14 | 52.62 |
| 展开后的平网格，原生 OBB 轮廓查询，$n=5$ | 25 | 24 | 15.36 | 26.02 |
| 原生 `cad-compiled` | 25 | 19 | 12.85 | 32.78 |
| 六节点，$n=4$ | 25 | 24 | 15.13 | 25.50 |
| 六节点，$n=5$ | 25 | 24 | 10.99 | 22.59 |
| 六节点，$n=6$ | 25 | 25 | 8.73 | 17.20 |
| 六节点，$n=8$ | 25 | 25 | 6.51 | 15.32 |

数值加密还在改变力矩。$n=1$ 只连接角点，用于检查同一拓扑丢掉曲率后的结果。$n=1,2,3$ 分别得到 18、23、24 个有效姿态。逐行文件保留全部失败记录，失败姿态不用于宣称达到误差门槛。[逐姿态记录](pose-loads.csv)

本轮将 CAD 已测得的留出 RMSE 和最大误差作为共同门槛，并要求 25 个姿态全部返回力矩。在固定的六节点几何上，逐个检测整数 $n=1$ 至 $6$，首次同时满足条件的是 $n=5$。这是针对公开结果进行的回顾性选档。另将 $n=5$ 的顶点和连接表在离线阶段直接写成平三角网格，共 1,382,900 个三角片。在线的平片程序只读顶点与三角形，六节点程序从高阶节点构建相同的三角片；在 25 个姿态三个正式批次中，每个力矩均在 $10^{-6}$ N·m 内一致。这一对照可以把曲面存储格式的影响与在线接触算法的影响分开。

同一批展开平片还以米为单位写入 Gmsh 2.2 文件，交给原生 `mesh-obb --regions contour-ray` 程序。原生程序接受全部四个实体。它在同一工况上返回 25 个结果，RMSE 从历史配置的 33.14 降到 15.36 N·m，仍高于 12.85 N·m 的共同门槛。该实现使用每个区域的代表点和法向合力；完整求交版本另保留分布压力的力矩。不同网格分辨率下，原生轮廓查询可另行测量。[原生 C++ 重放及完整哈希](flat-native.json)

二级第 5077 步提供了一个具体的偏差来源。独立 STEP 得到三个承载区，输出 **90.69 N·m**。原生 CAD 找到两个区，输出 **123.47 N·m**。$n=5$ 的六节点网格找到三个区，输出 **82.84 N·m**。保留原 CAD 曲面后，查全正在承载的齿面仍会影响计算结果。

二级第 1891 步可以单独检验同一边界上的载荷计算。给两条网格程序完全相同的平片顶点和连接表，二者均得到三个区，与参考区数一致。原生轮廓查询输出 **179.14 N·m**，完整实体求交和分布压力积分输出 **195.12 N·m**，STEP 参考是 **204.26 N·m**。两条路径相差 **15.98 N·m**。对这个姿态，几何离散与区域数量均相同；造成差异的因素在接触区域内部的深度、法向、作用点或分布压力力矩计算中，现有记录尚不能把差值归于其中某一项。

初次使用 Gmsh 默认二阶节点时，原生 C++ 拒收二级大齿轮。CGAL 在 $n=5$ 的展开表面发现自交，位置集中在齿根。以一个窄面为例，其两条纵边在端截面上的径向间隔约为 0.01234 mm，内部对角线的中点被投影到一侧纵边附近。修正程序在四边 B 样条面上比较最短和最长边长；比值小于 0.01 时，在面的参数域中取内部边端点的平均参数，再从 STEP 求值，裁剪边仍取原共享节点。二级大齿轮有 528 个节点的变化超过 $10^{-8}$ mm，最大移动 0.00617 mm。该判据依据几何选择，与载荷数据无关。论文可将其作为本算例中网格准备的实际工作。每个报告的求值档位都对四个展开零件单独进行自交检查。该检查覆盖实际送入布尔运算的平片。[逐零件检查](surface-checks.json)

## 数据成本和时间口径

| 输入 | 四个零件的未压缩文件总量（十进制 MB） | 离线几何准备（s） |
| --- | ---: | ---: |
| 预存 $n=5$ 子片的平网格 | 33.192 | 74.10 |
| 六节点三角片 | 3.985 | 71.77 |
| 原生 `cad-compiled` | 71.380 | 82.81（历史记录） |

平网格耗时包含六节点生成和额外 2.32 s 的展开、写盘。两者共用的 $n=5$ 展开边界另花 50.84 s 检查自交（仅指 CGAL 检查阶段）。六节点几何文件采用双精度坐标、32 位单元连接和无压缩 NPZ。它在运行时还要展开、建索引。CAD 采用现有 `.ncpart` 文件格式，内含曲面块、裁剪和查询所需数据。磁盘字节数可逐文件核验，内存需要单独测量。CAD 编译耗时来自先前批次，两种离线计时的机器负荷未配对。[六节点输入清单](preparation.json) · [展开平网格清单](flat-preparation.json) · [原 CAD 零件清单](../../../cpu-bezier/standalone/offline-parts.json) · [齿根中点修正记录](midpoint-audit.json)

| 已达共同力矩精度门槛的配置 | 25 姿态批次墙钟中位数 (s) | 三次批次范围 (s) | 各姿态查询耗时之和的中位数 (s) |
| --- | ---: | ---: | ---: |
| 展开平网格，完整交集 | 17.98 | 17.96–19.02 | 12.11 |
| 六节点，$n=5$，完整交集 | 18.47 | 18.45–20.08 | 11.94 |
| 原生 `cad-compiled`，局部接触查询 | 4.24 | 4.22–4.44 | 0.38 |

三个后端在同一台 Ryzen 9 5900X 上限定到相同四个逻辑 CPU。先对每种后端预热一次，再轮换次序完成三次正式测量。每批从载入两个齿轮对开始，到获得全部 25 个轴力矩为止，包括为两级构建索引和曲面展开。原生 CAD 每级启动一次 C++ 回放进程，两种网格在同一已导入依赖的 Python 驱动中调用 Manifold 的原生布尔运算。记录中 `batch_s` 是整批墙钟，`query_s` 是各姿态查询时间之和。共用的压力定律与参考轴保证载荷具有可比性。CAD 使用局部接触搜索，而两个新增网格对照计算完整实体交集。批耗时同时受搜索范围、布尔算法、缓存和语言接口影响。原生 OBB 的历史精度另列，当前三方计时均为固定姿态回放，不含运动积分、拒步或接触切换反馈。[逐次计时](cost-three.json) · [计时代码](../../../../../benchmarks/aes/reducer_curved_mesh_cost.py)

## 复现

在仓库根目录执行以下命令。本轮使用 Python 3.12.7、Gmsh 4.15.0、manifold3d 3.5.5，以及项目几何检查所用的 libigl/CGAL。`$cadExe` 和 `$meshExe` 分别指向 `nc_compiled_poses` 和 `nc_mesh`，`$cadParts` 指向[已归档的四个零件](../../../cpu-bezier/standalone/reducer-inputs.zip)的解压目录。计时前须通过几何哈希与每个 CAD 力矩的复核。解析测试覆盖偏心载荷、两物体交换，以及压力作用线偏离交集体心时的一阶矩。

```powershell
$caseDir = 'build/industrial-p2'
$linearDir = 'build/industrial-p2/linear-5'
python benchmarks/aes/reducer_curved_mesh.py $caseDir --prepare
foreach ($n in 1,2,3,4,5,6,8) {
  python benchmarks/aes/reducer_curved_mesh.py $caseDir --subdivisions $n --validate "$caseDir/valid-$n.json" --out "$caseDir/n$n.csv"
}
python benchmarks/aes/reducer_curved_mesh.py $caseDir --subdivisions 5 --freeze-linear $linearDir
python benchmarks/aes/reducer_curved_mesh.py $linearDir --export-msh
python benchmarks/aes/cpu_boundary_replay.py results/aes/cpu-bezier/boundary/poses.json $meshExe $linearDir mesh-obb "$caseDir/flat-native.json"
python benchmarks/aes/reducer_curved_mesh_cost.py $caseDir $linearDir $cadExe $cadParts "$caseDir/cost-three.json" --subdivisions 5 --cores 4 --repeats 3
python -m pytest -q tests/test_reducer_curved_mesh.py
```
