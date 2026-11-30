# 同一承载区跨面，以及同一对 CAD 面上的两个承载区

编译 CAD 后端现在允许同一对面提供多个穿透点，按交叠体内的路径把它们归组。同一对面出现在多个组时，每个求积点按与已发现区域的连通性归属，只对该组贡献一次。当前搜索仍依赖有限的候选点。以下试验检查几何重新分面后的区域数及载荷。减速器沿用原有的按有效区数分摊刚度模型。[实现](../../../../src/compiled_contact.cpp) · [原生通孔支承回归](../../../../tests/compiled_cad.cpp)

## 原反例

让一张单片 B 样条曲面接触平板。用无量纲参数 $u,v$ 表示其表面，三维毫米坐标为 $x=10u,\ y=10v,\ z=0.3[0.25-(u^2-1)^2-v^2]$，其中 $u$ 从 −1.5 到 1.5，$v$ 从 −1 到 1。平板底面是 $z=0$。两块凸起关于中心对称，中间隔着正间隙。原始 STEP 布尔求交有两个交叠实体。旧后端只返回左区，关于中央 $y$ 轴的力矩除以各区法向力大小之和为 9.800594 N·mm/N。修正后返回两区，此比值为 $4.3\times10^{-15}$ N·mm/N 以内。面内搜索和增加边界起点的配置均复现这一结果。[逐区结果](static.json)

## 相同外形的两种 STEP 分面

对同一个连续表面分别导出整面和沿 $x=0$ 分面的闭合实体。单支撑的分界线穿过承载区中心，双支撑的分界线经过两个承载区之间的空隙。双支撑顶点位于 $x=\pm10$ mm，各自的承载部分都是旋转对称抛物面。通过改变一侧高度引入几何偏载。每一对整面与分面比较用完全相同的高度、相对姿态、法向刚度和积分设置。升高量为 15 µm。每个形体先导出并重新读取 STEP，用实体布尔求交独立检查连通区数。

对第 $i$ 个旋转对称支撑，其积分法向竖直，作用线穿过顶点横坐标 $c_i$。本试验力律给出 $F_{z,i}=K H_i/m$ 及 $M_y=-\sum_i c_iF_{z,i}$，其中 $H_i,c_i$ 用米，$K=10^6$ N/m，$m$ 为有效区数。下表给出 96 格固定积分结果。

| 支撑高度（从左向右，µm） | 区数（整面 / 分面） | 解析总法向力（N） | 解析横轴力矩（N·m） | 整面（N·m） | 分面（N·m） |
| --- | --- | ---: | ---: | ---: | ---: |
| 单个 75 | 1 / 1 | 75 | 0 | < 1e−12（绝对值） | < 1e−12（绝对值） |
| 75 / 75 | 2 / 2 | 75 | 0 | < 1e−12（绝对值） | < 1e−12（绝对值） |
| 75 / 90 | 2 / 2 | 82.5 | −0.075 | −0.07504663 | −0.07504686 |
| 90 / 75 | 2 / 2 | 82.5 | +0.075 | +0.07504663 | +0.07504686 |

在 32 组设置（4 种载荷几何 × 2 种分面 × 4 种积分配置）上检查了区域数、代表点位置、三分量力和力矩，并重复同一姿态、分离后再加载。偏载时普通积分的横轴力矩最大绝对误差为 0.001026 N·m，固定 96 格积分为 0.000047 N·m。固定积分下，两种分面给出的偏载力矩相差约 $2.31\times10^{-7}$ N·m。解析解对应上述静态区域力律。[各规则、各分面的结果](static.json) · [生成和检验脚本](../../../../benchmarks/aes/face_partition.py)

## 减速器的精度与时间

三组各 12 个既有姿态重新查询，普通 CAD 相对原始 STEP 的轴矩 RMSE 在原配平组、新增固定时刻、分层抽样组分别为 8.76、1.53、5.60 N·m。三组中的区域数均与参考一致。原配平组的六节点网格在每边细分六段、每片四条射线时为 8.63 N·m。[本次逐姿态与计时记录](reducer.json) · [网格配置及原配平数据](../industrial-cases/reducer-curved/direct-rays/README.md)

两种后端从相同初始状态独立积分 1,400 个主步，历时 0.14 s，输出轴约转 1.05 圈。使用同一 Release 可执行文件，四个逻辑 CPU（4–7），依次运行再交换顺序。时间从在线初始化计至轨迹写出和进程退出，离线制备另计。各方法两次的响应文件各自逐字节一致。

| 顺序 | CAD（s） | 六节点细分网格（s） | CAD 用时减少 |
| --- | ---: | ---: | ---: |
| CAD 先运行 | 46.59 | 59.59 | 21.8% |
| 网格先运行 | 37.79 | 57.65 | 34.5% |

相对指定 RecurDyn 轨迹，CAD 与网格的轴力矩 RMS 差分别为 40.56 和 42.76 N·m。本次耗时只支持这一启动段和该网格配置。五秒工况来自此前版本。[两次完整运行的指标与哈希](reducer.json)

## 复算

在仓库根目录按项目 README 设置 OCCT 编译器运行库。Python 需 NumPy 和提供 OCP 模块的 cadquery-ocp。编译器和已验证的几何资产沿用仓库的既有路径。

```powershell
cmake -S . -B build/partition-check -A x64 -DNC_WITH_OCCT=OFF -DNC_WITH_CPU_MESH=OFF -DNC_WITH_TBB=OFF -DBUILD_TESTING=ON
cmake --build build/partition-check --config Release
cmake --build build/partition-check --config Release --target nc_reducer_local
ctest --test-dir build/partition-check -C Release --output-on-failure
$bin = 'build/partition-check/Release'
foreach ($rule in 'ordinary','fixed96','adaptive','pose-adaptive') {
    python benchmarks/aes/face_partition.py build/compiled-contact/tooling/nc_compile_part.exe "$bin/nc_compiled_poses.exe" "build/partition-check/$rule.json" --rule $rule
}
```

整机使用已有的 [减速器运行与比较命令](../industrial-cases/reducer-curved/direct-rays/README.md)，将可执行文件换为本次构建，分别使用 `cad-boundary` 和 `mesh-p2-rays --subdivisions 6 --ray-order 2`。关闭其他计时任务，记录各进程实际使用的核心，并按表中次序配对。
