# 局部二次网格与预编译 CAD 驱动同一次减速器启动

下表的网格配置在每个姿态构造局部交体。后续原生网格实验直接发射有限穿透线，另行测量粗、密采样下的速度与轴力矩误差。[直接穿透对照](direct-rays/README.md)

同一台两级减速器，直齿轮和斜齿轮各一对，三个转轴各自积分。两种表示均只查询可能啮合的局部区域。从相同初态和相同外载出发，各方法独立求出 1,400 个主步。步长为 0.1 ms，在 0.14 s 时输出轴均已转过约 1.04968 圈。每个主步的接触力矩参与后续运动。该时段包含启动和制动载荷的变化，覆盖五秒载荷记录的开头。[原场景与五秒参考](../../../cpu-bezier/standalone/) · [本次逐帧力矩和转速](shaft-history.npz)

| 计算方法 | 同姿态力矩 RMSE，N·m | 一圈时段耗时，s | 动态力矩与 RecurDyn 的 RMS 差，N·m | 输出转速与 RecurDyn 的 RMS 差，rad/s |
| --- | ---: | ---: | ---: | ---: |
| 冻结的预编译 CAD | 12.85 | 26.86 | 50.63 | 0.536 |
| CAD，边界补搜、普通积分 | 8.76 | 63.60 | 40.56 | 0.457 |
| CAD，边界补搜、固定 96 格积分 | 1.08 | 279.96 | 35.97 | 0.426 |
| 局部六节点网格，每边 5 段 | 10.99 | 457.40 | 36.07 | 0.423 |
| 局部六节点网格，每边 6 段 | 8.73 | 650.18 | 36.47 | 0.428 |

同姿态误差取原有 12 个留出姿态，参考为独立 STEP 实体求交和压力一阶矩。动态差异取整个时段 1,401 个共同时间戳，参考为归档 RecurDyn 的输出轴接触力矩，各方法均使用原始时间轴。项目输出为实际参与积分的广义力减去非接触力矩。RecurDyn 使用另行归档的三角几何。切换到其原有商业模型网格时，两条 RecurDyn 参考之间的 RMS 差为 94.69 N·m；按表格顺序，五种方法与该替代参考相差 93.36、89.23、90.72、91.77、91.49 N·m。[同姿态 CAD 载荷](../../../cpu-bezier/boundary/pose-loads.csv) · [同姿态网格结果](pose-loads.csv) · [周期统计、输入与输出校验和](cycle.json) · [商业模型设置](../../../cpu-foundation/reducer-physics/README.md)

**工程意义。** 在动态力矩 RMS 差约为 36 N·m 的三种配置中，固定 96 格 CAD 用时最短。与每边 5 段和 6 段的局部网格相比，运行时间分别减少 38.8% 和 56.9%。普通积分 CAD 与每边 6 段的网格在同姿态上取得很接近的误差（8.76、8.73 N·m），但更便宜的普通积分在运动过程中有更大的力矩 RMS 差。启动峰值也仍有偏差，RecurDyn 为 509.32 N·m，固定 96 格 CAD 为 433.84 N·m，两档网格分别为 429.01、428.25 N·m。固定 96 格 CAD 与每边 6 段网格的时程彼此相差 7.72 N·m RMS，最大逐帧差达 103.08 N·m。

![一个输出轴转动周期的实测墙钟与力矩差异](cycle.png)

**具体省下的运算。** 六节点曲面由二次形函数确定。此实现先展开子片，缓存每个齿轮的局部扇区，再在当前姿态下对两个局部闭合实体做布尔求交、拆分连通区，并在交界三角面上累加压力合力和一阶矩。CAD 也查找相啮合的区域，沿用预编译曲面的参数域、裁剪边界和求积数据，直接对候选曲面上的接触贡献积分，省去逐次构造局部交体边界的步骤。高阶接触使用线性碰撞代理有文献先例，本对照测量的是本仓库的刚体接触实现。[局部网格实现](../../../../../benchmarks/aes/reducer_local_p2.py) · [CAD 区域积分](../../../../../src/compiled_contact.cpp) · [Ferguson 等，High-Order IPC](https://zferg.us/research/high-order-ipc/)

对这组固定平行轴，局部裁剪可以单独核查。两轴距离为 $d$，对侧齿轮展开网格的最大径向距离为 $R$。把圆周分成 $S=64$ 份，取最接近连心方向的扇区法向 $v$。所有真实交集点沿 $v$ 的坐标至少为 $d\cos(\pi/S)-R$。三角片内的点满足同一个半径上界，交集体心也在该半空间。裁剪面再外退一次完整退出射线的长度和 $10^{-6}$ mm 的保护距离，即可保留求交与射线使用的几何。每个零件最多缓存 64 个扇区。两档网格都用完整实体复查了被拒绝的试探姿态；步长细分由同一个 HHT 积分器处理。[每边 5 段局部查询](local-poses.csv) · [每边 6 段局部查询](local-poses-n6.csv) · [5 段的重试复核](retries.json) · [6 段的重试复核](retries-n6.json)

在 25 个固定姿态上，两档局部网格各自与对应完整实体的区域数逐一相符，力矩最大差分别为 $6.97\times10^{-9}$、$6.68\times10^{-9}$ N·m。在动力学试探姿态上，每边 5 段有 2 次、6 段有 5 次无法从交集体心确定退出距离。以完整实体重算这 7 次，得到相同的失败原因。积分器通过细分时间步完成了全部 1,400 个主步。

**计时口径。** 五种配置使用同一个 Release 可执行文件和固定的四个逻辑 CPU，依次各运行一次。使用相同的预测姿态更新策略、共享罚刚度、材料、最大深度和 HHT 谱半径。墙钟从几何初始化计到求解器退出，包括建立局部索引、积分与写出；两侧均在计时前校验已生成的源资产。STEP 到六节点网格或预编译 CAD 的离线制备时间单列在[原比较](README.md)。网格侧布尔运算调用原生 Manifold，Python 实现压力汇总并与 C++ 交换每个接触区的数据，CAD 直接在 C++ 进程内计算。这是当前实现间的耗时，三轴算例的自由度与通用刚体六自由度须另行区分。

### 复算

从仓库根目录运行。参数中的目录分别为归档的共同输入、已验证的 CAD 部件和从相同 STEP 准备的六节点部件。每次试验指定新的输出目录，防止读入上次的轨迹。

```powershell
cmake -S . -B build/p2-local-cycle-obj -DNC_WITH_OCCT=OFF -DNC_WITH_CPU_MESH=OFF -DNC_WITH_TBB=OFF -DBUILD_TESTING=ON
cmake --build build/p2-local-cycle-obj --target nc_reducer_local --config Release
$exe = 'build/p2-local-cycle-obj/Release/nc_reducer_local.exe'
$scene = 'build/compiled-contact/accepted-cycle/scene/common-200.scene'
$cad = 'build/compiled-contact/validated-parts'
$p2 = 'build/industrial-p2-root'
foreach ($method in 'cad-compiled','cad-boundary','cad-boundary-96') {
    python benchmarks/aes/reducer_local_cycle.py $exe $scene $cad "$p2/run-$method" --method $method
}
foreach ($n in 5,6) {
    python benchmarks/aes/reducer_local_cycle.py $exe $scene $p2 "$p2/run-n$n" --method mesh-p2-local --subdivisions $n
    python benchmarks/aes/reducer_local_p2.py $p2 "$p2/local-n$n.csv" --subdivisions $n
}
python benchmarks/aes/reducer_cycle_comparison.py $scene results/aes/cpu-foundation/reducer-physics/closed-loop.npz "$p2/report" "$p2/run-cad-compiled" "$p2/run-cad-boundary" "$p2/run-cad-boundary-96" "$p2/run-n5" "$p2/run-n6"
```
