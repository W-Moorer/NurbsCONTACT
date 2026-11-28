# 复用粗筛时的同姿态载荷复现

论文对照复核。Elandt 等算法 1 已从当前姿态确定性地重建接触面。这里量化的是本项目中缓存窗口造成的误差和修复成本。[论文算法](https://arxiv.org/pdf/1904.11433) · [对照总表](../README.md)

缓存上一步的最近特征可加速连续几何查询，接触边界上的自适应积分也有先例。在项目已有自适应方法中，上一步找到的内部弦还会决定积分窗口。在二级第 16 步，保持当前几何、四个面组和第 12 阶规则相同，只交换前向和反向历史产生的窗口，轴力矩随窗口从 278.241 变为 282.482 N·m。该交叉试验把窗口引入的偏差从积分阶次及面组变化中分离了出来。[窗口和逐组原始数据](../../cpu-bezier/boundary/window-exchange/README.md) · [Lin 和 Canny 的连续距离查询](https://web.stanford.edu/class/cs277/resources/papers/Lin1991.pdf) · [Duong 等的边界自适应接触积分](https://arxiv.org/abs/1712.01179)

新增选项 `--method cad-boundary --cubature pose-adaptive`。相对位姿的位移与转角通过包围盒检验时，继续使用带余量的候选叶对。按当前位姿重新进行盒重叠、方向及深度检验。对留下的候选按得分、侧别、采样点和曲面块编号排序，重新搜索见证点、构造连通分组和局部积分窗口。上一帧的见证点、连接路径和阻挡点不参与本帧决策。几何离散、共享弹性模型和自适应停止阈值均与消融相同。启动全新的接触查询器构成冷对照，预编译零件在同一进程内复用。

## 留出验证

从冻结四线程 CAD 五秒轨迹按预定步号 3073、21229、36283 各取连续八步，两级共 48 个姿态。每种方法使用完全相同的几何、姿态和载荷参数，四线程、10 N 及 0.5 N·m 内部停止阈值。执行两轮，按级及轮次调换配置顺序。左右两个方向都完成全部回放。新方法的八个载荷输出、面组在前向、逆向和冷启动间逐值相同。原自适应方法的同姿态轴矩最大正逆差为 4.71961 N·m。[位姿与源轨迹指纹](poses.json) · [两轮逐步结果](runs.json)

在预定的每段第五步另用原 STEP 求交和压力积分计算参照，两级共六个姿态。表中是前向同姿态轴矩绝对差。独立参照用于评价既定力律下的几何近似。

| 方法 | 区数相符 | 轴矩误差中位数（N·m） | 最大误差（N·m） |
| --- | ---: | ---: | ---: |
| 冻结网格 OBB | 4/6 | 13.529 | 89.125 |
| 冻结预编译 CAD | 5/6 | 3.943 | 64.028 |
| 已有边界补搜和自适应积分 | 6/6 | 0.109 | 0.896 |
| 本文按姿态重建窗口 | 6/6 | 0.076 | 0.789 |

冻结基线到新方法的总差还包含已有边界补搜及积分改进。最后两行隔离本次修改。六帧不足以估计全轨迹的最坏物理误差。[独立 STEP 计算](step-reference.json) · [网格](mesh.json) · [预编译 CAD](cad.json) · [逐帧差值与工作量](audit.json)

在这 48 个主步，两方向的粗筛缓存均未命中。为验证命中时的行为，再将六段相邻姿态的平移量和绕固定轴的角增量各等分 32 份，取第 0 至第 6 份，共 42 个小运动姿态。前向新模式的 84 次方向查询只有 17 次重建，另 67 次复用。每步冷启动需重建 84 次。两种结果仍逐值相同。单轮查询累计耗时分别为 1.771 s 和 2.342 s，期间主机也运行其他验证。稳定的工作量证据是减少了 67 次重建。[小运动输入](small-poses.json) · [逐次结果](small-runs.json)

在完整求解入口上以相同预测器、时间步 0.1 ms 和载荷跑过前 50 ms。两种自适应模式均接受 500 步且没有步长细分；在 2,062 次粗筛方向查询中均命中 58 次。新模式实测在线 36.31 s，旧模式 34.77 s，各一次。两条演化轨迹最大输出角差为 $1.12\times10^{-5}$ rad。这一短程实验验证了选项可以参与闭环求解；五秒时间及全程动态精度仍使用冻结基线单列。[闭环统计和输出角、两级载荷](audit.json)

两次闭环的完整逐步响应、统计 CSV、程序与场景指纹和调用参数保存在[原始记录压缩包](runtime.zip)。

## English description of the measured result

We distinguish temporal coherence in candidate discovery from history dependence in pressure integration. Swapping only the integration windows at a fixed reducer pose changed shaft torque by 4.24 N·m. We retain padded broad-phase candidates but reconstruct the witnesses, connectivity, and integration windows from the current pose. Across 48 held-out poses, forward, reverse, and cold evaluations produced identical reported wrenches, whereas the preceding adaptive rule exhibited a 4.72 N·m order-dependent difference. In a separate small-motion replay the method avoided 67 of 84 broad-phase rebuilds while reproducing cold evaluation. A 500-step closed-loop check took 36.31 s versus 34.77 s for the preceding rule.

## 复现

独立构建使用 Visual Studio 2022、Release、OpenMP 和 oneTBB。零件从冻结输入包提取。下列命令从仓库根执行。`$probe` 是 nc_compiled_poses，`$cad` 和 `$mesh` 是冻结姿态程序，`$step` 是原 STEP 对照程序。验证器比较两个基线程序与零件的原始 SHA-256；结果内也保存实验程序指纹。

~~~powershell
$f = 'results/aes/contact-research/pose-local'
$s = 'benchmarks/aes/cpu_pose_local.py'
python $s measure $probe $parts "$f/poses.json" build/pose-runs.json --rounds 2
python $s reference $step $solids "$f/poses.json" build/pose-step.json
python $s substeps "$f/poses.json" build/small-poses.json
python $s measure $probe $parts build/small-poses.json build/small-runs.json --rounds 1
python benchmarks/aes/cpu_boundary_replay.py "$f/poses.json" $cad $parts cad-compiled build/pose-cad.json
python benchmarks/aes/cpu_boundary_replay.py "$f/poses.json" $mesh $parts mesh-obb build/pose-mesh.json
$env:OMP_NUM_THREADS='4'
foreach ($mode in 'adaptive','pose-adaptive') {
  & $runtime $scene 0 0.0001 0.05 1 "build/runtime-$mode" --method cad-boundary --cubature $mode --force-tol-n 10 --moment-tol-nm 0.5 --solver penalty --penalty-stiffness shared --geometry-update predictor --spectral-radius 0
}
python benchmarks/aes/check_pose_local.py $f build build/pose-audit.json
~~~
