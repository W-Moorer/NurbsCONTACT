# M06 两级减速器

输入为四个公开的 STEP 齿轮、三根固定轴线和两级实际啮合。第一级为 24/48 齿直齿轮，第二级为 22/44 齿斜齿轮。输入轴初速 1,800 rpm，输出轴初速 450 rpm。输入端施加随时间变化的转矩，输出端有额定 148 N·m 的制动载荷。三个角位置与角速度均由动力学求解。完整装配、传动方向和第二级齿面放大见[机构图](../../../../results/aes/candidate-curves/models/two-stage-reducer.png)。

四条曲线都取输出齿轮绕其轴心的接触转矩，并保存该轴角速度。全程 5 s，输出周期 0.1 ms，共 50,001 帧。RecurDyn 主对照取已发表到本仓库的 65,732 片 Gmsh 模型。旧的 20,636 片商业模型有另一组响应和耗时。两个模型的文件分别保存在[商业输入包](../../../../results/aes/cpu-foundation/reducer-physics/native-decks.zip)。

**载荷核验。** 输出轴惯量为 (I)，转速为 (omega)，名义转速为 (Omega)，黏性阻尼系数为 (d)，制动转矩为 (T_b)。从 (I\dot\omega=T_c+T_b-d(\omega-\Omega)) 积分得到

\[
\overline T_c=\frac{I[\omega(T)-\omega(0)]-\int_0^T T_b\,dt+d\int_0^T(\omega-\Omega)\,dt}{T}.
\]

右侧可从轴速、载荷与惯量独立计算。检验五秒平均载荷时，工程比较取额定制动转矩的 1%（1.48 N·m）作为容许差。这是本文分析选用的容限。它对瞬时扭矩没有约束，因此峰值、同一时刻的差值及全程 RMS 差均独立报告。RecurDyn 提供跨软件对照；该减速器没有台架瞬时扭矩测量。

**网格与 CAD。** 两套开源引擎的点接触算例使用相同的凸齿块。源曲面上的工作齿廓逐齿验证旋转对称；斜齿沿轴向分片，固定轴线保证只有轴向范围重叠的齿块能发生体积穿入。MuJoCo 使用 PGS 与半隐式 Euler，Drake 使用离散 SAP。两者各自组装原生网格接触力。NurbsCONTACT 从原有四个编译 CAD 零件计算接触，采用 HHT 积分。算例保留各软件的接触定律与求解器设置，跨软件耗时包括几何表示和求解策略两个因素。

## 从相同输入复算

在 server2 的仓库根目录运行下面的准备命令。第二条命令重新导入四个 STEP，生成开源点接触算例实际读取的几何。第一条命令从版本库内的原始输入包重建载荷数组、商业模型和项目模型。

```sh
python benchmarks/aes/robot_comparison/m06/inputs.py build/robot-comparison/m06/published-inputs
python benchmarks/aes/robot_comparison/m06/geometry.py build/robot-comparison/m06/point-mesh --tooth-only
python benchmarks/aes/robot_comparison/m06/timing_spec.py build/robot-comparison/m06/timing-spec.json
python benchmarks/aes/robot_comparison/timing.py build/robot-comparison/m06/timing-spec.json build/robot-comparison/m06/serial
```

计时配置根据主机生成。server2 生成 MuJoCo、Drake、NurbsCONTACT 三项，本机 Windows 只生成 RecurDyn 项。准备好的商业模型可在本机复用。商业求解器从 `PATH_RECURDYN` 的 Solver 目录定位。两台机器分别保存耗时和硬件信息。
