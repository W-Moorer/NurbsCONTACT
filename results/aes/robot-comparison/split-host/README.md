# 四个机构的 CAD 与网格接触动力学对照

[四页机构图和响应曲线](mechanisms-and-responses.pdf)每页展示一套机构、影响响应的接触细节，以及四套程序独立积分得到的响应。[完整计时表](timing.md)列出每个机构与软件的整次运行中位数、范围和次数。

九张[机构视图](models)使用 server2 上的 Blender 5.2.2 LTS 渲染。Moveo 同时显示整臂、腕部和轴承剖视。NIST 放大入口倒角。OpenQDD 移去外壳显示三条行星支路。M06 采用 0.112 s 的轴角，分别放大第一级直齿和第二级斜齿啮合处。

要自行挑选曲线，可直接打开每个机构的四软件并排 CSV。首列是采样时间，随后四列为同一个工程输出，字段名包含单位。[Moveo](comparison-csv/moveo.csv) · [NIST](comparison-csv/nist.csv) · [OpenQDD](comparison-csv/openqdd.csv) · [M06](comparison-csv/m06.csv)

## 四条曲线在同一时刻相差多少

四个机构都出现了明显的响应分歧。下表保留原始相位，在每个采样时刻计算四个结果中最大值与最小值之差，再取全程中位数。最后一列单独比较 CAD 与 RecurDyn，取全程最大绝对差。两列都是软件之间的差值。关于物理精度，Moveo 另有给定圆柱和弹簧模型的独立数值参考解。

| 机构与主输出 | 四软件同刻差值的中位数 | CAD 与 RecurDyn 最大同刻差（发生时刻） |
| --- | ---: | ---: |
| Moveo 工具点位移 | 34.71 µm | 29.70 µm（34.7 ms） |
| NIST 轴向反力 | 0.223 N | 1.129 N（30.5 ms） |
| OpenQDD 行星架扭矩 | 0.925 N·m | 21.81 N·m（27.7 ms） |
| M06 输出轴接触扭矩 | 140.33 N·m | 254.80 N·m（2.4 ms） |

NIST 在 30.5 ms 的销尖深度分别为 0.486、0.498、0.485、0.485 mm，轴向反力却分别为 0.310、1.855、2.750、1.439 N，顺序均为 CAD、MuJoCo、Drake、RecurDyn。OpenQDD 在 27.7 ms 的 CAD 三个行星支路分别传递 −6.62、−7.41、−7.78 N·m，其余三套软件此时各支路均报告零扭矩。此时四套软件已经走到不同轴角，单凭这一帧无法判断是几何检测、力的计算还是此前的运动累积造成分歧。[NIST 原始输出](comparison-csv/nist.csv) · [OpenQDD 轴角及支路原始输出](data)

这些结果支持在 Moveo 上检验指定接触模型的工具点位移，在 NIST 上比对插入事件，在 M06 上核对平均轴端载荷。跨机构的瞬时接触力与力矩精度仍缺独立验证。

| 工程输出 | NurbsCONTACT | MuJoCo | Drake | RecurDyn |
| --- | ---: | ---: | ---: | ---: |
| Moveo 工具点最大位移误差，µm | 0.0515 | 38.67 | 92.79 | 29.65 |
| NIST 销尖首次插入 7 mm，ms | 110.0 | 101.5 | 111.5 | 109.5 |
| NIST 峰值轴向反力，N | 3.021 | 1.855 | 4.226 | 2.753 |
| OpenQDD 锁止行星架绝对峰值扭矩，N·m | 21.811 | 16.199 | 8.036 | 8.987 |
| M06 输出轴五秒平均接触扭矩，N·m | 137.801 | 137.809 | 137.808 | 138.068 |
| M06 输出轴绝对峰值扭矩，N·m | 432.631 | 567.440 | 613.613 | 509.325 |

NurbsCONTACT、MuJoCo 和 Drake 在 server2 运行，商业曲线在本地 Windows 上使用 RecurDyn 2023 独立求解。各引擎共用机构尺寸、输入载荷和报告坐标，接触离散化、法向本构和积分器按下述配置运行。每条曲线保留所有原始采样时刻。表中仅第一行使用独立连续模型作参考。其余行直接报告工程量。跨软件的点对点差值保留原始相位。原始通道、单位、源文件与软件信息见[数据](data)、[来源记录](provenance.json)和[定量结果](metrics.json)。

## 哪个算例支持哪条结论

**Moveo 适合说明已知圆柱配合上保持运动精度能省多少时间。** 在机械臂腕部的两处轴承内放置有 50 µm 径向间隙的轴颈，使偏心载荷反向。运动刚体自由平移和转动，两处轴承通过接触换边承载。参考解用 DOP853 积分连续圆柱与相同弹簧模型。预定要求是工具点全程最大位移差不超过 15 µm、固定几何时步长减半的最大位移变化不超过 3 µm，并且两个轴承均出现正负支承反力。主图中的 MuJoCo 使用其原生网格接触约束和力输出，只有项目的圆柱 CAD 路径在主图四种配置中满足全部要求。[Moveo 曲线](moveo.pdf) · [误差判据](engineering-gates.json) · [BCN3D 原始机械臂](https://github.com/BCN3D/BCN3D-Moveo)

另做了一组控制接触定律的对照。MuJoCo 仍以 32 面网格检碰，并用 RK4 独立积分，两个轴承各保留最深接触点，施加与 CAD 相同的线性弹簧。此时它的最大位移误差降到 4.45 µm，固定网格减半步长后的最大变化为 1.13 µm，两个轴承都正确换边。CAD 的对应两数为 0.0515 和 0.0400 µm。在相同工程门槛下，MuJoCo 的三次整程中位数为 0.8183 s，CAD 为 0.0592 s，耗时比为 **13.82**。两条路径的语言、回调和积分器也有差异，这个比值适用于所测完整实现。新进程启动开销在这种 40 ms 短算例中占有分量。[匹配弹簧的原始响应](data/supplement-moveo-mujoco-matched.csv.gz) · [重复计时](timing-summary.csv)

**Moveo 单个轴承的力可以在其自身姿态上检验。** 目标模型为半径 3.95 mm 的圆柱轴颈、最小孔半径 4 mm、每个轴承一根刚度 200,000 N/m 的无阻尼径向弹簧。在任一固定高度，包住整个轴颈的无限圆柱截得椭圆，其半长轴为轴颈半径除以轴线单位向量竖直分量的绝对值。轴线到孔轴的水平偏移向量随高度线性变化，其长度在轴承两个端面之一达到最大。将该最大偏移与椭圆半长轴相加，再减去最小孔半径，得到径向穿入上界。轴颈两端和孔口的倒角都只会减小实际穿入。由此，每个轴承横向力的绝对值至多为刚度乘以穿入上界的正部。

按每套程序自己的质心和四元数，逐一代入两个轴承、401 个时刻。CAD 和独立参考解各自的 802 个读数均满足上界。原生 MuJoCo 在 26.8 ms 的上轴承读数为 5.211 N，连续模型上界为 0.382 N。Drake 在 26.9 ms 的对应数值为 30.574 N 和 5.461 N。RecurDyn 最大超出量为 0.163 N。MuJoCo 改用每轴承一根匹配弹簧后，最大超出量从 4.829 N 降至 0.302 N。超过上界给出了该姿态相对指定连续弹簧模型的力误差下界。满足上界只验证一项必要条件。真实轴承的载荷仍需独立测量；各软件原生接触定律另有各自的验证问题。[逐姿态上界复算脚本](../../../../benchmarks/aes/robot_comparison/moveo/force_bound.py) · [原始姿态和反力](data)

**NIST 适合说明装配时刻和受力可以分别检验。** 对 0.30 mm 横向偏移、1° 倾角的 4 mm 方销，四套软件都预测能在 140 ms 内插入 7 mm。CAD 与 RecurDyn 的过线时刻仅相差一个采样周期，即 0.5 ms。两者峰值反力相差 0.269 N，超过本研究预设的 0.25 N 比较尺度。140 ms 的最终深度分别为 10.42、13.30、10.33 和 11.46 mm，顺序同表。运动体保留六个自由度。CAD 使用从公开几何恢复的平面和倒角，三种外部软件使用网格。NIST 公布了任务板几何，本文的加载、柔顺性与初始偏差属于仿真工况。[NIST 曲线](nist.pdf) · [数值细化记录](refinement.json) · [NIST 任务板](https://www.nist.gov/el/intelligent-systems-division-73500/robotic-grasping-and-manipulation-assembly/assembly)

**OpenQDD 说明齿面接触的峰值仍有显著模型依赖。** 锁止内齿圈与行星架，通过太阳轮施加幅值 0.12 N·m、周期 40 ms 的正弦输入，四根转轴独立积分。每条曲线都由三个行星销支路的力矩求和。RecurDyn 中三根销轴的平面反力分别与各行星所受接触合力平衡，最大残差为 2.85 × 10⁻¹⁴ N 以下。MuJoCo 的刚性三角面片固定在节圆半径处的无质量子坐标系上，所有网格顶点及总惯量在非零姿态逐项核对。这一处理令轴心处退化的接触正则化权重恢复为正值。Drake 使用水弹性网格和 SAP。[OpenQDD 曲线](openqdd.pdf) · [原始执行器](https://github.com/aaedmusa/OpenQDD-V1) · [MuJoCo 质量权重实现](https://github.com/google-deepmind/mujoco/blob/3.4.0/src/engine/engine_setconst.c)

图中标为 **NurbsCONTACT (sections)** 的曲线使用本项目新增的平行轴齿面算法。它在原始 STEP 上截取 9 个横截面，每齿在周向取 32 条射线。在线按极坐标齿面近似法向穿入，每个连通承载区取最大穿入，使用项目的 HHT 积分。32 增至 64 条射线、9 增至 17 个截面后，绝对峰值从 21.81 增至 24.20 N·m，同一时刻最大变化达 19.41 N·m。单独把时间步从 100 减至 50 µs 时，绝对峰值为 21.20 N·m。该方法能给出完整的反转载荷时程。加密造成的变化说明，瞬时峰值尚未达到网格无关性。[加密数据摘要](refinement.json)

通用裁剪曲面路径使用同一工作齿带和 HHT。它接受了 401 个目标样本中的 109 个，最后时刻为 10.8 ms。太阳轮与第三行星的求交在下一步出现微小边和自交警告。把该步分成更小区间后仍可复现。两次运行分别历时 277.42 s 和 305.30 s。失败轨迹单独保存。[失败姿态及内核诊断](clean-replay.json) · [已接受的 109 个样本](diagnostics/openqdd-general-partial.csv.gz)

**M06 适合区分平均传动载荷和瞬时齿面冲击。** 本例用四个真实的编译 CAD 零件计算两级啮合。RecurDyn 使用 65,732 片的商业模型，MuJoCo 与 Drake 使用相同的凸齿块。五秒内四套软件的平均扭矩相差不到 0.27 N·m。用轴端转速变化、制动载荷与阻尼独立计算角冲量后，四个平均接触扭矩都通过 1.48 N·m 的平衡门槛。达到相同的平均载荷平衡门槛时，server2 上 MuJoCo 用 4.85 s、Drake 用 16.59 s、CAD 用 82.38 s。只求周期均值时，已测的网格配置更省时。[M06 曲线](m06.pdf) · [轴端平衡残差](engineering-gates.json)

以 RecurDyn 为跨软件对照，CAD、MuJoCo 和 Drake 的全程同刻扭矩 RMS 差分别为 42.21、98.17 和 97.90 N·m。把 CAD 内部步长从 100 减至 50 µs 后，峰值从 432.63 变为 511.44 N·m。后者接近商业峰值，但加密也让同刻扭矩最多变化 174.36 N·m。该例适合报告跨软件一致性及步长敏感性。瞬时载荷精度仍缺台架力矩真值。[逐项差异](metrics.json) · [步长对照](refinement.json)

## 时间、几何和复算

完整用时以墙钟秒计，从启动适配器进程一直计到导出原始响应。server2 的三套引擎绑定相同逻辑 CPU。RecurDyn 独占本机一个逻辑 CPU。两台主机的硬件不同，同主机的耗时比与商业软件的绝对耗时分开报告。首次 M06 商业求解器进程用时 2,102.56 s，写出 50,001 个样本，外部读取和导出另用 2.95 s。首次 OpenQDD 商业求解器进程用时 559.72 s。[整次计时表](timing.md) · [原生阶段耗时](phase-timing.csv)

共记录 49 次独立的启动到导出计时，其中 3 次来自 Moveo 的匹配弹簧补充对照。M06 的两次 RecurDyn 完整计时为 1,070.77 和 1,856.87 s，导出的时程文件 SHA-256 相同。OpenQDD 对应为 567.00 和 598.45 s。这两项的整程统计各有两个观测值，解读商业软件效率时应同时看范围。[逐次记录](timing-records.jsonl)

另在 server2 的新目录中，从已缓存的作者源文件重新生成几何。所有准备步骤绑定同一个逻辑 CPU，每项均单独计时。下载与软件安装不计入。商业模型沿用已准备的原生输入，商业软件从原始 CAD 建模所需的人工工时或冷启动总耗时没有实测值。[server2 准备用时及输入一致性](preparation-server2.json)

| 机构 | 从源文件到碰撞输入的实测用时 | 验证结果 |
| --- | --- | --- |
| Moveo | 共同提取装配和工作尺寸 1.248 s | 基准轴承跨距、工具点坐标逐值相同。运行时构建的网格已包括在相应的整次时钟内。 |
| NIST | 从官方文件同时生成 OBJ 和平面 STEP 用 1.083 s，五份 CAD 文件再编译约 0.075 s | 五个 OBJ 统一换行符后文本相同。五个编译 CAD 文件逐字节相同。联合生成阶段内，网格导出用 0.0045 s，平面合并和 STEP 导出用 0.624 s。 |
| OpenQDD | 拆解源装配 17.479 s，注册 1.850 s，生成网格和公用配置 0.978 s，CAD 截面表另用 93.829 s | 五份 CAD 截面表的半径和装配相位逐值相同。重建网格的最大顶点变化为 6.03 µm。重新运行后，MuJoCo 和 Drake 的同刻载荷最大变化分别为 0.00174 和 0.000253 N·m。 |
| M06 | 四份 CAD 编译合计 7.079 s，凸齿块生成 2.350 s | 四份编译 CAD 与实际运行输入逐字节相同。全部 14 份凸齿块的顶点坐标逐值相同。 |

以 M06 的平均载荷平衡门槛为例，一次几何准备加一次完整运行的估算为 CAD 89.46 s、MuJoCo 7.20 s、Drake 18.94 s。这里将各表示独立的几何准备墙钟加到完整仿真的中位数上。Moveo 的 13.82 倍适用于复用模型。若从作者装配重新开始，在两条路径上各加 1.248 s 后，单次成本约为 1.31 s 和 2.07 s，耗时比约为 1.58。批量工况能摊薄这笔共同准备开销。

四组 CAD 结果还从 Git 提交 `87f96c8` 导出的源码单独构建后复算。NIST、OpenQDD 和 M06 逐列数值一致。Moveo 的 C++ 原始输出与再导出的 CSV 最大数值差为 4.98 × 10⁻¹⁴ 以下。项目在 Moveo 使用解析圆柱，在 NIST 使用平面专用路径，在 OpenQDD 使用固定轴截面，在 M06 使用编译曲面接触。这些结果各自对应上述几何条件。[独立构建核验](clean-replay.json) · [复算入口](../../../../benchmarks/aes/robot_comparison/README.md)

## English figure captions

**Moveo wrist.** An eccentric load reverses over 40 ms while a free wrist pin moves within two bearings with 50 µm radial clearance. The panels show tool displacement along the load axis and the signed force at the upper bearing. The MuJoCo trace uses its native mesh constraints. The matched-spring control is reported separately.

**NIST peg insertion.** A compliant wrist approaches the square bore with a 0.30 mm lateral offset and a 1° tilt. Axial contact force and insertion depth are sampled every 0.5 ms. All four methods reach 7 mm, with different transient forces and final insertion depths.

**OpenQDD planetary actuator.** A sinusoidal motor torque drives the sun gear against a locked carrier and fixed ring. The two panels show the resultant carrier torque and the contribution from the first planet pin. The NurbsCONTACT trace uses nine transverse STEP sections per gear. The general trimmed-surface solve stopped at 10.8 ms.

**M06 two-stage reducer.** Four gears transmit a time-dependent braking load through a spur stage and a helical stage. The panels show the signed contact torque about the output shaft over five seconds and during a 25 ms interval after braking begins. All traces retain their native phase.
