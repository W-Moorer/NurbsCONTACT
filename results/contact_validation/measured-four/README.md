# 六组公开实测与四套接触仿真的逐记录对照

新增的[偏心球面凸轮与机器人插销实测对照](extensions/README.md)包含凸轮的四软件整圈力响应、六节点曲面三角形几何对照和独立机器人腕力矩记录。后续实验的[替代数据筛选](extensions/README.md#替代数据筛选)列出可用于四软件比较的观测量和建模条件。Brunskill 轮轨超声面积算例已退出论文验证集，原计算保留归档。

每个主表均保留实验观测、NurbsCONTACT、MuJoCo、Drake 和 RecurDyn 的输出。独立记录按编号对应，运动响应按采集时间对应，齿轮与轴承按编码器角度对应。所有主表使用实验原来的零点，未按预测峰值做平移。误差随量纲给出，RMSE 越小表示对该观测的均方根偏差越小。完整数值见 [scores.json](scores.json)。

| 实验 | 共同输入与观测输出 | 成对数据与曲线 |
|---|---|---|
| NASA 28/28 齿轮台架 | 4 组转速和轴扭矩。逐齿比较应变反推的法向载荷，横轴为齿轮展角 | [实验点和四组预测，N](nasa-tooth-load-N.csv) · [四个工况](experimental-gears.png) · [7b 半步长复算](nasa-7b-half-step-N.csv) |
| MIT 机器人平面推块 | 3 条真实推杆轨迹。比较物块平面位移、绕竖轴转角和推杆平面力幅值 | [默认支撑数据](mit-push-curves.csv) · [响应图](experimental-pushing.png) · [统一四点支撑数据](mit-four-supports.csv) · [对应响应图](experimental-pushing-equal-support.png) |
| I.AM. Panda 碰撞 | 50 次撞击的质量矩阵、雅可比和初始关节速度。比较法向分离速度，10 次标定、40 次评分 | [实验与预测，mm/s](panda-exit-mm-s.csv) · [撞击图右](experimental-impacts.png) |
| 钢球撞梁 | 27 个入射速度。比较首次电接触脉冲持续时间 | [实验与预测，µs](beam-duration-us.csv) · [撞击图左](experimental-impacts.png) |
| GAUGE 斜板 | 各试次的初始状态和斜面姿态。比较木、塑料、金属三种滑块在板坐标系中的切向位置，44 条留出轨迹 | [逐采样位置，mm](gauge-positions-mm.csv) · [逐试次 RMSE](gauge-trial-rmse-mm.csv) · [三种材料的首条留出轨迹](experimental-sliding.png) |
| NREL GB2 风电齿轮箱 | 实测轴扭矩和两支轮缘位移计驱动双排局部模型。比较迎风排份额与独立应变桥推算的份额，1 条标定、3 条留出 | [逐编码器角度的份额，%](gb2-conditional-row-share.csv) · [留出曲线](experimental-gb2.png) · [桥路与位移通道](gb2-encoder-bridge.csv) |

## 可检验的工程结论

- **齿轮失载。** 四个工况依次是 2000 rpm / 33.73 N·m、4000 / 11.48、6000 / 33.73、6000 / 67.46。NurbsCONTACT 的单齿载荷 RMSE 为 64.26、207.24、180.08、83.48 N。主设置下 RecurDyn 四次误差都更低。7b 在 19.83°、20.53°、21.23° 和 22.00° 四个原始测点为零，我们分别给出约 452、429、315 和 140 N。用同一时间窗重算，脱开期间样本保留零载荷。各条件保留 53、109、165、165 个完整齿啮合窗口，再在实测角度取均值。重复啮合来自同一次仿真，实验数据取自论文图 7 的离散点。[NASA 台架与实验方法](https://ntrs.nasa.gov/citations/19910013253)
- **支撑位置决定转动预测。** MIT 的工件为 90 × 90 × 13 mm。在原生整面网格支撑下，正向推块的转角 RMSE 为 MuJoCo 16.82°、Drake 5.94°、RecurDyn 17.29°。三者改用与 CAD 相同的四个支撑位置后，分别为 1.02°、1.76°、1.42°，CAD 为 1.69°。支持位置固定在两个面内方向的 ±45/√3 mm，保留各软件原生接触响应。四个位置只是物理支撑的建模假设，实验没有测压力足迹。三条轨迹来自同一方块，推杆方向和落点不同。[实验数据与几何](https://web.mit.edu/mcube/push-dataset/index.html) · [采集论文](https://arxiv.org/abs/1604.04038)
- **碰撞标定应对齐可观测物理量。** Panda 只验证法向速度。各记录用法向雅可比与七关节惯性矩阵得到等效质量，独立保留作者碰撞前后拟合的速度。10 条记录识别出恢复系数 0.160512。用相同的物理恢复系数，四套程序在 40 条留出记录上的误差约 4.53–4.55 mm/s，直接用常恢复系数计算为 4.54 mm/s。在 RecurDyn 中直接照搬 CAD 阻尼数值则为 13.69 mm/s。此项测量无法区分复杂接触几何的精度。[I.AM. v4 数据与工具模型](https://doi.org/10.4121/21655631.v4)
- **撞梁与斜板适合检验基本响应。** 钢球数据来自论文图 17 的 27 个实验点。CAD 与 RecurDyn 采用 Hertz 弹性，原生开源接触使用固定 2 m/s 对应的等效线性刚度，另附两种开源引擎用共用接触律的控制列。斜板沿用每种材料前 5 次识别的动摩擦系数。去除用于估算初速的前两个样本后，每条轨迹先算 RMSE，再对 44 条等权平均。[撞梁实验](https://doi.org/10.1177/1687814016668089) · [GAUGE 数据](https://huggingface.co/datasets/InternRobotics/GAUGE-Dataset) · [GAUGE 数据版本和文件校验值](../sources.json)
- **风电行星轮的分排偏载。** GB2 的实验量为两排顶部应变桥的滚子通过幅值比例。每排取 25% 和 75% 两通道的平均幅值。共同的桥路比例系数在相除时抵消，将该比例解释为载荷份额依赖两排相同的应变到载荷灵敏度。以 09:37 的零俯仰力矩记录确定轮缘差动位移到支撑高度差的线性关系，然后冻结。在另两条零俯仰和一条 −300 kN·m 记录上，常数份额预测的 RMSE 为 6.70 个百分点，四套局部模型为 1.09–1.10 个百分点。各软件使用同一实测变形输入，实验支持分排趋势的条件预测。整机从外载独立预测轮缘变形，以及滚子绝对载荷的验证，仍需独立观测。[GB2 原始台架文件](https://data.nlr.gov/submissions/45) · [Keller 等，测量方法 §4.2](https://wes.copernicus.org/articles/3/947/2018/) · [Guo 等，台架质量、几何与支撑刚度](https://docs.nlr.gov/docs/fy12osti/55968.pdf)

## 计算与重建

NurbsCONTACT、MuJoCo 3.4.0 和 Drake 1.58.0 在 server2 运行。RecurDyn 2023 在 Windows 单核串行运行。不同机器的运行时间不参与本次评分。运行目录为 server2 的 `~/NurbsCONTACT/runs/measured-20261202` 和本地的 `build/measured-four`。原始商业结果保留为 RPLT，表中商业曲线取自求解成功的输出文件。远端可执行文件 SHA-256 如下。

| 文件 | SHA-256 |
|---|---|
| nc_contact | `61fdf3dd511aeb960a0da21f613d4f3f3ae366df1a4232eed811abb3589a5243` |
| nc_gears | `27e52fe026dbc23b79f6a6009c8e6edddd4ed30fc039c515d5ae7ddcd64d469d` |

各仿真及数据归约入口均在 [measured_four](../../../benchmarks/contact_validation/measured_four) 下。

1. **Panda、钢球和斜板。** `panda.py prepare` 校验原始 HDF5，产生 [输入](panda-inputs.json) 和 [独立测量](panda-observations.json)。`panda.py cad`、`open_impact.py --builtin` 和 `commercial.py` 生成逐时刻间隙与速度。商业 Panda 主对照使用 `--matched-restitution`。用 `collect.py` 插值计算首次进入与退出零间隙的时刻。撞梁 CAD 使用已发布的 [场景](../beam/scenes)，步长 1 µs，时长 0.5 ms。GAUGE 的 CAD 逐试次使用[场景](../scenes)和 0.2 ms 步长，随后 `slide.py` 按各自的实测帧取样。
2. **NASA。** `nasa_geometry.py` 从两个 STEP 件各导出一个凸工作齿，再复制到对应的 28 个齿位。MuJoCo 和 Drake 以原生凸网格接触求力。RecurDyn 以原生三角面组进行接触，按奇偶齿分别提取横截面合力。CAD 保留随位置变化的齿对柔度，三套基线使用均匀接触参数，名义节圆刚度均取 67.5 MN/m。该参数借用已发表 DANST 静态参考标定，未用本次动态实验曲线逐工况重拟合。[齿形修正与标定历史](../../gears/experimental/revised/README.md)

   CAD 命令参数为 `nc_gears experiment rig28-flex MODELS 0 RPM TORQUE 0.000001 0.12 67500000 0.1 PREFIX 1`。开源入口为 `nasa_open.py ENGINE MESH_DIR OUT --duration .12 --dt .000005`，商业入口为 `nasa_commercial.py MESH_DIR OUT --duration .12 --dt .00002`。用最后 0.06 s，固定原始编码器零点和 20° 压力角，按齿号构造展角，截断进入或离开统计时段的不完整齿次。四套模型均保留轴的转动自由度，比较齿面接触的传力。MuJoCo 主结果采用 PGS 和 libccd，每个取样步检查四个转子的力矩平衡。

   7b 将各自步长减半后，四套结果对实测的 RMSE 依次为 207.32、273.12、265.13、203.62 N。原步长与半步长在同一实测展角上的波形差依次为 0.31、5.28、80.35、70.44 N RMS。CAD 在该分辨率区间继续细化几乎不改变结果，未能解释实验的失载。Drake 与 RecurDyn 的力曲线对步长仍敏感，主表中两者的数值应与这项复核一起解读。
3. **MIT。** `push.py prepare` 用真实时间戳统一观测窗口，以工件初始姿态建立参考系。三个文件的名称和 SHA-256 见 [drive.json](push-inputs/drive.json)。拟合直线导轨的最大驱动位置偏差均小于 0.033 mm。各软件读取同一导轨和物块参数，预测输出为位移、转角及推杆平面力。`push.py` 在 server2 运行，`push_commercial.py` 在 Windows 运行。两个入口的 `--pads` 均可生成对照组。四点坐标相同，各引擎的接触几何、阻尼与摩擦正则化仍各自实现。
4. **GB2。** `gb2.py` 从 100 Hz TDMS 通道取滚子通过幅值，按原始轴编码器每 15° 分箱。`gb2_rows.py identify` 只用第一条零俯仰记录拟合两个系数，[记录标记及输入](gb2-row-inputs.json)可追溯到[文件与通道](gb2-acquisition.json)。四套程序各自积分一个自由径向位移和两排单边支撑，计算两转，按第二转同一角度输出，核验两排合力相对给定总载的偏差小于 1.5%。

原始计算输出汇集后，从仓库根目录运行 `python benchmarks/contact_validation/measured_four/report.py build/measured-four --gears`，重建主表、误差和图片。钢球/Panda 的散点对应不同撞击，NASA 的散点来自论文图，MIT 的黑线对应传感器的时间响应。源图的数字化精度和传感器重复性均应计入对小差异的解释。
