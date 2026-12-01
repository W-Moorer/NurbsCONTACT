# 接触动力学算例筛选手册

[英文图册 PDF](atlas.pdf) · [各软件误差表](comparison.csv) · [逐例审核记录](audit.json) · [计算与绘图源码](../../../benchmarks/aes/candidate_curves/)

图册收录 25 个闭环动力学算例，涉及 16 种装配，每种 1–3 个工况。每页上半部依次展示 Blender 渲染的整机、运动姿态和关键接触局部。下半部给出同一物理量的完整时程、相对参考值的带符号差和局部放大。「响应图」可单独用于英文稿件。全程误差包含未接触的时段，分析瞬时擦碰时还应读接触持续时间和角冲量。

## 建议先看哪些

| 论文要回答的问题 | 算例 | 可以从结果读出什么 |
|---|---|---|
| 能否长期正确接触、脱离？ | L01、M01 | L01 取已发表的单侧振子方程，50 周期共 100 次接触状态切换；M01 用解析半正弦力对照项目、MuJoCo、Drake 和 RecurDyn。 |
| 漏掉短时支撑会改变工程判断吗？ | F01 | 自由摇座次支点短时承载。20 ms 单个端点步给出正的俯仰角冲量，事件细化和独立参考均给出负值。 |
| 原始 CAD 对高阶曲面单元是否占优？ | B01、B02、B03 | 原始曲面与能精确表示它的二次三角形共用事件搜索，在这些工况给出数值上一致的载荷。B02 显示，找到擦碰和算准其峰值需要分别考核。 |
| 机构反向或存在多个接触时能否算准同一处的力？ | P05、P06、P14 | 滑台向两个方向起动都观察同一个右限位。压机测量右颚法向力，回弹时模型也允许两颚相互接触。 |
| 软件间的差异有多少来自接触力律？ | M03、M05 | 十二球列记录末端力，六站凸轮记录末级位移。MuJoCo 同时给出匹配线性弹簧和用单对质量标定的原生约束两条实际曲线。 |
| 工业系统会不会给出不同排序？ | M06 | 两级直齿–斜齿减速器对比输出轴接触力矩。5 s 内相对 RecurDyn 的 RMS 差为 CAD Bézier 42.16 N·m、平网格 29.14 N·m。该商业参考也是仿真。 |

L01 的方程和周期来自 Junca 与 Rousselet。本文取单位质量、单位初始振幅和 0.1 的单侧刚度，从压缩端静止释放。[发表文献](https://doi.org/10.1007/978-3-540-89105-5_15) · [作者的期刊论文](https://doi.org/10.1093/imamat/hxq045)

## 算例和逐项数据

「全程最大差」取项目主曲线在公共输出时刻相对该页参考的最大绝对差。B 取 CAD 事件方法，F 取事件 HHT，M06 取 CAD Bézier。参考峰是输出网格上绝对值最大的样本。B、F 的元数据另存连续积分寻得的极值。

| ID | 装配与工况 | 观察量 | 参考峰（绝对值） | 项目全程最大差 | 资料 |
|---|---|---|---:|---:|---|
| L01 | 已发表的单侧弹簧振子 | 单侧弹簧力 (N) | 0.1 | 2.193e-05 | [模型](models/unilateral-oscillator.png) · [响应图](curves/L01.pdf) · [时程](cases/L01.csv) · [参数与证据](cases/L01.json) |
| M01 | 导向球撞平面 | 法向力 (N) | 31.816 | 0.01288 | [模型](models/sphere-plane.png) · [响应图](curves/M01.pdf) · [时程](cases/M01.csv) · [参数与证据](cases/M01.json) |
| M02 | 双球对撞 | 法向力 (N) | 22.495 | 0.0181 | [模型](models/guided-balls.png) · [响应图](curves/M02.pdf) · [时程](cases/M02.csv) · [参数与证据](cases/M02.json) |
| F01 | 带裁剪双支点的自由摇座 | 质心俯仰力矩 (N·m) | 1.4261 | 0.003086 | [模型](models/free-rocker.png) · [响应图](curves/F01.pdf) · [时程](cases/F01.csv) · [参数与证据](cases/F01.json) |
| B01 | 三脚设备底座 · 偏置限位 | 限位反力 (N) | 95.448 | 0.07895 | [模型](models/equipment-base.png) · [响应图](curves/B01.pdf) · [时程](cases/B01.csv) · [参数与证据](cases/B01.json) |
| B02 | 三脚设备底座 · 临界擦碰 | 限位反力 (N) | 0.30825 | 0.1478 | [模型](models/equipment-base-grazing.png) · [响应图](curves/B02.pdf) · [时程](cases/B02.csv) · [参数与证据](cases/B02.json) |
| B03 | 三脚设备底座 · 对侧限位 | 限位反力 (N) | 121.01 | 1.412 | [模型](models/equipment-base-opposite.png) · [响应图](curves/B03.pdf) · [时程](cases/B03.csv) · [参数与证据](cases/B03.json) |
| M03 | 十二球传力链 | 右限位力 (N) | 16.437 | 0.01014 | [模型](models/ball-train.png) · [响应图](curves/M03.pdf) · [时程](cases/M03.csv) · [参数与证据](cases/M03.json) |
| M04 | 偏心凸轮与平底从动件 | 法向力 (N) | 10.274 | 0.105 | [模型](models/eccentric-cam.png) · [响应图](curves/M04.pdf) · [时程](cases/M04.csv) · [参数与证据](cases/M04.json) |
| M05 | 六站弹簧耦合凸轮组 | 末级从动件位移 (mm) | 45.9 | 0.01026 | [模型](models/cam-array.png) · [响应图](curves/M05.pdf) · [时程](cases/M05.csv) · [参数与证据](cases/M05.json) |
| M06 | 两级共轴减速器 | 输出轴接触力矩 (N·m) | 509.32 | 264.4 | [模型](models/two-stage-reducer.png) · [响应图](curves/M06.pdf) · [时程](cases/M06.csv) · [参数与证据](cases/M06.json) |
| P01 | 铰接摇臂 · 中速撞停 | 摇臂止挡力 (N) | 18.648 | 0.00108 | [模型](models/tip-stop-rocker.png) · [响应图](curves/P01.pdf) · [时程](cases/P01.csv) · [参数与证据](cases/P01.json) |
| P02 | 铰接摇臂 · 高速撞停 | 摇臂止挡力 (N) | 38.15 | 0.002482 | [模型](models/tip-stop-rocker-fast.png) · [响应图](curves/P02.pdf) · [时程](cases/P02.csv) · [参数与证据](cases/P02.json) |
| P03 | 对置摇臂 · 双臂启动 | 双臂端部接触力 (N) | 24.722 | 0.002072 | [模型](models/opposed-rockers.png) · [响应图](curves/P03.pdf) · [时程](cases/P03.csv) · [参数与证据](cases/P03.json) |
| P04 | 对置摇臂 · 单臂启动 | 双臂端部接触力 (N) | 12.787 | 0.001074 | [模型](models/opposed-rockers-single-arm.png) · [响应图](curves/P04.pdf) · [时程](cases/P04.csv) · [参数与证据](cases/P04.json) |
| P05 | 双限位滑台 · 向右起动 | 右限位力 (N) | 85.89 | 0.004574 | [模型](models/double-stop-shuttle.png) · [响应图](curves/P05.pdf) · [时程](cases/P05.csv) · [参数与证据](cases/P05.json) |
| P06 | 双限位滑台 · 向左起动 | 右限位力 (N) | 83.783 | 0.006419 | [模型](models/double-stop-shuttle-leftward.png) · [响应图](curves/P06.pdf) · [时程](cases/P06.csv) · [参数与证据](cases/P06.json) |
| P07 | 双脚摆梁 · 右脚先落 | 右支脚反力 (N) | 20.72 | 0.0007187 | [模型](models/two-shoe-beam.png) · [响应图](curves/P07.pdf) · [时程](cases/P07.csv) · [参数与证据](cases/P07.json) |
| P08 | 双脚摆梁 · 左脚先落 | 右支脚反力 (N) | 13.919 | 0.005172 | [模型](models/two-shoe-beam-leftward.png) · [响应图](curves/P08.pdf) · [时程](cases/P08.csv) · [参数与证据](cases/P08.json) |
| P09 | 球形偏心凸轮与摆杆 · 常速 | 凸轮–摆杆法向力 (N) | 18.109 | 0.002091 | [模型](models/cam-rocker.png) · [响应图](curves/P09.pdf) · [时程](cases/P09.csv) · [参数与证据](cases/P09.json) |
| P10 | 球形偏心凸轮与摆杆 · 高速 | 凸轮–摆杆法向力 (N) | 29.522 | 0.002426 | [模型](models/cam-rocker-fast.png) · [响应图](curves/P10.pdf) · [时程](cases/P10.csv) · [参数与证据](cases/P10.json) |
| P11 | 楔块顶杆 · 轻载 | 楔块–顶杆法向力 (N) | 19.381 | 0.001266 | [模型](models/wedge-plunger.png) · [响应图](curves/P11.pdf) · [时程](cases/P11.csv) · [参数与证据](cases/P11.json) |
| P12 | 楔块顶杆 · 重载 | 楔块–顶杆法向力 (N) | 33.278 | 0.001918 | [模型](models/wedge-plunger-heavy.png) · [响应图](curves/P12.pdf) · [时程](cases/P12.csv) · [参数与证据](cases/P12.json) |
| P13 | 双颚压机 · 轻载下压 | 冲头–右颚法向力 (N) | 45.175 | 0.002116 | [模型](models/split-jaw-press.png) · [响应图](curves/P13.pdf) · [时程](cases/P13.csv) · [参数与证据](cases/P13.json) |
| P14 | 双颚压机 · 重载下压 | 冲头–右颚法向力 (N) | 81.338 | 0.02614 | [模型](models/split-jaw-press-heavy.png) · [响应图](curves/P14.pdf) · [时程](cases/P14.csv) · [参数与证据](cases/P14.json) |

## 对照口径

**F01 的计算代价可具体到操作数。** 事件 HHT 的俯仰角冲量相对误差为 0.0797%，均匀 62.5 µs 步为 0.00082%。两者在该输出上都达到 0.1% 误差水平。事件法接受 115 步、调用力评估 930 次，均匀细步接受 320 步、调用 1,137 次。事件法还做了 438 次几何界限计算，比较整步运行时间时必须计入。

- **L01** 比较同一条单侧弹簧方程。**M01、M02** 的碰撞力有闭式解，Drake 与 RecurDyn 时程来自此前执行的求解器，逐项核对了输入、原始输出和力律。**M03–M05** 对齐独立广义坐标参考、项目 STEP/HHT、Drake 原生点接触及 MuJoCo 的两种力律。
- **P01–P14** 使用同一份刚体、关节、初值、驱动与几何参数。项目调用 C++ HHT 与区域力装配入口，求间隙时使用球或平面的解析几何。Drake 从自身碰撞几何计算点接触，MuJoCo 查询自身的距离与见证点并施加同一线性弹簧力。DOP853 按独立的广义坐标方程和间隙梯度计算。项目、Drake 与 MuJoCo 各重复 125 和 62.5 µs 两档步长，曲线采用后者。
- **P01、P02、P05、P06** 展示本批次运行的 RecurDyn 2023 原生力通道。最大内步长为 125 µs，输出间隔 0.5 ms；对应 31.25 µs 加密结果记录在各自的商业求解元数据中。**M06** 使用五秒商业时程，共 50,001 个原始时刻。全册有 24 例同时含 MuJoCo 与 Drake，7 例含 RecurDyn。[商业求解文件](commercial/) · [原始通道复核](commercial/verification.json)
- **B01–B03、F01** 是可平移和转动的自由刚体。MuJoCo 和 Drake 各自积分六自由度运动，在自身积分阶段接收相同的曲面弹簧力和力矩，可据此交叉核验运动及载荷。几何事件检测的差异由项目的端点步、细步长与事件细化对照。B 组二次三角形能精确表示所用冠面，事件定位共用原始曲面参数域。F01 的角冲量按移动质心计算，并用世界系角动量增量复核。
- **B02** 的 2 ms 端点步漏掉整个 0.736 ms 擦碰。0.5 ms 事件宏步找到了它，但事件时刻仍超出预设 0.1 ms 容差。元数据记录了 0.25 ms 宏步复算和两个几何后端的通过结果。图中事件曲线保留原 0.5 ms 试验。全册考察响应精度，端到端加速需要在相同精度下另行计时。

## 复现

可以按软件挑选论文用曲线。例如执行 `python benchmarks/aes/candidate_curves/atlas.py --case P05 --methods "NurbsCONTACT HHT" "Drake point contact" "RecurDyn native" --output build/P05-selected.pdf`，会保留解析或数值参考与选中的三个方法，时钟和数据点保持原样。

从仓库根目录运行。Python 图形流程使用 Matplotlib、Pillow 和 Blender 5.1 的 Python 接口。数值依赖包含 NumPy、SciPy、MuJoCo 3.4.0 和 Drake 1.58.0。本批 Windows 上的 Drake 通过 WSL 运行。商业仿真复算需要有许可的 RecurDyn 2023；原始输出、输入、成功日志和哈希已归档。

| 步骤 | 入口 |
|---|---|
| 机构定义 | 运行 `python benchmarks/aes/candidate_curves/mechanisms.py` 写出 [P 组输入](mechanisms.json)，其中含各部件尺寸、质量、惯量、驱动、接触对与测力位置。 |
| 项目程序 | 从项目 Release 构建生成 `nc_candidate_mechanisms`、`nc_hht`、`nc_contact`、`nc_support_base`、`nc_rotating_rigid_loads`。OCCT 依赖和构建参见[仓库说明](../../../README.md)。 |
| P 组计算 | 在下面各入口所在的 `benchmarks/aes/candidate_curves/` 下选用对应脚本，保持仓库根目录为工作目录。用相应引擎的 Python 执行 `external.py ENGINE results/aes/candidate-curves/mechanisms.json build/candidate-curves/external`，ENGINE 分别为 `mujoco`、`drake`。随后运行 `planar.py NATIVE_EXE results/aes/candidate-curves/mechanisms.json build/candidate-curves results/aes/candidate-curves`。 |
| 其余模型 | L01 依次执行 `oscillator.py mujoco`、`oscillator.py drake`、`oscillator.py collect`。M 组先在 Drake 环境运行 `legacy_drake.py results/aes/candidate-curves`，然后运行 `legacy.py`。B、F 分别由 `supports.py`、`free_rocker.py` 计算。新商业仿真入口见[求解脚本](../../../benchmarks/aes/candidate_curves/)。 |
| 渲染与出图 | `python benchmarks/aes/candidate_curves/render_catalog.py MODEL_KEY` 根据对应 PNG 文件的主名渲染。运行 `python benchmarks/aes/candidate_curves/atlas.py` 和 `python benchmarks/aes/candidate_curves/guide.py` 重建图册、独立响应图和本索引。 |
| 审核 | `python benchmarks/aes/candidate_curves/audit_atlas.py` 从 CSV 复算 RMS、最大差，验证原始时钟、有限值、SHA-256，并逐例核对引擎通道和参数。 |
