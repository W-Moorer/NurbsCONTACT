# 双解析算例的动力学时程

八个压缩 CSV 保留了 125 µs 步长下的原始导出行。每个算例从 0 到 160 ms，共 1,281 个采样时刻。论文附录将位移换算为接近量，并用解析解核对各刚体的位移 RMS 和接触力 RMS。

| 文件名中的方法 | 原始记录，位于 `build/aes-benchmark/` | 归档误差 |
| --- | --- | --- |
| `hht` | `linux-spheres/{drop,two-ball}-bounded-cache-125us.csv` | [CAD/HHT](../sphere-accuracy-linux.csv) |
| `mujoco` | `linux-mujoco/{plane,spheres}-RK4-125us.csv` | [MuJoCo RK4](../mujoco-analytic-linux.json) |
| `drake` | `linux-drake/{plane,spheres}-runge_kutta3-125us.csv` | [Drake RK3](../drake-analytic-linux.json) |
| `recurdyn` | `recurdyn-analytic/{plane,spheres}-125us.csv` | [RecurDyn](../recurdyn-analytic-windows.json) |

球与平面算例取球沿导向轴相对初始位置的负位移。双球算例取两球沿轴位移之差。载荷取 CAD/HHT 记录中的 `solver_peak_force` 及其余软件记录中的 `force_N`。[论文绘图脚本](../../../benchmarks/aes/transient_support_figures.py)
