# 机器人与减速器接触动力学对比

MuJoCo 和 Drake 使用网格接触。NurbsCONTACT 使用 CAD 几何。RecurDyn 使用独立的商业求解器。每个程序独立推进刚体状态。载荷、单位、初始条件和采样时钟随各算例保存。

## 运行位置

本轮交付目标是四个机构各一组四引擎响应。server2 负责 MuJoCo、Drake 和 NurbsCONTACT，本机 Windows 负责 RecurDyn。每组保存来自求解器的全时程、实际运行地点、耗时口径、输入来源和误差统计。相同采样时刻的原始差异保留在结果中。完整运行和达到工程精度标准分别核验。

本机 Windows 只启动 RecurDyn。四个机构共用同一把用户级运行锁。若已有独立求解器进程，新任务会退出。工作进程在单个逻辑 CPU 上启动商业求解器。指定多种引擎时，入口会先核对整个列表，再开始第一项计算。

MuJoCo、Drake、CAD 对照和 Blender 在 server2 运行。准备好算例输入后，从服务器工作目录运行 `bash benchmarks/aes/robot_comparison/server2_run.sh` 可串行构建并验证 Moveo 和 NIST 两个机构。此入口使用同级目录 `env/` 中的 Python、MuJoCo、Drake 和 CMake，以及 Linux 用户服务的 CPU、内存和进程数上限。两台机器的实测耗时分别报告，各自注明硬件。

| 机构 | 四条曲线上比较的工程量 | 所检验的物理现象 |
| --- | --- | --- |
| BCN3D Moveo 腕关节 | 工具点沿载荷方向的位移，mm | 偏载反向时，轴颈在两个有间隙的轴承中换边支承 |
| OpenQDD V1 行星减速执行器 | 锁止行星架承受的轴向反力矩，N·m | 输入端扭矩换向时，三条行星支路卸载并重新承载 |
| NIST 装配板方销 | 贯入深度，mm，轴向接触反力，N，及腕部弯矩，N·m | 柔顺腕能否纠正初始偏斜，在限力下插入 7 mm |
| M06 两级减速器 | 输出齿轮绕轴心的接触扭矩，N·m | 制动载荷变化时，齿面啮合如何传递平均载荷与瞬时峰值 |

## 计时口径

1. **预处理**从算例规定的共同源几何开始，计到生成可复用的碰撞输入。记录网格分解、CAD 编译或商业模型生成的时间及输入规模。下载时间单列。复用现成模型时保留原始准备记录与测量日期。
2. **单次完整运行**从启动新进程计到最后一个输出文件关闭。分别保留能直接获取的模型初始化、动力学积分、响应提取和导出时间。商业软件若只提供包含初始化和原生输出的独立求解器进程时间，则记录这一合并区间。求解器日志的 CPU 时间另外报告。在每项记录中注明实际运行主机。
3. **第一次计算和复用**分别给出“一次预处理加一次完整运行”和“已准备模型的一次完整运行”。同一模型计算 (N) 个任务的平均成本为每次完整运行的平均值加一次性预处理时间除以 (N)。共用阶段只计一次。若某一阶段只有历史计时，合计须标明为估计。
4. **重复性**记录物理时长、内部步长或上限、输出频率、程序版本、处理器和并行设置。每轮由同一台主机逐一执行，轮换引擎顺序。报告原始重复记录及中位数、最小和最大值，开发中并行运行的用时单独标记。新进程仍可能使用操作系统文件缓存。
5. **同精度收益**按工程输出逐项判定。在同一采样网格上保留原始值；同时核对周期均值、峰值与时序。使用各例有出处的参考或独立力学检验，并做离散化收敛检查。跨引擎差异描述模型间的一致程度。只有两种方法都达到同一项精度标准时，该项的完整运行时间之比才列为同精度加速。超时或状态重置须保留已完成的物理时长。

计时入口见 [timing.py](timing.py)。其输入规定每套程序的命令、应有的全程时间网格、响应列和原始计时字段，运行时另外核验输入与结果散列。各机构的专用运行脚本保留原生求解器可提供的详细阶段。

## 四引擎结果与复算

[研究结果](../../../results/aes/robot-comparison/split-host/README.md)给出 16 条响应、九张 Blender 机构视图、逐引擎的准备与运行耗时，以及步长和几何加密差异。[四页图集](../../../results/aes/robot-comparison/split-host/mechanisms-and-responses.pdf)把整体机构、接触位置与响应放在同一页。

所有命令均从仓库根目录执行。已有本轮准备输入时，server2 上的私有 Python 环境、三个算例可执行程序和 M06 运行时均可继续复用。OCCT 7.9.3 的私有库目录需包含在服务器的动态链接路径中。下列命令按一个逻辑 CPU、单线程数学库逐次启动三个引擎。将示例中的 CPU 6 替换为服务器分配的可用核。

```sh
S=benchmarks/aes/robot_comparison
B=build/robot-comparison
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 6 python "$S/split_trials.py" --cases moveo nist openqdd m06 --engines cad mujoco drake --trials 1 2 3
```

新准备 OpenQDD 时，按顺序执行 `openqdd/prepare.py`、`openqdd/register.py` 和 `openqdd/tooth_mesh.py --level coarse`。以 `openqdd/CMakeLists.txt` 配置构建目录 `build/robot-comparison/openqdd/native-build` 并构建 `openqdd_sections`、`openqdd_cad` 和 `openqdd_band`。然后用 `python "$S/openqdd/section_inputs.py" 32 9` 生成主算例的五个 STEP 截面表。加密对照使用 `64 17`。若要复现通用裁剪曲面遇到的失效姿态，先运行 `openqdd/band_inputs.py`，再运行 `openqdd/run.py --engines native --cad-method bezier --tag=-general`。成功的截面轨迹可用 `--cad-method sections` 复算。M06 的源输入恢复和网格生成步骤见 [M06 方法说明](m06/README.md)。

商业求解在已安装 RecurDyn 2023 的本地 Windows 执行。将准备好的网格、注册数据和商业输入模型复制到同名算例目录，设置已有安装目录 `PATH_RECURDYN`，各机构依次获取同一把进程锁。

```powershell
python benchmarks/aes/robot_comparison/split_trials.py --cases moveo nist openqdd m06 --engines recurdyn --trials 1 2 3
```

[计时程序](split_trials.py)在每个成功目录保存完整网格上的 trace.csv、启动参数、主机、脚本墙钟、原生计时和输出 SHA-256。默认的 Moveo MuJoCo 对照使用原生约束。额外的匹配弹簧对照使用 `--cases moveo --engines mujoco --wrist-contact matched`。相同试次在同一目录内可断点续算。历史试次开头的模型准备时钟另存于来源记录。

[绘图程序](split_report.py)使用 Python 在 server2 读取交付目录中的压缩响应和来源清单，验证四套软件的共同采样时钟，生成矢量 PDF 及 PNG。随后用 [细化分析](split_refinement.py)读取细化算例的原始输出，用 [成本统计](split_costs.py)生成各主机的整次耗时表和工程门槛结果。图中的响应未经平滑、相位对齐或缺失值填充。

[准备成本程序](split_prepare.py)可在 server2 的独立目录中从缓存源几何重建全部四个机构。使用获得原始输入时的目录结构，在独立目录中放置本项目算例代码、四个 M06 STEP 及齿轮规格表、三个公开机构的源压缩包，以及构建好的 OpenQDD 工具。安装 CadQuery 2.6.0、cadquery-ocp 7.8.1.1.post1、trimesh 4.8.3、NumPy 2.1.2 和 SciPy 1.16.0 后，在服务器运行下面的命令。`--compare-with` 指向实际计算响应所用的工作目录。核验程序报告原始字节差异以及工作顶点、截面半径与注册相位的数值变化。

```sh
taskset -c 6 python "$S/split_prepare.py" "$fresh_checkout" "$compile_part_exe" "$occt_lib_dir" "$output_record" --compare-with "$used_checkout"
```
