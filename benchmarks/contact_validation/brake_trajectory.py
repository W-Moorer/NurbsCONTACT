"""Run nc_contact from rest-height shoe positions through a full driven braking cycle."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction as F
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "results/engine-comparison/nurbs"
NAMES = ("inner", "outer", "outer_then_inner", "inner_then_outer")
I, DRIVE, INIT = F(1, 5), F(6, 5), F(4)
INNER, OUTER = F(4, 5), F(8, 5)  # capacities, 0.25 * 80 N * radius


def schedule(name):
    first = INNER if name.startswith("inner") else OUTER
    change = I*INIT/(DRIVE+first)
    last = {"inner": INNER, "outer": OUTER, "outer_then_inner": INNER,
            "inner_then_outer": OUTER}[name]
    return first, change, last


def exact(name, t):
    first, stop, last = schedule(name)
    if t <= stop:
        return INIT*t-(DRIVE+first)*t*t/(2*I), INIT-(DRIVE+first)*t/I
    reverse = max(0, DRIVE-last)/I
    return INIT*stop/2-reverse*(t-stop)**2/2, -reverse*(t-stop)


def range_step(omega, h, capacity):
    free = omega - DRIVE*h/I
    if free > 0:
        return max(0, free-capacity*h/I)
    return min(0, free+capacity*h/I)


def discrete_envelope(steps):
    # Semi-implicit pose update. The two extremal velocity histories each attain
    # every extremum along their own path, including its integrated angle.
    h = F(1, steps)
    lo = hi = INIT
    left = right = F(0)
    for _ in range(steps):
        lo = min(range_step(lo, h, c) for c in (INNER, OUTER))
        hi = max(range_step(hi, h, c) for c in (INNER, OUTER))
        left, right = left+h*lo, right+h*hi
    return [float(x) for x in (left, right, lo, hi)]


def scene(name):
    def body(asset, x, z, hinge, translation):
        return (f'body "{(ASSETS / asset).as_posix()}" 0 {x} 0 {z} 0 0 1 0 '
                f'0 0 0 {hinge} 0 0 1 {translation}')
    lines = ["nc-contact-v2", "gravity 0 0 0 3 3 2", "coordinate .2 0 4 0 0 0 -1.2",
             *(["coordinate 10 0 0 0 0 0 0"]*2),
             body("floor.step", 0, 0, 0, "0"),
             body("sphere.step", .04, .035, -1, "1 1 0 0 1"),
             body("sphere.step", -.08, .035, -1, "1 2 0 0 1"),
             "surface 0 1 5000 1 0 .25 .001 .02", "surface 0 2 5000 1 0 .25 .001 .02",
             "drives 0", "loads 2"]
    first, stop, last = schedule(name)
    for index, capacity in enumerate((INNER, OUTER), 1):
        start_force = -80 if first == capacity else 0
        end_force = -80 if last == capacity else 0
        nodes = [(0, start_force), (1, end_force)]
        if start_force != end_force:
            nodes[1:1] = [(float(stop)-1e-8, start_force), (float(stop), end_force)]
        lines.append(f"load {index} {len(nodes)}")
        lines.extend(f"{t:.17g} {value}" for t, value in nodes)
    return "\n".join(lines)+"\n"


def balance(rows, name):
    first, stop, last = schedule(name)
    integral = loss = kinematic_error = energy_error = 0.0
    crossing = None
    for previous, current in zip(rows, rows[1:]):
        h = current["t"]-previous["t"]
        before, after = previous["omega"], current["omega"]
        cap = float(first if (current["t"]+previous["t"])/2 < stop else last)
        integral += h*(before+after)/2
        loss += cap*h*(abs(before)+abs(after))/2
        kinematic_error = max(kinematic_error, abs(current["theta"]-integral))
        # Independent continuous-model work balance using the commanded preload.
        residual = float(I)*(after*after-float(INIT)**2)/2 + float(DRIVE)*current["theta"] + loss
        energy_error = max(energy_error, abs(residual))
        if crossing is None and after <= -1.3 < before:
            crossing = previous["t"] + h*(before+1.3)/(before-after)
    return dict(max_kinematic_defect_rad=kinematic_error, max_model_work_defect_J=energy_error,
                first_minus_1_3_rad_s_time=crossing)


def plot_trajectories(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    levels = sorted({r["steps"] for r in rows})
    fine = [r for r in rows if r["steps"] == levels[-1]]
    colors = ("#31587d", "#d16d35", "#7b4897", "#00806c")
    labels = ("Inner only", "Outer only", "Outer to inner", "Inner to outer")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for ax, key, label in zip(axes, ("omega", "theta"), ("Angular velocity (rad/s)", "Angle (rad)")):
        bounds = [r for r in fine if r["history"] == "inner"]
        times = [r["t"] for r in bounds]
        ax.fill_between(times, [r[key+"_lo"] for r in bounds], [r[key+"_hi"] for r in bounds],
                        color="#dfdfdf", label="Exact reachable range")
        for name, color, legend in zip(NAMES, colors, labels):
            curve = [r for r in fine if r["history"] == name]
            ax.plot(times, [r[key] for r in curve], color=color, linewidth=1.7, label=legend)
        ax.set(xlabel="Time (s)", ylabel=label, xlim=(0, 1))
    axes[0].axhline(-1.3, color="#484848", linewidth=.8, linestyle=":")
    axes[0].legend(fontsize=7)
    for level, style in zip(levels, (":", "--", "-")):
        curve = [r for r in rows if r["history"] == "inner_then_outer" and r["steps"] == level
                 and r["t"] >= .4-1e-12]
        axes[2].plot([r["t"] for r in curve], [1000*(r["theta"]-.8) for r in curve],
                     linestyle=style, color=colors[-1], label=f"{1000/level:.2f} ms")
    axes[2].axhline(0, color="#484848", linewidth=.8)
    axes[2].set(xlabel="Time (s)", ylabel="Angle error after lock (mrad)", xlim=(.4, 1))
    axes[2].legend(fontsize=8, title="Time step")
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def run(exe, work, name, steps):
    scene_path = work / f"{name}-{steps}.scene"
    scene_path.write_text(scene(name), encoding="utf-8")
    prefix = scene_path.with_suffix("")
    subprocess.run([str(exe), str(scene_path), "0", str(1/steps), "1", "1", str(prefix),
                    "--method", "cad-occt", "--solver", "soccp"], check=True,
                   capture_output=True, text=True, timeout=600)
    with prefix.with_suffix(".stats.csv").open() as stream:
        stats = next(csv.DictReader(stream))
    with prefix.with_suffix(".csv").open() as stream:
        frames = list(csv.DictReader(stream))
    if len(frames) != steps+1 or stats["solver"] != "soccp":
        raise ValueError("incomplete physical trajectory")
    rows = []
    for k, frame in enumerate(frames):
        t = F(k, steps)
        theta, omega = map(float, exact(name, t))
        angle_lo, vel_lo = map(float, exact("outer_then_inner", t))
        angle_hi, vel_hi = map(float, exact("inner_then_outer", t))
        measured = [float(frame[k]) for k in ("q0", "v0", "p0_normal_N", "p1_normal_N")]
        if abs(float(t)-float(frame["time_s"])) > 1e-11 or not all(map(math.isfinite, measured)):
            raise ValueError("invalid frame")
        rows.append(dict(history=name, steps=steps, t=float(t), theta=measured[0], omega=measured[1],
                         inner_N=measured[2], outer_N=measured[3], theta_exact=theta, omega_exact=omega,
                         theta_lo=angle_lo, theta_hi=angle_hi, omega_lo=vel_lo, omega_hi=vel_hi))
    end = rows[-1]
    _, stop, _ = schedule(name)
    at_stop = rows[int(stop*steps)]
    assert stop*steps == int(stop*steps)
    return rows, dict(history=name, steps=steps, frames=len(rows), theta=end["theta"], omega=end["omega"],
                      max_angle_error_rad=max(abs(r["theta"]-r["theta_exact"]) for r in rows),
                      max_speed_error_rad_s=max(abs(r["omega"]-r["omega_exact"]) for r in rows),
                      angle_after_ideal_stop_rad=end["theta"]-at_stop["theta"],
                      max_angle_envelope_violation_rad=max(max(0, r["theta"]-r["theta_hi"],
                                                                r["theta_lo"]-r["theta"]) for r in rows),
                      total_normal_impulse_Ns=sum(r["inner_N"]+r["outer_N"] for r in rows[1:])/steps,
                      impulse_solves=int(stats["impulse_solves"]), iterations=int(stats["impulse_iterations"]),
                      **balance(rows, name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    exe = args.exe.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    levels = (70, 140, 280)
    jobs = [(name, n) for n in levels for name in NAMES]
    with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(run, exe, Path(directory), name, n) for name, n in jobs]
        result = [f.result() for f in futures]
    with (args.output/"brake-trajectory.csv.gz").open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=result[0][0][0], lineterminator="\n")
                writer.writeheader()
                for rows, _ in result:
                    writer.writerows(rows)
    summary = dict(exe_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                   continuous_terminal={name:list(map(float,exact(name,1))) for name in NAMES},
                   discrete_envelope_theta_then_omega={n:discrete_envelope(n) for n in levels},
                   runs=[stats for _, stats in result])
    (args.output/"brake-trajectory.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    plot_trajectories([r for rows, _ in result for r in rows], args.output/"brake-trajectory.png")


if __name__ == "__main__":
    main()
