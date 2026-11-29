"""Plot trajectories and measured solver time of the paired public FBF benchmark."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.spatial.transform import Rotation


PANELS = [
    ("box50", "Sliding box, μ = 0.50", "Tilt (degrees)"),
    ("box55", "Sliding box, μ = 0.55", "Tilt (degrees)"),
    ("incline40", "Incline, μ = 0.40", "Downslope travel (m)"),
    ("incline50", "Incline, μ = 0.50", "Downslope travel (mm)"),
    ("table2", "Turntable, 2 rad/s", "Attitude difference from FBF (degrees)"),
    ("table5", "Turntable, 5 rad/s", "Attitude difference from FBF (degrees)"),
    (
        "table_reference",
        "Turntable, reference speed (2.215 rad/s)",
        "Attitude difference from FBF (degrees)",
    ),
    ("table_095_reference", "Turntable, 95% reference speed (2.104 rad/s)", "Distance from axis (m)"),
]


def plot(folder):
    report = json.loads((folder / "results.json").read_text(encoding="utf-8"))["runs"]
    series = {}
    for subfolder, label in (
        (folder, "adaptive"),
        (folder / "steady", "steady"),
        (folder / "reference-speed", "steady"),
        (folder / "sticking", "sticking"),
    ):
        batch = defaultdict(list)
        with gzip.open(subfolder / "trajectories.csv.gz", "rt", newline="") as f:
            for r in csv.DictReader(f):
                mode = "all_points" if r["variant"] == "all_points" else label
                batch[r["scene"], mode].append([float(r[k]) for k in "time_s x y z qx qy qz qw".split()])
        for key, rows in batch.items():
            if key in series and not np.array_equal(series[key], rows):
                raise ValueError(f"baseline trajectory differs between paired runs for {key[0]}")
            series[key] = rows
    fig, axes = plt.subplots(4, 2, figsize=(9.6, 10.6), layout="constrained")
    for ax, (key, title, unit) in zip(axes.flat, PANELS):
        for mode in ("all_points", "adaptive", "steady", "sticking"):
            if (key, mode) not in series:
                continue
            data = np.asarray(series[key, mode])
            t, xyz = data[:, 0], data[:, 1:4]
            if key.startswith("box"):
                axis = Rotation.from_quat(data[:, 4:]).apply([0.0, 0.0, 1.0])
                value = np.degrees(np.arctan2(np.linalg.norm(axis[:, :2], axis=1), axis[:, 2]))
            elif key.startswith("incline"):
                scale = 1000 if key == "incline50" else 1
                value = (xyz - xyz[0]) @ np.array([2.0, 0.0, -1.0]) / np.sqrt(5) * scale
            elif key == "table_095_reference":
                value = np.linalg.norm(xyz[:, :2], axis=1)
            else:
                ref = np.asarray(series[key, "all_points"])
                delta = Rotation.from_quat(ref[:, 4:]).inv() * Rotation.from_quat(data[:, 4:])
                value = np.degrees(delta.magnitude())
            if mode == "all_points":
                ax.plot(t, value, color="#216689", lw=2.5)
            elif mode == "adaptive":
                ax.plot(
                    t,
                    value,
                    color="#ad4717",
                    lw=1.4,
                    ls="--",
                    marker="o",
                    markevery=max(1, len(t) // 10),
                    markerfacecolor="white",
                    ms=3,
                )
            elif mode == "steady":
                ax.plot(
                    t,
                    value,
                    color="#34623c",
                    lw=1.5,
                    ls="-.",
                    marker="x",
                    markevery=max(1, len(t) // 12),
                    ms=4,
                )
            else:
                ax.plot(
                    t,
                    value,
                    color="#743789",
                    lw=1.5,
                    ls=":",
                    marker="+",
                    markevery=max(1, len(t) // 11),
                    ms=5,
                )
        ax.set(title=title, ylabel=unit, xlabel="Time (s)")
        if not key.startswith("table"):
            seconds = [median(report[key][mode]["seconds"]) for mode in ("all_points", "adaptive")]
            ax.text(
                0.98,
                0.04,
                f"Solver time: {seconds[0]:.2f}  /  {seconds[1]:.2f} s",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8,
                bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=2),
            )
        ax.spines[["top", "right"]].set_visible(False)
        ax.ticklabel_format(useOffset=False, axis="y")
        ax.grid(axis="y", color="#dddddd", lw=0.6)
    handles = [
        Line2D([], [], color="#216689", lw=2.5),
        Line2D([], [], color="#ad4717", lw=1.5, ls="--", marker="o", markerfacecolor="white"),
        Line2D([], [], color="#34623c", lw=1.5, ls="-.", marker="x"),
        Line2D([], [], color="#743789", lw=1.5, ls=":", marker="+"),
    ]
    fig.legend(
        handles,
        ["Published FBF", "Sparse impulse prediction", "Steady rotation", "Steady rotation with sticking"],
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )
    fig.savefig(folder / "trajectories.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
