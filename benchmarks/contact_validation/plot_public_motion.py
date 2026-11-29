"""Plot native trajectories against Song et al.'s analytical or categorical outputs."""

import argparse
import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(folder):
    series = defaultdict(list)
    with gzip.open(folder/"native-traces.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            series[row.pop("scene"), int(row.pop("steps_per_second"))].append(
                {k: float(v) for k, v in row.items()})
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.2), layout="constrained")
    colors = {60: "#126a91", 120: "#a44a16"}
    paper_style = dict(color="#26282a", linestyle="--", lw=1.6, zorder=3)
    for ax, scene in zip(axes.flat, ("incline_040", "incline_050", "ball_paper", "box_050")):
        for rate, c in colors.items():
            rows = series[scene, rate]
            t = np.array([r["time_s"] for r in rows])
            if scene.startswith("incline"):
                s = np.array([(2*r["b1_x_m"]-r["b1_z_m"])/math.sqrt(5) for r in rows])
                s -= s[0]
            else:
                key = "v0" if scene == "ball_paper" else "body_z_tilt_deg"
                s = [r[key] for r in rows]
            ax.plot(t, s, c=c, lw=1.8, label=f"Native, 1/{rate} s")
        if scene.startswith("incline"):
            mu = int(scene[-3:])/100
            ax.plot(t, .5*9.81/math.sqrt(5)*max(0, 1-2*mu)*t**2, **paper_style)
            ax.set(title=f"Inclined cube, friction {mu:.2f}", ylabel="Downslope travel (m)")
        elif scene == "ball_paper":
            vx = np.where(t < math.sqrt(.002/9.81), 2, np.maximum(2-.5*9.81*t, -10/7))
            ax.plot(t, vx, **paper_style)
            ax.set(title="Backspinning sphere", ylabel="Horizontal velocity (m/s)")
        else:
            ax.axhline(0, **paper_style)
            ax.set(title="Sliding tall box, friction 0.50", ylabel="Tilt from upright (degrees)")
        ax.set_xlabel("Time (s)")
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y", c="#dee2e4", lw=.6)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], **paper_style))
    fig.legend(handles, [*labels, "Analytical reference"], loc="outside lower center",
               ncol=3, frameon=False)
    fig.savefig(folder/"public-trajectories.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
