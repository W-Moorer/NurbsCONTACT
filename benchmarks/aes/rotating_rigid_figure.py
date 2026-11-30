"""Plot the independent load history and the accepted HHT step endpoints."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rotating_rigid_reference import T, integrate, mechanics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    s = integrate(0.00005, 2e-11)
    time = np.linspace(0, T, 501)
    samples = [mechanics(state) for state in s.sol(time).T]
    truth = np.array([[item[2][1], item[4][1]] for item in samples])
    traces = {}
    with TemporaryDirectory() as tmp:
        for policy in ("endpoint", "event"):
            trace = Path(tmp) / f"{policy}.csv"
            subprocess.run(
                [args.exe, "1", policy, "1e-6", ".00025", Path(tmp) / "trial.txt", trace],
                capture_output=True,
                check=True,
            )
            traces[policy] = np.loadtxt(trace, delimiter=",", skiprows=1)

    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.72))
    for j, (ax, label) in enumerate(zip(axes, ("Secondary normal force (N)", "Body moment about y (N m)"))):
        ax.axvspan(*(s.t_events[0] * 1000), color="#eaf0f2", zorder=0)
        ax.axhline(0, color="#99a3a8", linewidth=0.65)
        ax.plot(time * 1000, truth[:, j], color="#172e38", linewidth=1.8, label="Independent reference")
        ev = traces["event"]
        ax.scatter(
            ev[::4, 0] * 1000,
            ev[::4, 1 + j],
            s=13,
            facecolors="none",
            edgecolors="#157b8b",
            linewidths=0.8,
            label="Event substeps",
            zorder=3,
        )
        end = traces["endpoint"]
        ax.plot(
            end[:, 0] * 1000,
            end[:, 1 + j],
            "s--",
            color="#ab4c26",
            markersize=4,
            linewidth=1.2,
            label="Single step",
        )
        ax.set(xlabel="Time (ms)", ylabel=label, xlim=(-0.4, 20.4), xticks=[0, 5, 10, 15, 20])
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.32, top=0.94, wspace=0.38)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
