"""Render the two certified torque-capacity curves and the calibrated ellipsoid."""

import json
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from friction_torque_capacity import capacity, prepare

ROOT = Path(__file__).resolve().parents[2] / "results/aes/contact-research/friction-capacity"


def main():
    measured = json.loads((ROOT / "strip.json").read_text())
    surface = prepare(measured["components"])
    forces = [Fraction(i, 4) for i in range(41)]
    values = []
    for direction in ((1, 0), (0, 1)):
        curve = []
        for force in forces:
            result = capacity(surface, [force * x for x in direction])
            if result["status"] != "certified":
                raise ValueError("Unresolved point on torque-capacity curve")
            bounds = list(map(Fraction, result["maximum"]))
            curve.append(float(sum(bounds) / 2))
        values.append(curve)
    ff = np.asarray(forces, dtype=float)
    fig, ax = plt.subplots(figsize=(6.6, 4.15), layout="constrained")
    for v, color, label in zip(
        values, ["#225d85", "#a64627"], ["Force along long edge", "Force along short edge"]
    ):
        ax.plot(ff, v, color=color, lw=2.4, label=label)
    fine = np.linspace(0, 10, 501)
    ax.plot(
        fine,
        values[0][0] * np.sqrt(1 - (fine / 10) ** 2),
        ls="--",
        color="#545454",
        lw=1.7,
        label="Axis-calibrated ellipsoid",
    )
    ax.vlines(8, values[1][32], values[0][32], lw=1, color="#666666", linestyles=":")
    for v, col, offset in [(values[0][32], "#225d85", (7, 6)), (values[1][32], "#a64627", (-49, -6))]:
        ax.scatter([8], [v], c=col, s=22, zorder=5)
        ax.annotate(f"{v:.2f}", (8, v), xytext=offset, textcoords="offset points", color=col, fontsize=9)
    ax.set(
        xlim=(0, 10.08),
        ylim=(0, 53),
        xlabel="Prescribed tangential force (N)",
        ylabel="Maximum sustainable torque (N mm)",
    )
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
    fig.savefig(ROOT / "strip-capacity.pdf")
    fig.savefig(ROOT / "strip-capacity.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
