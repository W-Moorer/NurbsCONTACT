"""Render the load, capacity and contact transition of the eight-pad fixture."""

import json
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


def main():
    directory = Path(__file__).resolve().parents[2] / "results/aes/contact-research/complex-cases"
    fixture = json.loads((directory / "clamp.json").read_text())
    cases = fixture["cases"]
    transitions = json.loads((directory / "transitions.json").read_text())
    fig, (layout, capacity, rates) = plt.subplots(
        1, 3, figsize=(11.5, 3.6), layout="constrained", gridspec_kw={"width_ratios": [1.1, 1.35, 1.1]}
    )
    for (x, y, _), f in zip(fixture["pad_xy_mm_gap_um"], cases[1]["normal_loads_N"]):
        f = float(Fraction(f))
        layout.add_patch(
            Rectangle(
                (x - 1, y - 0.5), 2, 1, facecolor=plt.cm.Blues(0.15 + 0.7 * f / 160), edgecolor="#345066"
            )
        )
        layout.text(x, y + (1.1 if y > 0 else -1.1), f"{f:g}", ha="center", va="center", fontsize=9)
    layout.set(
        aspect="equal",
        xlim=(-11, 11),
        ylim=(-4.5, 4.5),
        xlabel="Pad position x (mm)",
        ylabel="y (mm)",
        xticks=[-9, -3, 3, 9],
        yticks=[-2, 0, 2],
    )
    layout.set_title("(a) Pad loads (N) at 600 N", fontsize=11)
    colors = ["#165983", "#b65430"]
    xpos = np.arange(3)
    for i, label in enumerate(("Force along x", "Force along y")):
        pts = [c["queries"][4 + i] for c in cases]
        xx = xpos + (i - 0.5) * 0.29
        capacity.bar(xx, [r["torque_Nmm"] / 1000 for r in pts], width=0.26, color=colors[i], label=label)
        capacity.scatter(
            xx,
            [r["grid_Nmm"][0] / 1000 for r in pts],
            marker="_",
            s=100,
            color="black",
            label="Published grid" if i == 0 else None,
            zorder=3,
        )
    capacity.scatter(
        xpos,
        [c["queries"][4]["ellipse_Nmm"] / 1000 for c in cases],
        marker="D",
        facecolors="white",
        edgecolors="black",
        s=28,
        label="Ellipsoid",
        zorder=4,
    )
    capacity.set(
        xticks=xpos,
        xticklabels=[str(c["preload_N"]) for c in cases],
        xlabel="Normal preload (N)",
        ylabel="Torque capacity (N m)",
        ylim=(0, 1.35),
    )
    capacity.set_title("(b) Tangential force at 80% of budget", fontsize=11)
    capacity.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    sub = [r for r in transitions if r["axis"] == [0, 1]]
    for key, c, marker in (("left", colors[0], "o"), ("right", colors[1], "x")):
        rates.scatter(
            [r["approach_um"] for r in sub],
            [r[key] for r in sub],
            color=c,
            marker=marker,
            label=key.capitalize(),
        )
    rates.axhline(0, lw=0.8, color="#737373")
    rates.set(
        xticks=[r["approach_um"] for r in sub],
        xlabel="Geometric approach (µm)",
        ylabel="Volume rate (mm³/rad)",
        ylim=(-30, 22),
    )
    rates.set_title("(c) Tilt about y with axial lift", fontsize=11)
    rates.legend(frameon=False, fontsize=8, loc="lower left", ncol=2)
    for ax in (layout, capacity, rates):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(directory / "eight-pad.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
