"""Draw the measured profiles and three complete CONTACT footprint masks (Case A2.2)."""

import argparse
import re
import zipfile

import numpy as np
from matplotlib.collections import PolyCollection
from scipy.optimize import brentq

from manchester_pose_sweep import contact_maps, reported_cases
from secondary_manchester import profile
from support_model_figures import BLUE, DARK, PALE, TEAL, panels, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("report")
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as z:
        w, r = profile(z, "whe.txt", -1), profile(z, "rai.txt", 1)
    with open(args.report) as f:
        raw = f.read()
    rows = reported_cases(raw)
    blocks = re.split(r"(?m)^ Case\s+\d+\s*$", raw)[1:]
    fig, axes = panels(
        ["Wheel and rail", "0 mm shift", "5 mm shift", "6.5 mm shift"], height=2.3, ratios=[1.35, 1, 1, 1]
    )
    ax = axes[0]
    y = np.linspace(-43.6, 30.0, 600)
    origin = 1435 / 2 - brentq(lambda y: r(y) - 14, -43.6, -36)
    wheel = -w(y + origin - 750) - rows[0][0][2]
    rail = -r(y)
    ax.fill_between(y, wheel, 27, facecolor=PALE, edgecolor=BLUE, linewidth=0.8)
    ax.fill_between(y, rail, -25, facecolor="#a0b3bc", edgecolor=DARK, linewidth=0.8)
    ax.text(-6, 13, "S1002", ha="center", color=DARK)
    ax.text(-6, -15, "UIC60", ha="center", color=DARK)
    ax.set(xlim=(-43.6, 30), ylim=(-23, 24))
    ax.text(0.5, -0.26, "Transverse section", transform=ax.transAxes, ha="center", fontsize=7)
    for ax, case in zip(axes[1:], [0, 10, 13]):
        (mask,) = contact_maps(blocks[case])
        # Plot each printed loaded cell at its physical spacing in the local contact plane.
        # Four corners share a face colour, so the vector PDF preserves the footprint exactly.
        iy, ix = np.where(mask[::-1, :])
        h = 0.2
        origins = np.column_stack((ix, iy)) * h
        q = origins[:, None, :] + h * np.array([[[0, 0], [1, 0], [1, 1], [0, 1]]])
        ax.add_collection(PolyCollection(q, facecolors=TEAL, edgecolors="none", rasterized=False))
        mid = np.array([(ix.min() + ix.max() + 1) / 2, (iy.min() + iy.max() + 1) / 2]) * h
        hw, hh = 8.0, 8.5
        ax.set(xlim=(mid[0] - hw, mid[0] + hw), ylim=(mid[1] - hh, mid[1] + hh))
        ax.plot([mid[0] - hw + 1, mid[0] - hw + 3], [mid[1] - hh + 0.2] * 2, color=DARK, lw=1.4)
        ax.text(mid[0] - hw + 2, mid[1] - hh - 0.55, "2 mm", ha="center", va="top", fontsize=6.3)
        islands = sum(rows[case][2])
        ax.text(
            0.5,
            -0.16,
            f"{islands} loaded " + ("region" if islands == 1 else "regions"),
            transform=ax.transAxes,
            ha="center",
            fontsize=7.5,
        )
    save(fig, "manchester-wheel-footprints")


if __name__ == "__main__":
    main()
