"""Exact postprocessing of the two unit-cell sets in Benassi et al., Fig. 6."""

import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def cell_offsets(cells):
    return Counter((x - i, y - j) for x, y in cells for i, j in cells)


def centroid_rotation_rate(cells):
    """Half the integral of absolute normal speed along the exposed unit edges."""
    half = Fraction(1, 2)
    cx, cy = (sum(p[k] + half for p in cells) / len(cells) for k in (0, 1))
    integral = 0
    for x, y in cells:
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if (x + dx, y + dy) in cells:
                continue
            # On vertical edges the speed magnitude is |y-cy|; on horizontal
            # edges it is |x-cx|. Each integration interval has length one.
            start = y - cy if dx else x - cx
            end = start + 1
            integral += (end * abs(end) - start * abs(start)) / 2
    return (cx, cy), integral / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    triad = {(0, 0), (1, 0), (0, 1)}
    shapes = [
        {(2 * x + sign * i, 2 * y + sign * j) for x, y in triad for i, j in triad}
        for sign in (1, -1)
    ]
    counts = [cell_offsets(p) for p in shapes]
    if counts[0] != counts[1] or any(len(p) != 9 for p in shapes):
        raise ArithmeticError("The cell sets disagree with the published construction.")
    # The histogram on Z² determines the entire continuous translation
    # covariogram after convolution with the unit-square overlap function.
    horizontal = [counts[0][shift, 0] for shift in range(5)]
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
    fig, axes = plt.subplots(
        1, 3, figsize=(8.3, 2.55), width_ratios=(1, 1, 1.38), layout="constrained"
    )
    for ax, shape, name in zip(axes[:2], shapes, ("$2L+L$", "$2L-L$"), strict=True):
        (cx, cy), rate = centroid_rotation_rate(shape)
        print(f"{name}: centroid=({cx},{cy}); left={rate}; right={-rate}")
        for x, y in sorted(shape):
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor="#d1e3e8", edgecolor="#496b78"))
        x0, y0 = min(x for x, _ in shape), min(y for _, y in shape)
        ax.plot(float(cx), float(cy), "+", color="#a04926", ms=10, mew=2)
        ax.set(xlim=(x0 - 0.15, x0 + 4.15), ylim=(y0 - 0.15, y0 + 4.15), aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel(f"Rotation about centroid (+)\nRate magnitude: {rate}")
    ax = axes[2]
    ax.plot(range(5), horizontal, color="#235e72", marker="o", ms=4)
    ax.set(
        xlabel="Horizontal translation (cell widths)", ylabel="Overlap area",
        title="Shared translation response", xticks=range(5), yticks=[0, 3, 6, 9]
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
    args.figure.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.figure, dpi=190, facecolor="white")
    plt.close(fig)
    print("Horizontal values at lattice shifts 0 to 4:", horizontal)


if __name__ == "__main__":
    main()
