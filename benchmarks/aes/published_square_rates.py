"""Replay Wang, Xu & Xue (2026), Fig. 9, from the published geometry and plot."""

import argparse
import csv
import hashlib
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from flint import arb, ctx, fmpq
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.gp import gp_Pnt
from PIL import Image
from scipy.ndimage import find_objects, label

from cap_twist_cad import prepare
from cap_twist_integral import one_sided_rates


FIGURE_SHA256 = "8803ab070592b20949e72eb9ccd6cef2e34f7124829def2db43c1a02c9eef26f"


def boundary_rates(theta):
    """Signed edge flux for each side of the pose, in the first square's frame."""
    # The moving unit square has the same offset and relative speed on both axes.
    lo, hi = 2 * theta - 1, 2 * theta
    edge_length = max(0, min(1, hi) - max(0, lo))
    left = right = Fraction(0)
    for position, normal in ((lo, -1), (hi, 1)):
        flux = 2 * normal * edge_length
        if 0 < position < 1:
            left += flux
            right += flux
        elif position == 0 or position == 1:
            fixed_normal = -1 if position == 0 else 1
            if normal == fixed_normal:
                left += max(0, flux)
                right += min(0, flux)
            else:
                left += min(0, flux)
                right += max(0, flux)
    # The two horizontal edges have the same contributions as the vertical edges.
    return 2 * left, 2 * right


def area_reference(theta):
    """Area and independent analytical slopes from the product of overlap widths."""
    width = max(0, 1 - abs(2 * theta - 1))
    left = 4 * width if theta <= Fraction(1, 2) else -4 * width
    right = 4 * width if theta < Fraction(1, 2) else -4 * width
    return width**2, left, right


def cad_rates(theta, reference):
    """Unit-height lift preserves the published area and both in-plane rates."""
    def prism(offset):
        return BRepPrimAPI_MakeBox(gp_Pnt(offset, offset, 0), 1, 1, 1).Shape()

    prepared = prepare(prism(0), prism(float(2 * theta - 1)))
    left, right, *_ = one_sided_rates(prepared, (0, 0, 0), (2, 2, 0), (0, 0, 0))
    result = []
    for rate, expected in zip((left, right), reference, strict=True):
        if not rate.contains(fmpq(expected.numerator, expected.denominator)):
            raise ArithmeticError(f"CAD rate misses the area reference at {theta}: {rate}")
        result.append(str(rate.fmpq()) if rate.is_exact() else str(rate))
    return result


def all_direction_bound_squared(left, right):
    """Sandwich the planar minimax error at coincidence; see the derivation in the report."""
    relative_speed_squared = 2**2 + 2**2
    witness_squared = ((left - right) / 2)**2 / relative_speed_squared
    half_side = Fraction(1, 2)
    edge_second_moment = 2 * half_side**3 / 3
    upper_squared = 2 * max(1, 2 * edge_second_moment)
    if witness_squared != upper_squared:
        raise ArithmeticError("The published motion does not attain the all-direction bound.")
    return witness_squared


def published_markers(path):
    """Read the blue data symbols in panel (c) of the publisher's full-size PNG."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != FIGURE_SHA256:
        raise ValueError("The axis calibration requires the full-size published Fig. 9 PNG.")
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    # Origin of the crop in full-image pixels. Exclude the blue legend swatch.
    x0, y0 = 1165, 706
    r, g, b = np.moveaxis(rgb[y0:1200, x0:2015], -1, 0)
    mask = (b > 145) & (b - r > 75) & (b - g > 75)
    mask[:800 - y0, 1700 - x0:] = False
    components, _ = label(mask)
    readings = {}
    for component, slices in enumerate(find_objects(components), start=1):
        if np.count_nonzero(components[slices] == component) < 80:
            continue
        ys, xs = slices
        x = x0 + (xs.start + xs.stop - 1) / 2
        y = y0 + (ys.start + ys.stop - 1) / 2
        # Grid lines at theta=0,1 and at derivative=0,4 respectively.
        theta = (x - 1198.5) / (1990.5 - 1198.5)
        grid_index = round(20 * theta)
        if abs(theta - grid_index / 20) > 0.004 or grid_index in readings:
            raise ValueError(f"Unresolved data marker at pixel ({x}, {y})")
        readings[grid_index] = (964 - y) * 4 / (964 - 722)
    if set(readings) != set(range(21)) - {10}:
        raise ValueError("Could not identify the 20 published derivative markers.")
    return readings


def plot_results(rows, out):
    fig, (ax, loss) = plt.subplots(1, 2, figsize=(9.6, 3.8), layout="constrained")
    ink, blue, orange = "#233849", "#156c8c", "#ac5222"
    x = [float(row["theta"]) for row in rows]
    ax.plot(x[:11], [float(row["left"]) for row in rows[:11]], color=ink, label="Analytical branch")
    ax.plot(x[10:], [float(row["right"]) for row in rows[10:]], color=ink)
    measured = [r for r in rows if r["fmc_from_figure"] is not None]
    ax.scatter([float(r["theta"]) for r in measured], [r["fmc_from_figure"] for r in measured],
               s=23, color=blue, label="Published FMC (digitized)", zorder=3)
    cad_points = [(float(r["theta"]), float(arb(r[side]).mid())) for r in rows
                  if r["cad_left"] is not None for side in ("cad_left", "cad_right")]
    cx, cy = zip(*cad_points)
    ax.scatter(cx, cy, s=54, facecolor="none", edgecolor=orange,
               linewidth=1.8, label="CAD one-sided rates", zorder=4)
    ax.axvline(0.5, color="#98a2ab", ls=":", lw=1, zorder=0)
    ax.set(xlabel=r"Displacement parameter $\theta$", ylabel=r"Overlap-area rate $dA/d\theta$",
           xlim=(-0.03, 1.03), ylim=(-4.85, 4.85), yticks=[-4, -2, 0, 2, 4])
    ax.set_title("Rates along the published motion", loc="left", fontweight="semibold")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    mid = rows[10]
    left, right = float(mid["left"]), float(mid["right"])
    g = np.linspace(-5, 5, 201)
    loss.plot(g, np.maximum(abs(left - g), abs(right - g)), color=ink)
    loss.scatter([float(mid["best_slope"])], [float(mid["minimax_error"])], s=52, color=orange, zorder=4)
    loss.annotate("Best slope 0\nWorst error 4", xy=(0, 4), xytext=(1.0, 2.2),
                  color=orange, arrowprops={"arrowstyle": "-", "color": orange})
    loss.set(xlabel=r"Single slope $g$ used for both sides", ylabel="Larger absolute error",
             xlim=(-5, 5), ylim=(0, 9.8))
    loss.set_title(r"At full coincidence ($\theta=0.5$)", loc="left", fontweight="semibold")
    for a in (ax, loss):
        a.spines[["top", "right"]].set_visible(False)
        a.set_axisbelow(True)
        a.grid(axis="y", alpha=0.2)
    fig.savefig(out, dpi=190, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("published_figure", type=Path, help="Publisher's full-size Fig9_HTML.png")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    fmc = published_markers(args.published_figure)
    ctx.prec = 150
    rows = []
    for i in range(21):
        theta = Fraction(i, 20)
        left, right = boundary_rates(theta)
        area, ref_left, ref_right = area_reference(theta)
        if (left, right) != (ref_left, ref_right):
            raise ArithmeticError(f"Edge flux and area derivative disagree at {theta}")
        cad = cad_rates(theta, (ref_left, ref_right)) if i in (5, 10, 15) else (None, None)
        rows.append(dict(theta=theta, area=area, left=left, right=right,
                         reference_left=ref_left, reference_right=ref_right,
                         cad_left=cad[0], cad_right=cad[1],
                         best_slope=(left + right)/2, minimax_error=abs(left - right)/2,
                         fmc_from_figure=fmc.get(i)))
    bound_squared = all_direction_bound_squared(rows[10]["left"], rows[10]["right"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "rates.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            value = row["fmc_from_figure"]
            writer.writerow({**row, "fmc_from_figure": "" if value is None else f"{value:.1f}"})
    plot_results(rows, args.output_dir / "square-rates.png")
    print(f"{len(rows)} exact area-reference checks passed; {len(fmc)} published derivative markers read.")
    print("CAD checks passed at 1/4, 1/2, and 3/4.")
    print("Full coincidence:", rows[10])
    print(f"All unit planar twists: the squared minimax error is exactly {bound_squared}.")


if __name__ == "__main__":
    main()
