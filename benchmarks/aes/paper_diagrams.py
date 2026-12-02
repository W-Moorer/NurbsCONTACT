"""Draw the three method diagrams and the workflow used in the AES paper."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.path import Path as MplPath
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch
import numpy as np


INK = "#1b2c3e"
BLUE = "#2d6595"
GREEN = "#187c72"
AMBER = "#aa5d1b"
PALE = "#edf3f8"
GRID = "#dce7ee"

plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "mathtext.fontset":"stix",
                     "pdf.fonttype":42, "text.color":INK, "axes.labelcolor":INK,
                     "xtick.color":INK, "ytick.color":INK, "axes.edgecolor":INK})


def save(fig, output, name):
    fig.savefig(output/f"{name}.pdf", bbox_inches="tight", facecolor="white", pad_inches=.06)
    plt.close(fig)


def interval(ax, lower, upper, y, color):
    ax.plot([lower,upper],[y,y],color=color,lw=2.6,solid_capstyle="round")
    ax.plot([lower,upper],[y,y],"|",color=color,ms=12,mew=2)


def canvas(height):
    fig = plt.figure(figsize=(7.2, height / 100))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 720), ylim=(0, height), aspect="equal")
    ax.axis("off")
    return fig, ax


def label(ax, x, y, text, *, size=9.3, color=INK, **style):
    return ax.text(x, y, text, fontsize=size, color=color, va="center", **style)


def heading(ax, x, y, key, title):
    label(ax, x, y, key, size=10.9, color=GREEN, weight="bold")
    label(ax, x + 21, y, title, size=10.9, weight="semibold")


def stroke(ax, start, end, color=INK, lw=1, **kwargs):
    ax.plot(*zip(start, end), color=color, lw=lw, solid_capstyle="round", **kwargs)


def arrow(ax, start, end, color=INK, style="-|>", size=9):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=size,
            shrinkA=0,
            shrinkB=0,
            lw=1.05,
            color=color,
        )
    )


def dot(ax, point, color, radius=2.6):
    ax.add_patch(Circle(point, radius, facecolor=color, edgecolor="white", lw=0.65, zorder=5))


def publish(fig, output, name):
    fig.savefig(
        output / (name + ".pdf"), facecolor="white", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


def cad_face(ax):
    # Oblique view of a cylindrical face bounded by a clipped parameter domain.
    def project(u, v):
        u, v = np.broadcast_arrays(u, v)
        return np.stack(
            np.broadcast_arrays(130 + 91 * u + 35 * v, 154 - 25 * u + 50 * v + 49 * u**2), axis=-1
        )

    def top(u):
        return np.minimum(0.85, 1.23 - 0.85 * u)

    u = np.linspace(-0.90, 0.98, 130)
    v0 = -0.83
    strips = np.linspace(v0, 1, 47)
    colors = mpl.colors.LinearSegmentedColormap.from_list("face", ["#b0c8cc", "#d7e8e6", "#e9f2ee"])
    polygons = []
    for a, b in zip(strips[:-1], strips[1:]):
        polygons.append(
            np.vstack(
                (project(u, np.minimum(a, top(u))), project(u[::-1], np.minimum(b, top(u[::-1]))))
            )
        )
    ax.add_collection(
        PolyCollection(
            polygons,
            facecolors=colors(np.linspace(0, 1, len(polygons))),
            edgecolors="face",
            linewidths=0.25,
        )
    )
    for v in np.linspace(v0, 0.85, 7)[1:-1]:
        valid = v <= top(u)
        ax.plot(*project(u[valid], v).T, color="#819f9e", lw=0.58)
    for ui in np.linspace(u[0], u[-1], 9)[1:-1]:
        ax.plot(*project(ui, [v0, top(ui)]).T, color="#819f9e", lw=0.58)
    rim = np.vstack((project(u, v0), project(u[::-1], top(u[::-1])), project(u[0], v0)))
    ax.plot(*rim.T, color=INK, lw=1.18)
    cut = u >= ((1.23 - 0.85) / 0.85)
    ax.plot(*project(u[cut], top(u[cut])).T, color=AMBER, lw=2.8)
    target = project(0.8, top(0.8))
    ax.plot([target[0], 225, 225], [target[1], 232, 241], color=AMBER, lw=0.85)
    label(ax, 225, 251, "Trim edge", size=8.6, color=AMBER, ha="center")
    anchor = project(-0.34, -0.37)
    ax.plot([anchor[0], anchor[0] - 9, 64], [anchor[1], 101, 101], color=INK, lw=0.75)
    label(ax, 20, 90, "Parameter lines", size=8.6)


def workflow(output):
    fig, ax = canvas(307)
    heading(ax, 15, 291, "A", "Prepare the CAD face")
    cad_face(ax)
    label(ax, 16, 54, "Store the surface and its physical", size=9.2)
    label(ax, 16, 37, "trim curves in material coordinates.", size=9.2)
    # Only the fork occupies the centre gutter. Each lane ends before its caption.
    stroke(ax, (249, 151), (268, 151), color=BLUE)
    stroke(ax, (268, 82), (268, 224), color=BLUE)
    for y in (82, 224):
        arrow(ax, (268, y), (292, y), BLUE, size=8)

    heading(ax, 302, 291, "B", "Evaluate a trial pose")
    x = np.linspace(304, 451, 100)
    lower = 204 + 0.00062 * (x - 375) ** 2
    upper = 225 + 0.0035 * (x - 375) ** 2
    ax.fill_between(x, lower - 9, lower, color="#cedde0")
    ax.fill_between(x, upper, upper + 9, color="#c6e1d9")
    ax.plot(x, lower, color=BLUE, lw=1.4)
    ax.plot(x, upper, color=GREEN, lw=1.4)
    arrow(ax, (375, 223), (375, 206), INK, style="<->", size=7)
    label(ax, 386, 215, "$g$")
    label(ax, 475, 250, "Normal load at this pose", weight="semibold")
    label(ax, 475, 226, r"$\lambda=k\,[s-g]_+$", size=13)
    label(ax, 475, 199, r"Return $\widehat{F}$ and its error bound $\eta$.")
    label(ax, 475, 178, "Test the residual for convergence.", color=BLUE)
    stroke(ax, (301, 154), (701, 154), color=GRID, lw=0.8)

    heading(ax, 302, 135, "C", "Search a prescribed motion")
    ax.fill_between([303, 336], 58, 63, color="#cedde0")
    ax.fill_between([408, 451], 58, 63, color="#cedde0")
    for x0, x1 in [(303, 336), (408, 451)]:
        stroke(ax, (x0, 63), (x1, 63), BLUE, 1.5)
    for y, c, ls in [(110, "#9cbab7", "--"), (81, GREEN, "-")]:
        stroke(ax, (353, y), (396, y), c, 1.65, ls=ls)
    arrow(ax, (344, 108), (344, 83), GREEN, size=8)
    stroke(ax, (396, 81), (408, 63), AMBER, 1.4)
    for pt in [(396, 81), (408, 63)]:
        dot(ax, pt, AMBER)
    label(ax, 475, 101, "First entry into the layer", weight="semibold")
    label(ax, 475, 78, "Exclude separated cell–time pairs.")
    label(ax, 475, 57, "Verify a point pair on the CAD faces.")
    label(ax, 475, 34, r"With a witness, $t_-\leq t^*\leq t_+$.", color=BLUE)
    publish(fig, output, "workflow")


def residual(output):
    fig, ax = canvas(302)
    heading(ax, 14, 284, "A", "From penetration to force")
    heading(ax, 350, 284, "B", "Test the residual interval")
    # Draw a local section, with the activation plane s above the reference surface.
    x = np.linspace(26, 223, 160)
    surface = 185 + 0.0018 * (x - 125) ** 2
    ax.fill_between(x, surface, surface + 12, color="#c9e2da")
    ax.plot(x, surface, color=GREEN, lw=1.65)
    ax.fill_between([27, 222], 151, 158, color="#cddbe1")
    stroke(ax, (27, 158), (222, 158), BLUE, 1.6)
    stroke(ax, (27, 202), (222, 202), AMBER, 0.95, ls=(0, (4, 3)))
    arrow(ax, (125, 201), (125, 186), INK, style="<->", size=6)
    dot(ax, (125, 185), GREEN, 2.45)
    label(ax, 233, 201, "Activation level $s$", size=8.5, color=AMBER)
    label(ax, 233, 158, "Fixed face", size=8.5, color=BLUE)
    label(ax, 139, 192, r"$\delta$", size=9.4)
    label(ax, 26, 249, r"$\delta=s-g=100$ µm", size=11.6)
    label(ax, 26, 229, r"$k=1$ N/µm", size=9.6)
    label(ax, 26, 127, r"Coarse   $\delta=100\pm0.60$ µm", size=9.5)
    label(ax, 26, 109, r"Refined  $\delta=100\pm0.10$ µm", size=9.5)
    label(ax, 26, 83, r"$F=k\delta$     and     $R=90.8\,\mathrm{N}-0.9 F$", size=10.8)
    stroke(ax, (339, 74), (339, 261), color=GRID, lw=0.9)

    # Scalar HHT sample with alpha = -0.10 and an exact prior force.
    def residual_bounds(eta):
        return 90.8 - 0.9 * np.array([100 + eta, 100 - eta])

    old = np.array([1.16, 1.34])
    coarse, tight = residual_bounds(0.6), residual_bounds(0.1)
    tol = 1.0
    assert coarse[0] < tol < coarse[1] and tight[1] <= tol < old[0]
    assert tight[1] < old[0] <= coarse[1]

    def rx(v):
        return 370 + 157 * v

    ax.fill_betweenx([117, 245], rx(0), rx(tol), color="#eef5f1")
    stroke(ax, (rx(tol), 117), (rx(tol), 245), GREEN, 1, ls=(0, (4, 2)))
    label(ax, rx(tol), 254, r"$\tau=1.00$ N", size=9, ha="center", color=GREEN)
    for y, span, color, state, decision in [
        (218, old, BLUE, "Current trial", "Iterate"),
        (177, coarse, AMBER, "Candidate", "Refine force"),
        (136, tight, GREEN, "Same candidate", "Converged"),
    ]:
        interval(ax, rx(span[0]), rx(span[1]), y, color)
        label(
            ax,
            (rx(span[0]) + rx(span[1])) / 2,
            y + 11,
            f"{span[0]:.2f}–{span[1]:.2f}",
            ha="center",
            size=8.3,
            color=color,
        )
        label(ax, 619, y + 6, state, size=8.1, color=INK)
        label(ax, 619, y - 8, decision, size=8.6, color=color, weight="semibold")
    stroke(ax, (rx(0), 115), (rx(1.38), 115), INK, 0.7)
    for tick in (0, 0.5, 1):
        stroke(ax, (rx(tick), 115), (rx(tick), 111), INK, 0.7)
        label(ax, rx(tick), 101, f"{tick:g}", size=8.6, ha="center")
    label(ax, 481, 83, r"Residual norm $\|R\|_\infty$ (N)", size=9.5, ha="center")
    stroke(ax, (14, 64), (705, 64), color=GRID, lw=0.9)
    heading(ax, 14, 45, "C", "Certify descent")
    label(ax, 187, 45, "Coarse candidate", size=9.3, weight="semibold", color=AMBER)
    label(ax, 187, 23, "1.34 ≥ 1.16 N   ·   unresolved", size=9.3)
    label(ax, 453, 45, "Refined candidate", size=9.3, weight="semibold", color=GREEN)
    label(ax, 453, 23, "0.89 < 1.16 N   ·   descent certified", size=9.3)
    publish(fig, output, "principle-residual")


def event(output):
    # Disk and perforated planar face from clearance_followup.cpp, audit_edges().
    records = Path(__file__).resolve().parents[2] / "results/aes/event-accuracy.csv"
    with records.open(encoding="utf-8", newline="") as file:
        row = next(
            r
            for r in csv.DictReader(file)
            if r["scene"] == "trim-edge--10000nm" and r["method"] == "ordinary" and r["repeat"] == "0"
        )
    s = 0.03125  # activation distance in mm
    radial = s + float(row["gap_from_threshold_nm"]) * 1e-6
    z0 = 0.375
    disk_radius = 0.25
    hole_radius = 1.0
    eccentricity = hole_radius - disk_radius - radial
    left, right = map(float, (row["safe_prefix"], row["witness_time"]))
    witness = 1000 * float(row["witness_gap_bound_mm"])
    first = z0 - np.sqrt(s * s - radial * radial)
    np.testing.assert_allclose(first, float(row["analytic_time"]), rtol=0, atol=1e-14)
    assert row["status"] == "hit" and left <= first <= right
    assert 1000 * np.hypot(radial, z0 - right) <= witness + 1e-10 and witness <= 1000 * s
    fig, ax = canvas(377)
    heading(ax, 15, 357, "A", "Disk descending into an opening")
    heading(ax, 362, 357, "B", "Section through the nearest rim")

    def project(x, y, z=0):
        return np.stack(
            np.broadcast_arrays(155 + 31 * x - 16 * y, 255 + 5 * x + 12 * y + 104 * z), axis=-1
        )

    phi = np.linspace(0, 2 * np.pi, 241)
    square = project(np.array([-3, 3, 3, -3, -3]), np.array([-3, -3, 3, 3, -3]))
    rim = project(np.cos(phi) * hole_radius, np.sin(phi) * hole_radius)
    outer = MplPath(square, closed=True)
    hole = MplPath(rim[::-1], closed=True)
    plate = PathPatch(
        MplPath.make_compound_path(outer, hole), facecolor="#cfdee3", edgecolor=BLUE, lw=1.05
    )
    ax.add_patch(plate)
    for v in (-2, -1, 0, 1, 2):
        for line in [project(np.array([-3, 3]), v), project(v, np.array([-3, 3]))]:
            ax.plot(*line.T, lw=0.55, color="#b1c6cf", clip_path=plate)
    ax.plot(*rim.T, color=BLUE, lw=1.1)
    disc = project(eccentricity + disk_radius * np.cos(phi), disk_radius * np.sin(phi), z0)
    ax.fill(*disc.T, color="#5aab9c", ec=GREEN, lw=1.25, zorder=4)
    arrow(ax, (193, 294), (193, 271), GREEN, size=8)
    label(ax, 99, 320, "Disk", size=9.1, color=GREEN)
    stroke(ax, (129, 313), tuple(disc[110]), GREEN, 0.8)
    target = tuple(project(1, 0))
    dot(ax, target, AMBER, 3)
    ax.plot([target[0], 226, 240], [target[1], 211, 211], color=AMBER, lw=0.85)
    label(ax, 245, 211, "Inner rim", size=9, color=AMBER)
    label(ax, 15, 190, "Hole radius 1 mm   ·   Disk radius 0.25 mm", size=8.9)

    # Show the two physical faces edge-on, both with zero CAD thickness.
    q = np.array([551.0, 229.0])
    scale = 2.42  # drawing units per micrometre, identical on both section axes
    p = q + scale * np.array([-1000 * radial, 1000 * (z0 - right)])
    theta = np.linspace(np.pi / 2, np.pi, 96)
    layer = q + scale * 1000 * s * np.c_[np.cos(theta), np.sin(theta)]
    ax.fill(*np.vstack((q, layer)).T, fc="#f9efdc", ec="none")
    ax.plot(*layer.T, color=AMBER, lw=0.85, ls=(0, (4, 3)))
    stroke(ax, tuple(q), (695, q[1]), BLUE, 2)
    stroke(ax, (380, p[1]), tuple(p), GREEN, 2)
    stroke(ax, tuple(q), tuple(p), INK, 1.45)
    dot(ax, p, GREEN, 3.6)
    dot(ax, q, BLUE, 3.6)
    label(ax, p[0] - 3, p[1] + 14, "Disk point", ha="right", size=8.6, color=GREEN)
    label(ax, q[0] + 7, q[1] - 12, "Plate point", size=8.6, color=BLUE)
    label(ax, 565, 310, "Activation layer", size=9, color=AMBER)
    label(ax, 565, 293, r"$s=31.25$ µm", size=9, color=AMBER)
    stroke(ax, (559, 306), tuple(layer[8]), AMBER, 0.8)
    label(ax, 372, 249, "Radial gap", color=INK, size=8.7)
    label(ax, 372, 232, f"{radial*1000:.2f} µm", color=INK, size=9.4)
    stroke(ax, (p[0], p[1] - 3), (p[0], q[1] - 7), INK, 0.65, ls=(0, (2, 2)))
    arrow(ax, (p[0], q[1] - 4), (q[0] - 1, q[1] - 4), INK, style="<->", size=6)
    label(
        ax,
        365,
        190,
        rf"At $t_+$, the CAD pair gives $d^+\leq {np.ceil(witness*1000)/1000:.3f}$ µm",
        size=9.0,
    )
    stroke(ax, (14, 174), (706, 174), color=GRID, lw=0.85)

    heading(ax, 15, 153, "C", "Locate the first entry into the contact layer")
    stroke(ax, (493, 153), (510, 153), INK, 1.65)
    label(ax, 515, 153, "Analytic", size=8.4)
    ax.plot(597, 153, "D", color=GREEN, ms=4.2)
    label(ax, 605, 153, "CAD bound", size=8.4)
    chart = fig.add_axes((0.112, 0.131, 0.846, 0.195))
    t = np.linspace(left - 0.00020, right + 0.00015, 301)
    distance = 1000 * np.hypot(radial, z0 - t)
    chart.axvspan(t[0], left, color="#e8f0f4", lw=0)
    chart.axvspan(left, right, color="#e2eee8", lw=0)
    chart.plot(t, distance, color=INK, lw=1.65)
    chart.axhline(1000 * s, lw=1, color=AMBER, ls=(0, (4, 2)))
    for bound in (left, right):
        chart.axvline(bound, color="#6b807e", lw=0.72, ls=":")
    chart.plot(first, 1000 * s, "o", mfc="white", mec=INK, ms=4.8, mew=1.1)
    chart.plot(right, witness, "D", mfc=GREEN, mec="white", mew=0.7, ms=6)
    chart.text(
        0.98,
        0.88,
        r"$s=31.25$ µm",
        ha="right",
        va="top",
        transform=chart.transAxes,
        color=AMBER,
        fontsize=8.6,
    )
    chart.set(
        xlim=(t[0], t[-1]),
        ylim=(30.91, 31.47),
        yticks=[31.0, 31.25],
        xticks=[left, right],
        xticklabels=[r"$t_-$" + "  " + f"{left:.6f}", r"$t_+$" + "  " + f"{right:.6f}"],
        ylabel="Distance (µm)",
        xlabel="Normalized path time",
    )
    chart.spines[["top", "right"]].set_visible(False)
    chart.spines[["left", "bottom"]].set_color("#a8b7bd")
    chart.tick_params(labelsize=8.6, length=3, width=0.7)
    label(ax, 98, 134, "Certified inactive", size=8.6, color=BLUE)
    label(ax, 345, 134, "Onset bracket", size=8.6, color=GREEN)
    publish(fig, output, "principle-event")


def reuse(output):
    fig,ax = plt.subplots(figsize=(7.25,2.67),layout="constrained")
    ax.set(xlim=(0,4.25),ylim=(0,2.82),xticks=[],yticks=[])
    x = np.linspace(0,4.23,180)
    ax.fill_between(x,0,2.46-.5*x,where=x<=2.64,color=PALE,zorder=-3)
    ax.plot(x,2.46-.5*x,color=BLUE,lw=2.0,label=r"Transported lower bound $L_0-\Delta_{AB}$")
    ax.axhline(1.14,color=AMBER,ls="--",lw=1.2)
    ax.plot([2.64,2.64],[0,1.14],color=INK,ls=":",lw=.9)
    ax.text(4.17,1.25,r"Contact activation $s$",ha="right",color=AMBER)
    ax.text(.26,2.57,r"Stored lower bound $L_0$",color=BLUE)
    ax.plot([.82,3.31],[2.05,.805],"o",color=BLUE,ms=5)
    ax.text(.81,1.69,"Skip pair",ha="center",color=GREEN,weight="bold")
    ax.text(3.31,.50,"Query again",ha="center",color=AMBER,weight="bold")
    ax.set_xlabel(r"Upper bound on relative point travel $\Delta_{AB}$")
    ax.set_ylabel("Separation")
    for side in ("top","right"):
        ax.spines[side].set_visible(False)
    save(fig,output,"principle-reuse")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for draw in (residual,event,reuse,workflow):
        draw(args.output)


if __name__ == "__main__":
    main()
