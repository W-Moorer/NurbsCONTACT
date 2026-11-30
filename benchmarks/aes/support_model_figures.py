"""Draw the contact models in millimetres; force labels come from the reference solutions."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

from rotating_rigid_reference import PADS, integrate, mechanics, minimum

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/AES/figures"
BLUE, PALE, DARK = "#527584", "#d9e5e9", "#213940"
TEAL, RUST, LIGHT = "#16796f", "#b45124", "#f6e3d7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.7})


def panels(names, width=7, height=2.15, ratios=None):
    fig, axes = plt.subplots(
        1,
        len(names),
        figsize=(width, height),
        squeeze=False,
        gridspec_kw={"width_ratios": ratios} if ratios else None,
    )
    fig.subplots_adjust(left=0.022, right=0.985, top=0.78, bottom=0.09, wspace=0.22)
    for i, (ax, title) in enumerate(zip(axes[0], names)):
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{chr(97+i)}   {title}", loc="left", fontsize=8.4, weight="medium", pad=5)
    return fig, axes[0]


def polygon(ax, xy, color, ec=DARK, **kwargs):
    ax.add_patch(Polygon(xy, closed=True, facecolor=color, edgecolor=ec, lw=0.75, **kwargs))


def arrow(ax, p, q, color=DARK):
    ax.add_patch(
        FancyArrowPatch(
            p, q, arrowstyle="-|>", mutation_scale=10, color=color, linewidth=1.05, shrinkA=0, shrinkB=0
        )
    )


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), metadata={"Creator": "NurbsCONTACT / Matplotlib"})
    plt.close(fig)


def rocking():
    from scipy.optimize import minimize_scalar

    sol = integrate(5e-5, 1e-10)
    t_peak = minimize_scalar(
        lambda t: -mechanics(sol.sol(t))[2][1],
        method="bounded",
        bounds=tuple(sol.t_events[0]),
        options={"xatol": 1e-12},
    ).x
    fig, axes = panels(
        ["Initial configuration", "Maximum secondary load", "Final configuration"], height=1.94
    )
    for ax, t in zip(axes, [0, t_peak, 0.02]):
        x = sol.sol(t)
        rot, gap, normal, *_ = mechanics(x)
        # Overhead view in world-horizontal axes, centred on the translating COM.
        for i, (p, force) in enumerate(zip(PADS, normal)):
            c, k, uv, _ = p
            ring = c + np.column_stack((uv, k * np.sum(uv**2, axis=1)))
            ring = 1000 * (ring @ rot.T)[:, :2]
            active = force > 0
            color = RUST if i else TEAL
            polygon(
                ax,
                ring,
                LIGHT if i and active else PALE if active else "white",
                ec=color if active else BLUE,
                linestyle="-" if active else "--",
            )
            if active:
                foot = 1000 * (rot @ minimum(rot[2], p))[:2]
                ax.plot(*foot, "o", color=color, ms=4, mec="white", mew=0.55, zorder=4)
            ax.text(
                *[ring[:, 0].mean(), 20],
                f"{force:.1f} N",
                ha="center",
                color=color if active else BLUE,
                fontsize=8,
            )
        ax.plot(0, 0, marker="+", color=DARK, ms=7, mew=1.1)
        ax.annotate("COM", (0, 0), xytext=(5, 2), textcoords="offset points", fontsize=6.6)
        ax.text(0.5, -0.11, f"{t*1000:.2f} ms", transform=ax.transAxes, ha="center", color=DARK)
        ax.set(xlim=(-9, 48), ylim=(-17, 24))
    save(fig, "free-rigid-footprints")


def aperture():
    dim = json.loads((ROOT / "results/aes/contact-research/aperture/events.json").read_text())[
        "dimensions_mm"
    ]
    r_hole, r_sphere, depth = dim["bore_radius"], dim["sphere_radius"], dim["penetration"]
    disk = np.sqrt(depth * (2 * r_sphere - depth))
    fig, grid = plt.subplots(2, 2, figsize=(7, 3.7))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.91, bottom=0.08, wspace=0.24, hspace=0.48)
    plan, ax, az, zoom = grid.ravel()
    for i, (pane, title) in enumerate(
        zip(
            grid.ravel(),
            [
                "Twin support over the plate",
                "Radial section",
                "At the threshold",
                "Local rim at peak approach",
            ],
        )
    ):
        pane.set_aspect("equal")
        pane.axis("off")
        pane.set_title(f"{chr(97+i)}   {title}", loc="left", fontsize=9, weight="medium", pad=5)
    plan.add_patch(Rectangle((-80, -35), 160, 70, facecolor=PALE, edgecolor=DARK, lw=0.75))
    plan.add_patch(Circle((0, 0), 5, fc="white", ec=DARK, lw=0.9))
    centre = (r_hole - disk) * np.array([1, 1]) / np.sqrt(2)
    for point, color, name in [(centre, RUST, "Rim"), (centre + [50, 0], TEAL, "Primary")]:
        plan.add_patch(Circle(point, 20, fc="none", ec=BLUE, ls="--", lw=0.65))
        plan.add_patch(Circle(point, disk, fc=color, ec=color, lw=0.7))
        plan.text(point[0], point[1] - 27, name, ha="center", fontsize=7, color=DARK)
    plan.set(xlim=(-82, 82), ylim=(-37, 37))
    # True sphere section and plate rim; field of view clips the sphere above the plate.
    cx = r_hole - disk
    u = np.linspace(-12, 11, 400)
    bot = r_sphere - depth - np.sqrt(r_sphere**2 - (u - cx) ** 2)
    ax.fill_between(u, bot, 9, facecolor=PALE, edgecolor=BLUE, linewidth=0.8)
    for a, b in [(-12, -5), (5, 11)]:
        thickness = dim["plate_xyz"][2][1] - dim["plate_xyz"][2][0]
        ax.add_patch(Rectangle((a, -thickness), b - a, thickness, fc="#9bb0b7", ec=DARK, lw=0.75))
    ax.text(-2, 4.8, "Spherical crown", ha="center")
    ax.text(0, -1.45, "Ø10 mm", ha="center", fontsize=7)
    ax.plot(5, 0, "o", ms=4, color=RUST)
    ax.set(xlim=(-11, 10), ylim=(-5.2, 7.5))
    az.add_patch(Rectangle((-7, -7), 14, 14, fc="#c9d6da", ec="none"))
    az.add_patch(Circle((0, 0), 5, fc="white", ec=DARK, lw=0.95))
    az.add_patch(Circle((cx, 0), disk, fc=LIGHT, ec=RUST, lw=0.95))
    az.plot([0, cx], [0, 0], ":", color=DARK, lw=0.75)
    az.plot([0, cx], [0, 0], "+", ms=5, color=DARK)
    az.plot(5, 0, "o", color=RUST, ms=3)
    az.set(xlim=(-6.1, 6.1), ylim=(-6.1, 6.1))
    # Equal magnification in each inset. Coordinates relative to the rim normal.
    for row, (b, label) in enumerate([(-0.05, "Clear"), (0, "Grazing"), (0.05, "Loaded")]):
        sub = zoom.inset_axes([row / 3 + 0.022, 0.18, 0.285, 0.72])
        y = np.linspace(-0.40, 0.40, 120)
        plate = np.sqrt(r_hole**2 - y**2) - r_hole
        crown = b - disk + np.sqrt(disk**2 - y**2)
        sub.fill_betweenx(y, plate, 0.115, fc=PALE)
        sub.fill_betweenx(y, -0.12, crown, fc=LIGHT)
        sub.fill_betweenx(y, plate, crown, where=crown > plate, fc=RUST)
        sub.plot(plate, y, color=DARK, lw=0.85)
        sub.plot(crown, y, color=RUST, lw=0.85)
        sub.set(xlim=(-0.12, 0.115), ylim=(-0.40, 0.40), aspect="equal")
        sub.axis("off")
        zoom.text((row + 0.5) / 3, 0.09, label, ha="center", transform=zoom.transAxes, fontsize=7)
    zoom.set_aspect("auto")
    save(fig, "aperture-rim-model")


def shoe():
    fig, (ax, section) = panels(["Guided shoe and two rails", "Two wells on the left rail"], height=2.0)
    ax.add_patch(Rectangle((-0.57, 0.03), 1.14, 0.14, fc=PALE, ec=BLUE, lw=0.8))
    for a, b in [(-0.5625, -0.4375), (0.5, 0.5625)]:
        ax.add_patch(Rectangle((a, -0.11), b - a, 0.135, fc=TEAL, ec=DARK, lw=0.7))
    ax.text(0, 0.10, "10 kg", ha="center")
    arrow(ax, (0, 0.48), (0, 0.205), RUST)
    ax.text(0.06, 0.35, "Applied load", color=RUST, fontsize=8)
    ax.set(xlim=(-0.65, 0.65), ylim=(-0.15, 0.54))
    for mid, base in [(-531.25, -80 * 2**-20 * 1000), (-468.75, 38 * 2**-20 * 1000)]:
        x = np.linspace(mid - 31.25, mid + 31.25, 121)
        h = base + (1000 * 2**-10 - base) * ((x - mid) / 31.25) ** 2
        section.fill_between(x, -h, -1.3, fc=PALE, ec=BLUE, lw=0.8)
        section.plot(mid, -base, marker="o", ms=4, color=TEAL if mid < -500 else RUST)
    section.plot([-562.5, -437.5], [-0.10, -0.10], color=DARK, ls="--", lw=0.85)
    section.text(-500, 0.28, "Shoe at a representative closure", ha="center", fontsize=7)
    section.text(-500, -1.68, "125 mm span  ·  height exaggerated", ha="center", fontsize=7)
    section.set(xlim=(-565, -435), ylim=(-1.8, 0.6), aspect="auto")
    save(fig, "two-rail-shoe-model")


def equipment(result):
    study = json.loads(result.read_text())
    fig, (ax, plan) = panels(["Base and loading", "Mount positions in plan"], height=2.8, ratios=[1.2, 1])

    # Orthographic axonometric envelope. The forces themselves act at the support extrema.
    def iso(x, y, z):
        return np.array([0.85 * x - 0.52 * y, 0.29 * x + 0.46 * y + z])

    def face(xyz, color):
        polygon(ax, [iso(*v) for v in xyz], color)

    a, b = np.asarray(study["envelope_m"][:2]) * 500
    base = 30
    for pts, color in [
        ([(-a, -b, base), (a, -b, base), (a, -b, base + 300), (-a, -b, base + 300)], "#9eb7c0"),
        ([(-a, -b, base), (-a, b, base), (-a, b, base + 300), (-a, -b, base + 300)], "#7897a3"),
        ([(-a, -b, base + 300), (a, -b, base + 300), (a, b, base + 300), (-a, b, base + 300)], PALE),
    ]:
        face(pts, color)
    ax.text(*iso(-70, 20, 335), "120 kg", ha="center", va="center", color=DARK)
    p = iso(30, -90, 500)
    q = iso(140, -90, 420)
    ax.add_patch(
        FancyArrowPatch(
            p, q, connectionstyle="arc3,rad=-.50", arrowstyle="-|>", mutation_scale=11, color=RUST, lw=1.4
        )
    )
    ax.text(*iso(80, -90, 550), "Applied moment", ha="center", color=RUST)
    ax.set(xlim=(-455, 450), ylim=(-258, 595))
    plan.add_patch(Rectangle((-a, -b), 2 * a, 2 * b, fc="#f2f6f7", ec=BLUE, lw=0.85))
    nominal = study["cases"]["nominal"]
    pads = [*(1000 * np.asarray(study["foot_xy_m"])), (1000 * nominal["arm_m"], 1000 * study["stop_y_m"])]
    for i, (x, y) in enumerate(pads):
        color = TEAL if i < 3 else RUST
        plan.plot(x, y, marker="o" if i < 3 else "D", color=color, ms=7)
        plan.annotate(
            f"P{i+1}", (x, y), xytext=(0, -13), textcoords="offset points", ha="center", color=color
        )
    plan.plot(0, 0, marker="+", color=DARK, ms=7)
    plan.annotate("COM", (0, 0), xytext=(7, -2), textcoords="offset points", fontsize=7)
    alternatives = {
        (1000 * c["arm_m"] * c["side"], 1000 * study["stop_y_m"]) for c in study["cases"].values()
    }
    for xy in sorted(alternatives - {pads[-1]}):
        plan.plot(*xy, ls="none", marker="D", ms=5, markerfacecolor="white", markeredgecolor=RUST)
    plan.text(0, -285, "640 × 480 mm footprint", ha="center", fontsize=8)
    plan.set(xlim=(-350, 350), ylim=(-310, 265))
    save(fig, "equipment-base-model")


def reactions():
    folder = ROOT / "results/aes/contact-research/support-base"
    study = json.loads((folder / "results.json").read_text())
    trace = np.genfromtxt(folder / "trace.csv", delimiter=",", names=True)
    forces = np.column_stack([trace[key] for key in ["foot_A_N", "foot_B_N", "foot_C_N", "stop_N"]])
    pts = 1000 * np.array([*study["foot_xy_m"], [study["cases"]["nominal"]["arm_m"], study["stop_y_m"]]])
    fig, axes = panels(["Gravity preload", "Largest sampled stop force", "End of the traverse"], height=2.26)
    for ax, idx in zip(axes, [0, np.argmax(forces[:, 3]), len(trace) - 1]):
        ax.add_patch(Rectangle((-320, -240), 640, 480, fc="#f6f8f8", ec=BLUE, lw=0.75))
        for i, ((x, y), f) in enumerate(zip(pts, forces[idx])):
            color = TEAL if i < 3 else RUST
            ax.scatter(
                x,
                y,
                s=max(9, 0.27 * f),
                marker="o" if i < 3 else "D",
                lw=0.75,
                facecolor=color if f > 0 else "white",
                edgecolor=color,
            )
            ax.annotate(
                f"{f:.0f} N",
                (x, y),
                xytext=(0, -13),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                color=DARK,
            )
        ax.plot(0, 0, "+", color=DARK, ms=6)
        ax.text(0.5, -0.08, f"{1000*trace['time_s'][idx]:.2f} ms", transform=ax.transAxes, ha="center")
        ax.set(xlim=(-365, 365), ylim=(-285, 255))
    save(fig, "equipment-base-reactions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("figures", nargs="+", choices=["rocking", "aperture", "equipment", "shoe", "reactions"])
    args = p.parse_args()
    for name in args.figures:
        if name == "equipment":
            equipment(ROOT / "results/aes/contact-research/support-base/results.json")
        else:
            {"rocking": rocking, "aperture": aperture, "shoe": shoe, "reactions": reactions}[name]()
