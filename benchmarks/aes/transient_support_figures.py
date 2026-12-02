"""Draw the manuscript comparisons from archived measurements, solutions and mesh assets."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from shapely import get_parts, linestrings, polygonize, union_all
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/AES/figures"
CAM = ROOT / "results/contact_validation/measured-four/extensions"
RESEARCH = ROOT / "results/aes/contact-research"
GEAR = RESEARCH / "industrial-cases/reducer-curved/direct-rays"
INK, BLUE, RUST = "#233940", "#27728a", "#b95331"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cam():
    data = pd.read_csv(CAM / "cam-moment-measured.csv")
    paired = pd.read_csv(CAM / "cam-moment-flanks.csv")
    fig = plt.figure(figsize=(7, 4.25), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 0.9))
    model = fig.add_subplot(grid[0, :])
    model.imshow(plt.imread(CAM / "cam-assembly.png"))
    model.axis("off")
    force, moment = (fig.add_subplot(grid[1, i]) for i in (0, 1))
    for _, turn in data.groupby("turn"):
        for ax, key in [(force, "Fz_N"), (moment, "My_Nm")]:
            ax.plot(turn.phase_deg, turn[key], color=BLUE, alpha=0.67, lw=0.85)
    force.axhline(80, color=INK, lw=0.8, ls="--")
    moment.axhline(0, color=INK, lw=0.6)
    for phase, marker, color in [(90, "o", RUST), (270, "s", INK)]:
        x = paired[f"phase_deg_{phase}"]
        force.scatter(
            x, np.full(len(x), 80), marker=marker, color=color, s=16, zorder=4
        )
        moment.scatter(
            x,
            paired[f"My_Nm_{phase}"],
            marker=marker,
            color=color,
            s=16,
            label="Rising at 80 N" if phase == 90 else "Falling at 80 N",
            zorder=4,
        )
    force.set_ylabel("Normal force (N)")
    moment.set_ylabel("Follower bending moment (N m)")
    moment.legend(frameon=False, fontsize=7, loc="lower right")
    for ax in [force, moment]:
        ax.set(xlabel="Cam angle from base (deg)", xticks=[0, 90, 180, 270, 360])
    fig.savefig(OUT / "cam-measured-moment.pdf", dpi=200)
    plt.close(fig)


def rotor():
    folder = RESEARCH / "rotating-events"
    reference = read(folder / "chen.json")["reference"]["closed_loop"]
    methods = read(folder / "bisection.json")["methods"]
    fig, ax = plt.subplots(figsize=(6.6, 2.12), layout="constrained")
    for when in reference["event_times_s"]:
        ax.axvline(1000 * when, lw=0.6, color="#99a3a5", ls=":")
    for data, label, color, marker, start in [
        (reference, "Independent reference", INK, "", 0),
        (methods["chen_local"]["feedback"], "Local patch CCD", RUST, "o", 1),
        (methods["bisection"]["feedback"], "Scalar bisection", BLUE, "s", 3),
    ]:
        ax.plot(
            1000 * np.asarray(data["sampled_times_s"]),
            data["sampled_speeds_rad_s"],
            color=color,
            marker=marker,
            ls="none" if marker else "-",
            lw=1.2,
            markersize=4,
            fillstyle="none",
            markevery=(start, 4),
            label=label,
        )
    ax.set(xlabel="Time (ms)", ylabel="Rotor speed (rad/s)")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.25))
    fig.savefig(OUT / "rotor-speed-comparison.pdf")
    plt.close(fig)


def free_body_impulse():
    data = read(RESEARCH / "rotating-events/free-rigid.json")
    fig, ax = plt.subplots(figsize=(2.7, 1.85), layout="constrained")
    for y, name, color in [
        (3, "reference", INK),
        (2, "endpoints", RUST),
        (1, "event", BLUE),
        (0, "uniform", "#338269"),
    ]:
        impulse = 1000 * data[name]["body_angular_impulse_Nms"][1]
        ax.plot([0, impulse], [y, y], lw=1, color=color)
        ax.plot(impulse, y, "o", color=color, ms=4)
    ax.axvline(0, ls=":", lw=0.8, color=INK)
    ax.set(
        yticks=range(4),
        yticklabels=["Uniform 0.25 ms", "Event-guided", "Endpoints", "Reference"],
        xlabel="Signed angular impulse (mN m s)",
        ylim=(-0.5, 3.5),
        xlim=(-10, 3),
    )
    fig.savefig(OUT / "free-body-impulses.pdf")
    plt.close(fig)


def reducer_history():
    with np.load(GEAR / "duty/shaft-history.npz") as data:
        t = data["time_s"]
        ref = data["reference_torque_Nm"]
        first = t <= 0.14
        fig, (ax, rms) = plt.subplots(1, 2, figsize=(7, 2.2), layout="constrained")
        ax.plot(1000 * t[first], ref[first], lw=0.85, color=INK, label="RecurDyn")
        for name, label, color in [
            ("mesh-p2-rays-n5-q1", "Fast mesh", RUST),
            ("cad-boundary", "CAD with trim search", BLUE),
        ]:
            torque = data[name + "_torque_Nm"]
            ax.plot(1000 * t[first], torque[first], lw=0.7, color=color, label=label)
            error = np.sqrt(np.cumsum((torque - ref) ** 2) / np.arange(1, len(t) + 1))
            rms.plot(t, error, lw=0.9, color=color)
            rms.plot(t[-1], error[-1], "o", ms=3, color=color)
        ax.set(xlabel="Startup time (ms)", ylabel="Output-shaft torque (N m)")
        rms.set(xlabel="Duty time (s)", ylabel="Cumulative RMS difference (N m)")
        ax.legend(loc="upper right", frameon=False, fontsize=7)
        fig.savefig(OUT / "reducer-duty-comparison.pdf")
        plt.close(fig)


def gear_slice(file, expected_hash, pose, z):
    """Intersect an archived posed triangle surface with the transverse cutting plane."""
    if hashlib.sha256(file.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"Unexpected mesh asset: {file}")
    with file.open("rb") as stream:
        magic, vertex_count, face_count = struct.unpack("<8sII", stream.read(16))
        if magic != b"NCRAY001":
            raise ValueError("Unrecognized ray mesh")
        points = 1000 * np.fromfile(stream, "<f8", 3 * vertex_count).reshape(-1, 3)
        faces = np.fromfile(stream, "<u4", 3 * face_count).reshape(-1, 3)
    rot = Rotation.from_rotvec(np.array(pose[3:6]) * pose[6])
    points = rot.apply(points) + 1000 * np.asarray(pose[:3])
    sides = points[:, 2] > z
    signs = sides[faces]
    tri = points[faces[signs.any(1) & ~signs.all(1)]]
    # Sorting each edge by vertex height gives identical arithmetic at shared edges.
    endpoints = np.empty((len(tri), 2, 2))
    count = np.zeros(len(tri), dtype=int)
    for a, b in [(0, 1), (1, 2), (2, 0)]:
        mask = (tri[:, a, 2] > z) != (tri[:, b, 2] > z)
        u, v = tri[mask, a], tri[mask, b]
        flip = u[:, 2] > v[:, 2]
        lo, hi = np.where(flip[:, None], v, u), np.where(flip[:, None], u, v)
        frac = (z - lo[:, 2]) / (hi[:, 2] - lo[:, 2])
        endpoints[mask, count[mask]] = lo[:, :2] + frac[:, None] * (
            hi[:, :2] - lo[:, :2]
        )
        count[mask] += 1
    if not (count == 2).all():
        raise ValueError("Ambiguous section of mesh")
    # The selected window is at the tooth tips, remote from the shaft bores.
    return union_all(get_parts(polygonize(linestrings(endpoints))))


def reducer(assets):
    check = GEAR / "independent"
    boxes = np.array(
        [row["box_mm"] for row in read(check / "coverage-501.json")["stages"]["2"]]
    )
    small = boxes[0]
    z = small[:, 2].mean()
    stage = next(s for s in read(check / "poses.json")["stages"] if s["stage"] == 2)
    pose = stage["poses"][stage["steps"].index(501)]
    manifest = read(GEAR / "assets.json")["expanded_mesh"]["n6"]["parts"]
    patch = box(*(small[0, :2] - 0.01), *(small[1, :2] + 0.01))
    for name, placement in zip(stage["parts"], (pose[:7], pose[7:]), strict=True):
        patch = patch.intersection(
            gear_slice(
                assets / (name + ".raymesh"), manifest[name]["sha256"], placement, z
            )
        )
    if patch.geom_type != "Polygon" or patch.area <= 0:
        raise ValueError("Missing helical tip footprint in the archived pose")
    xmin, ymin, xmax, ymax = patch.bounds
    if np.any(np.array([xmin, ymin]) < small[0, :2] - 1e-6) or np.any(
        np.array([xmax, ymax]) > small[1, :2] + 1e-6
    ):
        raise ValueError("Section escapes the recorded component bounds")

    fig = plt.figure(figsize=(7, 4.3), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.15))
    model = fig.add_subplot(grid[0, :])
    model.imshow(plt.imread(OUT / "reducer-model.png"))
    model.axis("off")
    overview, detail = (fig.add_subplot(grid[1, i]) for i in (0, 1))
    for i, (lo, hi) in enumerate(boxes):
        overview.add_patch(
            Rectangle(
                lo[[1, 2]],
                *(hi - lo)[[1, 2]],
                ec=RUST if i == 0 else BLUE,
                fc="none",
                lw=1,
            )
        )
    overview.plot(small[:, 1].mean(), z, "o", ms=8, mfc="none", mec=RUST)
    overview.set(
        xlim=(-9, 10),
        ylim=(20, 57),
        xlabel="Transverse position y (mm)",
        ylabel="Axial position z (mm)",
        title="Helical stage at 50.1 ms",
    )
    xy = np.asarray(patch.exterior.coords)[:-1]
    centre = xy.mean(0)
    _, _, directions = np.linalg.svd(xy - centre, full_matrices=False)
    uv = 1000 * (xy - centre) @ directions.T
    detail.fill(*uv.T, color="#e7b59d", ec=RUST, lw=0.9)
    detail.set(
        xlabel="Local long direction (µm)",
        ylabel="Local short direction (µm)",
        title=f"Small component at z = {z:.3f} mm",
    )
    fig.savefig(OUT / "helical-region-detail.pdf", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n6_assets", type=Path)
    args = parser.parse_args()
    mpl.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    cam()
    rotor()
    free_body_impulse()
    reducer_history()
    reducer(args.n6_assets)
