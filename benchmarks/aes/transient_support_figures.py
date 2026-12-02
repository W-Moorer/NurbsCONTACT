"""Draw the AES manuscript figures from archived physical and numerical records."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation
from shapely import get_parts, linestrings, polygonize, union_all
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/AES/figures"
CAM = ROOT / "results/contact_validation/measured-four/extensions"
RESEARCH = ROOT / "results/aes/contact-research"
EVENTS = RESEARCH / "rotating-events"
GEAR = RESEARCH / "industrial-cases/reducer-curved/direct-rays"
CASES = ROOT / "results/aes/candidate-curves/cases"
INK, TEAL, RUST, BLUE, PLUM = "#21333c", "#00776d", "#b84924", "#366497", "#795786"
MUTED, SOFT = "#52646a", "#e3f0ed"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def title(ax, letter, words):
    ax.set_title(f"{letter}   {words}", loc="left", pad=7, color=INK, fontweight="semibold")


def chart(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dde3e3", linewidth=0.55)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9daaaa")
    ax.tick_params(length=3, width=0.6, color="#839295")
    ax.margins(x=0)


def legend(fig, ax, columns, y=0.995):
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        frameon=False,
        ncol=columns,
        handlelength=2.4,
        columnspacing=1.6,
    )


def save(fig, name):
    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer())
    width, height = fig.get_size_inches()
    if min(bounds.x0, bounds.y0, width - bounds.x1, height - bounds.y1) < -0.005:
        raise ValueError(f"Content outside {name} canvas: {bounds.extents} for {width} x {height}")
    fig.savefig(OUT / (name + ".pdf"), dpi=250, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def render(ax, name, callouts):
    image = plt.imread(OUT / "render-sources" / (name + ".jpg"))
    ax.imshow(image, extent=(0, 1, 0, 1), aspect=image.shape[0] / image.shape[1])
    ax.axis("off")
    for label, target, anchor in callouts:
        ax.annotate(
            label,
            xy=target,
            xytext=anchor,
            ha="center",
            va="center",
            fontsize=8.7,
            bbox=dict(boxstyle="round,pad=.22", fc="white", ec="none", alpha=0.95),
            arrowprops=dict(arrowstyle="-", lw=0.8, color=INK, shrinkA=2, shrinkB=0),
        )
        ax.plot(*target, "o", ms=2.6, color=INK)


def cam():
    data = pd.read_csv(CAM / "cam-moment-measured.csv")
    paired = pd.read_csv(CAM / "cam-moment-flanks.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.65), gridspec_kw={"height_ratios": [1.22, 1]})
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.115, top=0.935, hspace=0.48, wspace=0.33)
    mech, detail, force, moment = axes.flat
    render(
        mech,
        "cam-assembly",
        [
            ("Follower", (0.183, 0.50), (0.18, 0.75)),
            ("Spring", (0.539, 0.704), (0.80, 0.82)),
            ("Driven shaft", (0.362, 0.316), (0.23, 0.17)),
        ],
    )
    render(
        detail,
        "cam-detail",
        [
            ("Contact", (0.481, 0.736), (0.77, 0.79)),
            ("Cam centre", (0.481, 0.307), (0.24, 0.15)),
            ("Shaft axis", (0.519, 0.307), (0.76, 0.20)),
        ],
    )
    title(mech, "A", "Spring-guided follower")
    title(detail, "B", "Cam–follower interface")
    for _, turn in data.groupby("turn"):
        for ax, key in [(force, "Fz_N"), (moment, "My_Nm")]:
            ax.plot(turn.phase_deg, turn[key], color=TEAL, alpha=0.59, lw=1)
    force.axhline(80, color=MUTED, lw=0.85, ls="--")
    moment.axhline(0, color=MUTED, lw=0.75)
    for phase, marker, color in [(90, "o", RUST), (270, "s", BLUE)]:
        x = paired[f"phase_deg_{phase}"]
        for ax, y in [(force, np.full(len(x), 80)), (moment, paired[f"My_Nm_{phase}"])]:
            ax.scatter(x, y, marker=marker, color=color, edgecolors="white", linewidths=0.45, s=23, zorder=5)
    for ax, letter, heading, ylabel in [
        (force, "C", "Two crossings at 80 N", "Normal force (N)"),
        (moment, "D", "Moment at the crossings", "Bending moment (N m)"),
    ]:
        title(ax, letter, heading)
        chart(ax)
        ax.set(
            xlabel="Angle from cam base (deg)", ylabel=ylabel, xlim=(0, 360), xticks=[0, 90, 180, 270, 360]
        )
    save(fig, "cam-measured-moment")


def cam_comparison():
    data = pd.read_csv(CAM / "cam-force.csv.gz")
    scores = pd.read_csv(CAM / "cam-scores.csv")
    methods = [
        ("newcam/cad", "NurbsCONTACT", TEAL, "-", None),
        ("cam-refined/mujoco-native-critical-64", "MuJoCo", RUST, "--", None),
        ("cam-refined/drake-64", "Drake", BLUE, ":", None),
        ("cam/recurdyn", "RecurDyn", PLUM, "none", "s"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.1), sharex="col", sharey="row")
    fig.subplots_adjust(left=0.11, right=0.985, top=0.83, bottom=0.13, hspace=0.34, wspace=0.15)
    for col, (rpm, d) in enumerate(data.groupby("rpm")):
        full, err = axes[:, col]
        x, measured = d.angle_deg, d.measured_N
        full.plot(x, measured, color=INK, lw=1.65, label="Measured")
        for name, label, color, ls, mk in methods:
            y = d[name + "_mean_N"]
            delta = y - measured
            np.testing.assert_allclose(
                np.sqrt(np.mean(delta**2)),
                scores.loc[(scores.rpm == rpm) & (scores.setting == name), "rmse_N"].item(),
            )
            for ax, v in [(full, y), (err, delta)]:
                ax.plot(
                    x,
                    v,
                    color=color,
                    ls=ls,
                    lw=1.05,
                    marker=mk,
                    markevery=(10, 27),
                    ms=3.3,
                    mfc="none",
                    mew=0.8,
                    label=label,
                )
        err.axhline(0, lw=0.65, color=MUTED, zorder=0)
        for ax, let, h in [(full, "AB"[col], f"{rpm} rpm"), (err, "CD"[col], "Signed force error")]:
            chart(ax)
            title(ax, let, h)
            ax.set(xticks=[-180, -90, 0, 90, 180], xlim=(-180, 180))
        err.set_xlabel("Angle from cam nose (deg)")
    axes[0, 0].set_ylabel("Normal force (N)")
    axes[1, 0].set_ylabel("Computed − measured (N)")
    legend(fig, axes[0, 0], 5)
    save(fig, "cam-force-comparison")


def rocker_model():
    cover = read(EVENTS / "step-cover.json")
    fig = plt.figure(figsize=(7.1, 3.8))
    grid = fig.add_gridspec(
        2, 2, height_ratios=[1.5, 1], left=0.165, right=0.98, top=0.93, bottom=0.125, hspace=0.49, wspace=0.17
    )
    body, patch = [fig.add_subplot(grid[0, i]) for i in range(2)]
    render(
        body,
        "rocker-assembly",
        [("Primary pad", (0.336, 0.180), (0.17, 0.37)), ("Offset pad", (0.597, 0.167), (0.78, 0.38))],
    )
    render(
        patch,
        "rocker-detail",
        [("Loaded area", (0.469, 0.50), (0.23, 0.19)), ("Trim edge", (0.660, 0.409), (0.81, 0.77))],
    )
    title(body, "A", "Free rocker on a plane")
    title(patch, "B", "Underside of the offset pad")
    ax = fig.add_subplot(grid[1, :])
    title(ax, "C", "Where a switch can occur on the initial trial")
    rows = [s for s in cover["sweep"] if s["lift_mm"] == 0 and not s["budget_exhausted"]]
    for i, row in enumerate(rows):
        for lo, hi in row["time_union_s"]:
            ax.barh(i, (hi - lo) * 1000, left=lo * 1000, height=0.48, color=TEAL, alpha=0.80)
    for i, t in enumerate(cover["reference_trial_events_s"]):
        ax.axvline(1000 * t, color=RUST, ls="--", lw=1.3)
        ax.text(t * 1000, -0.62, ["Entry", "Release"][i], ha="center", va="bottom", color=RUST, fontsize=8)
    ax.set(
        yticks=range(len(rows)),
        yticklabels=[f'{s["width_s"]*1e6:g} µs' for s in rows],
        xlabel="Time on initial trial (ms)",
        xlim=(0, 20),
        ylim=(len(rows) - 0.5, -1.1),
        xticks=[0, 5, 10, 15, 20],
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "free-rocker-model")


def rocker_response():
    case = read(CASES / "F01.json")
    samples = CASES / "F01.csv"
    if hashlib.sha256(samples.read_bytes()).hexdigest() != case["csv_sha256"]:
        raise ValueError("Free-body response record changed")
    data = pd.read_csv(samples)
    extra = case["extra"]
    t = data["Time (ms)"].to_numpy()
    ref = extra["physical_reference"]
    fig = plt.figure(figsize=(7.1, 4.95))
    grid = fig.add_gridspec(2, 2, left=0.11, right=0.965, bottom=0.11, top=0.85, wspace=0.35, hspace=0.51)
    force, moment, impulse = [fig.add_subplot(s) for s in [grid[0, 0], grid[0, 1], grid[1, :]]]
    for ax in [force, moment, impulse]:
        ax.axvspan(*(1000 * np.array(ref["events_s"])), color=SOFT, lw=0)
        ax.axhline(0, color=MUTED, lw=0.65)
        chart(ax)
        ax.set(xlim=(-0.2, 20.3), xticks=[0, 5, 10, 15, 20], xlabel="Time (ms)")
    for name, label, color, marker, offset in [
        ("DOP853", "DOP853", INK, None, 0),
        ("HHT event", "Event HHT", TEAL, "o", 1),
        ("MuJoCo", "MuJoCo", RUST, "^", 9),
        ("Drake", "Drake", BLUE, "s", 22),
        ("HHT endpoint", "Endpoint HHT", PLUM, "D", 0),
    ]:
        run = extra["runs"].get(name, ref)
        native = "accepted_time_s" in run
        tt = np.asarray(run["accepted_time_s"]) * 1000 if native else t
        m = np.asarray(run["accepted_body_My_Nm"] if native else data[name])
        f = np.asarray(run["accepted_secondary_N"] if native else extra["secondary_force_N"][name])
        j = cumulative_trapezoid(m, tt, initial=0)  # N m times ms gives mN m s
        np.testing.assert_allclose(j[-1], 1000 * run["body_angular_impulse_Nms"][1], atol=2e-4, rtol=0)
        endpoint = name == "HHT endpoint"
        for ax, y in [(force, f), (moment, m), (impulse, j)]:
            ls = "-" if marker is None else "none"
            if endpoint and ax is not impulse:
                ls = "--"
            ax.plot(
                tt,
                y,
                color=color,
                lw=1.65 if marker is None else 1.05,
                ls=ls,
                marker=marker,
                ms=4,
                mfc="none" if not endpoint else "white",
                mew=0.85,
                markevery=1 if endpoint else (offset, 10 if native else 46),
                label=label,
                clip_on=False,
            )
        if endpoint or name == "DOP853":
            impulse.annotate(
                f"{j[-1]:+.2f}",
                (tt[-1], j[-1]),
                xytext=(-7, 6 if endpoint else 6),
                textcoords="offset points",
                ha="right",
                color=color,
                fontsize=8.7,
            )
    for ax, let, h, y in [
        (force, "A", "Offset pad engages", "Secondary force (N)"),
        (moment, "B", "Load about the mass centre", "Moment about y (N m)"),
        (impulse, "C", "Angular momentum transferred to the body", "Angular impulse (mN m s)"),
    ]:
        title(ax, let, h)
        ax.set_ylabel(y)
    impulse.margins(y=0.22)
    legend(fig, force, 5)
    save(fig, "free-rocker-response")


def rotor():
    record = read(EVENTS / "chen.json")
    ref = record["reference"]["closed_loop"]
    methods = read(EVENTS / "bisection.json")["methods"]
    mech = record["mechanics"]
    phase = np.linspace(mech["initial_angle_rad"], mech["final_angle_rad"], mech["matched_angle_samples"])
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.55))
    fig.subplots_adjust(left=0.103, right=0.98, bottom=0.20, top=0.76, wspace=0.37)
    for ax in axes:
        chart(ax)
        for t in ref["event_times_s"]:
            ax.axvline(t * 1000, lw=0.7, color="#96a6a8", ls=":", zorder=0)
        ax.set(xlabel="Time (ms)", xticks=[0, 2, 4, 6, 8, 10])
    for item, label, color, marker, start in [
        (ref, "DOP853", INK, None, 0),
        (methods["chen_local"]["feedback"], "Local patch CCD", RUST, "s", 1),
        (methods["bisection"]["feedback"], "Scalar bisection", TEAL, "o", 3),
    ]:
        t = 1000 * np.asarray(item["sampled_times_s"])
        for ax, y in zip(axes, [np.rad2deg(phase), item["sampled_speeds_rad_s"]], strict=True):
            ax.plot(
                t,
                y,
                color=color,
                marker=marker,
                ls="none" if marker else "-",
                lw=1.6,
                ms=4.6,
                mfc="none",
                mew=0.9,
                markevery=(start, 4),
                label=label,
            )
    title(axes[0], "A", "Rotor position")
    title(axes[1], "B", "Rotor speed")
    axes[0].set_ylabel("Angle (deg)")
    axes[1].set_ylabel("Angular speed (rad/s)")
    legend(fig, axes[0], 3)
    save(fig, "rotor-speed-comparison")


def primitive_response():
    folder = ROOT / "results/aes/analytic-traces"
    native_scores = pd.read_csv(folder.parent / "sphere-accuracy-linux.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.2), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.13, top=0.84, hspace=0.35, wspace=0.16)
    for i, (case, scene, meff) in enumerate([("plane", "drop", 1.0), ("spheres", "two-ball", 0.5)]):
        pos, load = axes[:, i]
        t = 0.000125 * np.arange(1281)
        w = np.sqrt(5000 / meff)
        t0 = 0.018 / 0.45
        release = t0 + np.pi / w
        c = np.where(
            t <= t0,
            0.45 * t,
            np.where(t <= release, 0.018 + 0.45 / w * np.sin(w * (t - t0)), 0.018 - 0.45 * (t - release)),
        )
        f = 5000 * np.maximum(0, c - 0.018)
        for ax, y in [(pos, 1000 * c), (load, f)]:
            ax.axvspan(1000 * t0, 1000 * release, color=SOFT, lw=0)
            ax.plot(1000 * t, y, color=INK, lw=1.55, label="Closed form")
            chart(ax)
        for engine, label, color, marker, offset in [
            ("hht", "CAD/HHT", TEAL, "o", 2),
            ("mujoco", "MuJoCo", RUST, "^", 19),
            ("drake", "Drake", BLUE, "s", 36),
            ("recurdyn", "RecurDyn", PLUM, "D", 53),
        ]:
            d = pd.read_csv(folder / f"{case}-{engine}.csv.gz")
            if engine == "hht":
                time = d.time
                coordinates = d[["q0"] if i == 0 else ["q0", "q1"]].to_numpy()
                force = d.solver_peak_force
                row = native_scores[
                    (native_scores.scene == scene)
                    & (native_scores.method == "bounded-cache")
                    & (native_scores.step_s == 0.000125)
                ].iloc[0]
                expected_position = row.position_rms_m
                expected_force = row.force_rms_n
            else:
                time = d.time_s
                coordinates = d[["q0_m"] if i == 0 else ["q0_m", "q1_m"]].to_numpy()
                force = d.force_N
                runs = read(
                    folder.parent
                    / (engine + "-analytic-" + ("windows" if engine == "recurdyn" else "linux") + ".json")
                )["runs"]
                run = next(
                    r
                    for r in runs
                    if r["case"] == case
                    and r["step_s"] == 0.000125
                    and (engine != "mujoco" or r["integrator"] == "RK4")
                )
                expected_position = run["position_rms_mm"] / 1000
                expected_force = run["force_rms_N"]
            np.testing.assert_allclose(time, t, rtol=0, atol=2e-13)
            np.testing.assert_allclose(
                np.sqrt(np.mean((force - f) ** 2)), expected_force, rtol=2e-5, atol=2e-12
            )
            movement = coordinates - coordinates[0]
            closure = -movement[:, 0] if i == 0 else movement[:, 0] - movement[:, 1]
            exact_motion = -c[:, None] if i == 0 else np.column_stack((c / 2, -c / 2))
            np.testing.assert_allclose(
                np.sqrt(np.mean((movement - exact_motion) ** 2)), expected_position, rtol=2e-5, atol=2e-13
            )
            for ax, y in [(pos, 1000 * closure), (load, force)]:
                ax.plot(
                    1000 * time,
                    y,
                    ls="none",
                    marker=marker,
                    markevery=(offset, 83),
                    ms=3.7,
                    mfc="none",
                    mew=0.8,
                    color=color,
                    label=label,
                )
        title(pos, "AB"[i], ["Sphere approaching a plane", "Two approaching spheres"][i])
        title(load, "CD"[i], "Normal force pulse")
        load.set(xlabel="Time (ms)", xlim=(0, 160), xticks=[0, 40, 80, 120, 160])
    axes[0, 0].set_ylabel("Closure (mm)")
    axes[1, 0].set_ylabel("Normal force (N)")
    legend(fig, axes[0, 0], 5)
    save(fig, "primitive-motion-response")


def reducer_history():
    methods = [
        ("reference", "RecurDyn", PLUM, "-"),
        ("mesh-p2-rays-n5-q1", "Subdivided mesh", RUST, "--"),
        ("cad-boundary", "CAD with trim search", TEAL, "-"),
    ]
    score = read(GEAR / "duty/cycle.json")["methods"]
    with np.load(GEAR / "duty/shaft-history.npz") as data:
        t = data["time_s"]
        fig, axes = plt.subplots(3, 2, figsize=(7.1, 5.9))
        fig.subplots_adjust(left=0.11, right=0.963, bottom=0.085, top=0.895, wspace=0.31, hspace=0.72)
        # Raw views use the same time window for both shaft channels. The duty overview
        # plots each 10 ms block at its centre, retaining the final sample in the last block.
        blocks = np.split(np.arange(len(t)), np.arange(100, len(t) - 1, 100))
        mid = np.array([t[b].mean() for b in blocks])
        startup = t <= 0.035
        last = t >= 4.965
        for row, (key, unit, metric) in enumerate(
            [
                ("torque_Nm", "Torque (N m)", "torque_rms_difference_Nm"),
                ("output_speed_rad_s", "Speed (rad/s)", "output_speed_rms_difference_rad_s"),
            ]
        ):
            full, detail, ending = axes[:, row]
            for name, label, color, ls in methods:
                values = data[name + "_" + key]
                if name != "reference":
                    rms = np.sqrt(np.mean((values - data["reference_" + key]) ** 2))
                    np.testing.assert_allclose(rms, score[name][metric], rtol=1e-9)
                mean = np.array([values[b].mean() for b in blocks])
                if name == "reference":
                    lo, hi = np.array([(values[b].min(), values[b].max()) for b in blocks]).T
                    full.fill_between(mid, lo, hi, color=PLUM, alpha=0.17, lw=0, label="_nolegend_")
                full.plot(mid, mean, color=color, ls=ls, lw=1, label=label)
                detail.plot(t[startup] * 1000, values[startup], color=color, ls=ls, lw=1.2)
                ending.plot(t[last], values[last], color=color, ls=ls, lw=1.15)
            for ax in (full, detail, ending):
                chart(ax)
                ax.set_ylabel(unit)
            title(full, "AB"[row], ["Output torque over five seconds", "Output speed over five seconds"][row])
            title(detail, "CD"[row], ["Startup torque", "Startup speed"][row])
            title(ending, "EF"[row], ["Torque in the last 35 ms", "Speed in the last 35 ms"][row])
            ending.set(xlabel="Duty time (s)", xlim=(4.965, 5), xticks=[4.97, 4.98, 4.99, 5.0])
            ending.ticklabel_format(useOffset=False)
            full.set(xlabel="Duty time (s)", xlim=(0, 5), xticks=range(6))
            detail.set(xlabel="Startup time (ms)", xlim=(0, 35), xticks=[0, 10, 20, 30])
        legend(fig, axes[0, 0], 3)
        save(fig, "reducer-duty-comparison")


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
        endpoints[mask, count[mask]] = lo[:, :2] + frac[:, None] * (hi[:, :2] - lo[:, :2])
        count[mask] += 1
    if not (count == 2).all():
        raise ValueError("Ambiguous section of mesh")
    # The selected window is at the tooth tips, remote from the shaft bores.
    return union_all(get_parts(polygonize(linestrings(endpoints))))


def reducer(assets):
    folder = GEAR / "independent"
    records = read(folder / "coverage-501.json")["stages"]["2"]
    small = np.asarray(min(records, key=lambda r: r["volume_mm3"])["box_mm"])
    z = small[:, 2].mean()
    stage = next(s for s in read(folder / "poses.json")["stages"] if s["stage"] == 2)
    pose = stage["poses"][stage["steps"].index(501)]
    parts = read(GEAR / "assets.json")["expanded_mesh"]["n6"]["parts"]
    sections = [
        gear_slice(assets / (name + ".raymesh"), parts[name]["sha256"], place, z)
        for name, place in zip(stage["parts"], (pose[:7], pose[7:]), strict=True)
    ]
    window = box(*(small[0, :2] - 0.01), *(small[1, :2] + 0.01))
    patch = sections[0].intersection(window).intersection(sections[1])
    if patch.geom_type != "Polygon" or patch.area <= 0:
        raise ValueError("Expected one nonempty tooth-tip patch")
    low = np.asarray(patch.bounds[:2])
    high = np.asarray(patch.bounds[2:])
    if np.any(low < small[0, :2] - 1e-6) or np.any(high > small[1, :2] + 1e-6):
        raise ValueError("Tooth section outside independently archived bounds")
    centre = (low + high) / 2
    fig = plt.figure(figsize=(7.1, 4.2))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.085,
        right=0.985,
        top=0.90,
        bottom=0.12,
        height_ratios=[1.22, 1.0],
        wspace=0.39,
        hspace=0.40,
    )
    assembly, engagement = [fig.add_subplot(gs[0, i]) for i in range(2)]
    render(assembly, "reducer-overview", [])
    render(engagement, "reducer-detail", [])
    title(assembly, "A", "Two-stage gear train")
    title(engagement, "B", "Helical engagement")
    cut, detail = [fig.add_subplot(gs[1, i]) for i in (0, 1)]
    half = np.array([1.1, 0.81])
    for surface, color, edge in zip(sections, ["#c3d7e1", "#d0e6df"], [BLUE, TEAL], strict=True):
        inside = surface.intersection(box(*(centre - half), *(centre + half)))
        for poly in get_parts(inside):
            if poly.geom_type == "Polygon":
                cut.fill(*poly.exterior.xy, color=color, ec=edge, lw=1.1)
    cut.set_aspect("equal")
    cut.set(
        xlim=(centre[0] - half[0], centre[0] + half[0]),
        ylim=(centre[1] - half[1], centre[1] + half[1]),
        xlabel="World x (mm)",
        ylabel="World y (mm)",
    )
    cut.ticklabel_format(useOffset=False)
    cut.add_patch(Rectangle(low - 0.022, *(high - low + 0.044), fc="none", ec=RUST, lw=1.4))
    cut.annotate(
        "End overlap",
        centre,
        xytext=(0.68, 0.16),
        textcoords="axes fraction",
        color=RUST,
        ha="center",
        arrowprops=dict(arrowstyle="-", color=RUST, lw=0.9),
        bbox=dict(fc="white", ec="none", pad=1),
    )
    xy = np.asarray(patch.exterior.coords)[:-1]
    centred = xy - xy.mean(0)
    _, _, directions = np.linalg.svd(centred, full_matrices=False)
    uv = 1000 * centred @ directions.T
    detail.fill(*uv.T, color="#edc8ae", ec=RUST, lw=1.4)
    detail.set(xlabel="Along the overlap (µm)", ylabel="Across the overlap (µm)")
    chart(detail)
    detail.margins(x=0.07, y=0.2)
    title(cut, "C", "Mating tooth profiles")
    title(detail, "D", "Section of the end overlap")
    save(fig, "helical-region-detail")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n6_assets", type=Path)
    args = parser.parse_args()
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8.5,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.7,
        }
    )
    cam()
    cam_comparison()
    rocker_model()
    rocker_response()
    rotor()
    primitive_response()
    reducer_history()
    reducer(args.n6_assets)
