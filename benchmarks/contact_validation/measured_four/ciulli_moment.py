"""Read Ciulli Fig. 9A and audit the normal moment from the archived support solutions."""

import argparse
import hashlib
import io
from pathlib import Path

import fitz
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_figure(pdf):
    digest = "30f423f9e82b013582a9cf2222a054cb1b60b3e670989f4e0c94f134fe72b317"
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected publisher PDF")
    with fitz.open(pdf) as doc:
        rgb = np.asarray(
            Image.open(io.BytesIO(doc.extract_image(121)["image"]))
        ).astype(int)
    if rgb.shape != (531, 1485, 3):
        raise ValueError("Unexpected Fig. 9 raster")
    return rgb


def measured_cycles(rgb):
    # Fig. 9A has 8 turns, grey My and blue Fz. Use the six full turns
    # preceding either legend. Reject a column when the grey ink is obscured.
    rows = []
    for x in range(99, 536):
        angle = (x - 97.5) * 2880 / (681.5 - 97.5)
        if angle >= 2160:
            break
        r, g, b = rgb[25:180, x].T
        yf = np.flatnonzero((b - r > 75) & (b - g > 65)) + 25
        yx = np.flatnonzero((r - b > 75) & (r - g > 65)) + 25
        ink = rgb[335:410, x]
        ym = (
            np.flatnonzero(
                (ink.max(1) - ink.min(1) <= 12)
                & (ink.min(1) >= 95)
                & (ink.max(1) <= 162)
            )
            + 335
        )
        if not len(yf):
            raise ValueError(f"Missing force trace at {x}")
        moment = (372 - ym) * 2 / 183 if len(ym) else np.array([np.nan])
        rows.append(
            (
                x,
                int(angle // 360) + 1,
                angle % 360,
                200 - (np.median(yf) - 11.5) * 250 / 184.5,
                200 - (np.median(yx) - 11.5) * 250 / 184.5 if len(yx) else np.nan,
                np.median(moment),
                moment.min(),
                moment.max(),
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "source_x",
            "turn",
            "phase_deg",
            "Fz_N",
            "Fx_N",
            "My_Nm",
            "My_ink_min_Nm",
            "My_ink_max_Nm",
        ],
    )


def spline_cycles(rgb):
    # Fig. 9B, same follower instrument, a different cam and 70 N preload.
    # Its steep flanks span only a few image columns. Report visible extrema,
    # together with their ink envelope, without resampling as high-rate data.
    rows = []
    for x in range(875, 1225):
        angle = (x - 873.5) * 3600 / 584
        if angle >= 2160:
            break
        ink = rgb[300:459, x]
        y = (
            np.flatnonzero(
                (ink.max(1) - ink.min(1) <= 12)
                & (ink.min(1) >= 95)
                & (ink.max(1) <= 162)
            )
            + 300
        )
        my = (380.5 - y) * 8 / 183 if len(y) else np.array([np.nan])
        rows.append(
            (x, int(angle // 360) + 1, angle % 360, np.median(my), my.min(), my.max())
        )
    return pd.DataFrame(
        rows,
        columns=[
            "source_x",
            "turn",
            "phase_deg",
            "My_Nm",
            "My_ink_min_Nm",
            "My_ink_max_Nm",
        ],
    )


def normal_torque(geometry, width=5):
    # F is linear in h for the archived series-spring equilibrium. The work
    # between two endpoint heights is exactly the trapezoidal integral in h,
    # even when the active triangle changes inside the angle bin.
    rows = []
    for segments, frames in pd.read_csv(geometry).groupby("segments"):
        data = frames.set_index("angle_deg").loc[np.arange(-180, 181, width)]
        torque = {}
        for name in ("exact", "linear", "quadratic"):
            h = data[f"{name}_m"].to_numpy()
            f = data[f"{name}_N"].to_numpy()
            torque[name] = 0.5 * (f[:-1] + f[1:]) * np.diff(h) / np.deg2rad(width)
        rows.extend(
            zip(
                [segments] * (len(data) - 1),
                data.index[:-1] + 180 + width / 2,
                torque["exact"],
                torque["linear"],
                torque["quadratic"],
            )
        )
    return pd.DataFrame(
        rows, columns=["segments", "phase_deg", "exact_Nm", "linear_Nm", "quadratic_Nm"]
    )


def report(pdf, out):
    rgb = read_figure(pdf)
    measured = measured_cycles(rgb)
    spline = spline_cycles(rgb)
    spline.to_csv(
        out / "cam-spline-moment-measured.csv", index=False, float_format="%.8g"
    )
    print("Spline Fig. 9B, min/max of the visible column centres:")
    print(spline.groupby("turn").My_Nm.agg(["min", "max"]).to_string())
    theory = normal_torque(out / "cam-geometry.csv")
    measured.to_csv(out / "cam-moment-measured.csv", index=False, float_format="%.8g")
    theory.to_csv(out / "cam-normal-moment.csv", index=False, float_format="%.9g")
    # Locate each force crossing without using the measured bending moment.
    flanks = []
    for turn, cycle in measured.groupby("turn"):
        row = {"turn": turn}
        for phase in (90, 270):
            points = cycle[np.abs(cycle.phase_deg - phase) < 60]
            f = points.Fz_N.to_numpy()
            crossing = np.flatnonzero((f[1:] - 80) * (f[:-1] - 80) < 0)
            if len(crossing) != 1:
                raise ValueError(f"Expected one crossing of 80 N: {turn}, {phase}")
            j = crossing.item()
            a, b = points.iloc[j], points.iloc[j + 1]
            weight = (80 - a.Fz_N) / (b.Fz_N - a.Fz_N)
            for field in (
                "phase_deg",
                "My_Nm",
                "Fx_N",
                "My_ink_min_Nm",
                "My_ink_max_Nm",
            ):
                if not np.isfinite([a[field], b[field]]).all():
                    raise ValueError(f"Obscured {field} at crossing: {turn}, {phase}")
                row[f"{field}_{phase}"] = a[field] + weight * (b[field] - a[field])
        row["delta_My_Nm"] = row["My_Nm_270"] - row["My_Nm_90"]
        row["delta_Fx_N"] = row["Fx_N_270"] - row["Fx_N_90"]
        flanks.append(row)
    flanks = pd.DataFrame(flanks)
    flanks.to_csv(out / "cam-moment-flanks.csv", index=False, float_format="%.8g")
    print(
        flanks[
            ["turn", "My_Nm_90", "My_Nm_270", "delta_My_Nm", "delta_Fx_N"]
        ].to_string(index=False)
    )
    print("Grey columns recovered:", measured.My_Nm.count(), "of", len(measured))
    palette = ["#88aabd", "#638fa7", "#467991", "#32687c", "#24546c", "#163b53"]
    fig, ax = plt.subplots(2, 2, figsize=(10, 5.7), sharex=True, layout="constrained")
    for turn, cycle in measured.groupby("turn"):
        for a, col in zip(ax[:, 0], ("Fz_N", "My_Nm")):
            a.plot(
                cycle.phase_deg,
                cycle[col],
                color=palette[turn - 1],
                lw=0.85,
                alpha=0.85,
            )
    ax[0, 0].axhline(80, color="#b67620", lw=1, ls="--")
    for phase in (90, 270):
        ax[1, 0].scatter(
            flanks[f"phase_deg_{phase}"],
            flanks[f"My_Nm_{phase}"],
            s=17,
            color="#b67620",
            zorder=3,
        )
    ax[0, 0].set_title("Published experiment · six successive turns")
    ax[0, 0].set_ylabel("Normal force (N)")
    ax[1, 0].set_ylabel("Follower bending moment (N m)")
    ax[0, 1].set_title("Quasi-static normal-load model · 32 sectors")
    d = theory[theory.segments == 32]
    for col, lab, color, style in [
        ("linear", "Planar triangles", "#b35c31", "-"),
        ("exact", "Exact sphere", "#202c32", "-"),
        ("quadratic", "Direct quadratic triangles", "#247c69", "--"),
    ]:
        ax[0, 1].plot(
            d.phase_deg, d[col + "_Nm"], style, color=color, lw=1.4, label=lab
        )
    ax[0, 1].legend(fontsize=8, frameon=False)
    ax[0, 1].set_ylabel("Normal drive moment (N m)")
    ax[1, 1].plot(d.phase_deg, (d.quadratic_Nm - d.exact_Nm) * 1000, color="#247c69")
    ax[1, 1].axhline(0, lw=0.5, color="#202c32")
    ax[1, 1].set_ylabel("Quadratic minus exact (mN m)")
    for a in ax.flat:
        a.spines[["top", "right"]].set_visible(False)
        a.set_xticks([0, 90, 180, 270, 360])
    for a in ax[1]:
        a.set_xlabel("Cycle angle from base (degrees)")
    fig.savefig(out / "cam-moment-audit.png", dpi=190)
    plt.close(fig)
    for width, frame in [(5, theory), (1, normal_torque(out / "cam-geometry.csv", 1))]:
        for n, d in frame.groupby("segments"):
            for col in ("linear_Nm", "quadratic_Nm"):
                delta = d[col] - d.exact_Nm
                print(
                    width,
                    n,
                    col,
                    "RMSE, max |error|:",
                    np.sqrt(np.mean(delta**2)),
                    delta.abs().max(),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.pdf, args.out)
