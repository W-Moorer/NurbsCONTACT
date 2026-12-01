"""Digitize the independent measured Fz trace and score all solvers at its native pixel scale."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import label


def observed(pdf, rpm):
    if (
        hashlib.sha256(pdf.read_bytes()).hexdigest()
        != "30f423f9e82b013582a9cf2222a054cb1b60b3e670989f4e0c94f134fe72b317"
    ):
        raise ValueError("Unexpected publisher PDF")
    with fitz.open(pdf) as doc:
        page = doc[8]
        xref = page.get_images()[0][0]
        a = np.asarray(Image.open(io.BytesIO(doc.extract_image(xref)["image"]))).astype(
            float
        )
    assert a.shape == (1160, 1497, 3)
    left, right = (90, 684) if rpm == 6 else (880, 1474)
    r, g, b = a[11:482, left + 1 : right].transpose(2, 0, 1)
    components, _ = label((b - r > 50) & (b - g > 45), np.ones((3, 3)))
    y, x = np.where(components == np.argmax(np.bincount(components.ravel())[1:]) + 1)
    cols = np.unique(x)
    assert np.array_equal(cols, np.arange(593))

    def scale(v):
        return 140 - (v + 11 - 10) * 160 / 472

    traces = [
        [scale(np.median(y[x == v])), scale(y[x == v].max()), scale(y[x == v].min())]
        for v in cols
    ]
    return pd.DataFrame(
        dict(
            angle_deg=-180 + 360 * (cols + 1) / (right - left),
            source_x=left + cols + 1,
            **dict(zip(["measured_N", "ink_min_N", "ink_max_N"], np.array(traces).T)),
        )
    )


def report(w, out):
    out.mkdir(exist_ok=True, parents=True)
    primary = {
        "NurbsCONTACT": ("newcam", "cad"),
        "MuJoCo": ("cam-refined", "mujoco-native-critical-64"),
        "Drake": ("cam-refined", "drake-64"),
        "RecurDyn": ("cam", "recurdyn"),
    }
    rows = []
    scores = []
    figs, axes = plt.subplots(
        2,
        2,
        figsize=(10, 6.1),
        height_ratios=(2, 1),
        layout="constrained",
        sharex="col",
    )
    colors = ["#145b89", "#b65e23", "#168367", "#845897"]
    for i, rpm in enumerate([6, 60]):
        obs = observed(w / "cam.pdf", rpm)
        obs["rpm"] = rpm
        x = obs.angle_deg
        m = obs.measured_N
        ax, err = axes[:, i]
        ax.plot(x, m, color="#222222", lw=1.8, label="Measured")
        predictions = {}
        for folder in [
            "newcam",
            "cam-refined",
            "cam",
            "cam-half",
            "cam-quarter",
            "cam-eighth",
            "cam-sixteenth",
        ]:
            for f in sorted((w / folder).glob(f"*-{rpm}-pixels.csv")):
                engine = f.name.split(f"-{rpm}-pixels.csv")[0]
                tag = folder + "/" + engine
                a = pd.read_csv(f)
                np.testing.assert_allclose(a.angle_deg, x, atol=1e-8)
                for k in ["mean_N", "center_N", "min_N", "max_N"]:
                    predictions[tag + "_" + k] = a[k]
                scores.append(
                    dict(
                        rpm=rpm,
                        setting=tag,
                        rmse_N=np.sqrt(np.mean((a.mean_N - m) ** 2)),
                        center_rmse_N=np.sqrt(np.mean((a.center_N - m) ** 2)),
                        peak_mean_N=a.mean_N.max(),
                        native_min_N=a.min_N.min(),
                        native_peak_N=a.max_N.max(),
                    )
                )
        obs = pd.concat([obs, pd.DataFrame(predictions)], axis=1)
        for (name, (folder, tag)), color, style in zip(
            primary.items(), colors, ["-", "--", "-.", ":"]
        ):
            force = obs[f"{folder}/{tag}_mean_N"]
            ax.plot(x, force, color=color, ls=style, lw=1.35, label=name)
            err.plot(x, force - m, color=color, ls=style, lw=0.95)
        ax.set(ylabel="Normal load (N)", title=f"{rpm} rpm")
        err.axhline(0, lw=0.5, color="black")
        err.set(ylabel="Error (N)", xlabel="Cam angle (deg)", xlim=(-180, 180))
        for axis in [ax, err]:
            axis.spines[["top", "right"]].set_visible(False)
        rows.append(obs)
    figs.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside upper center",
        ncols=5,
        frameon=False,
    )
    figs.savefig(out / "cam-four.png", dpi=175)
    plt.close(figs)
    sixty = rows[-1]
    fig, panels = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for panel, window, column, title in zip(
        panels,
        [180, 18],
        ["mean_N", "center_N"],
        ["One turn, angular-bin mean", "Near the nose, angular-bin center"],
    ):
        g = sixty[sixty.angle_deg.abs() <= window]
        panel.plot(g.angle_deg, g.measured_N, color="#222222", label="Measured", lw=2)
        for tag, label_text, color, style in [
            ("cad", "Original STEP", "#145b89", "-"),
            ("cad-mesh-0.0001", "Flat, 100 µm", "#bd6b33", "--"),
            ("cad-mesh-1e-05", "Flat, 10 µm", "#168367", "-."),
        ]:
            panel.plot(
                g.angle_deg,
                g[f"newcam/{tag}_{column}"],
                color=color,
                ls=style,
                lw=1.2,
                label=label_text,
            )
        panel.set(xlabel="Cam angle (deg)", ylabel="Normal load (N)", title=title)
        panel.spines[["right", "top"]].set_visible(False)
    fig.legend(
        *panels[0].get_legend_handles_labels(),
        loc="outside upper center",
        ncols=4,
        frameon=False,
    )
    fig.savefig(out / "cam-same-backend.png", dpi=175)
    plt.close(fig)
    pd.concat(rows).to_csv(
        out / "cam-force.csv.gz",
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(scores).to_csv(
        out / "cam-scores.csv", index=False, float_format="%.10g"
    )
    frames = []
    for n in [32, 64]:
        f = pd.read_csv(w / "cam" / f"quadratic-{n}.csv")
        f["segments"] = n
        frames.append(f)
    pd.concat(frames).to_csv(
        out / "cam-geometry.csv", index=False, float_format="%.12g"
    )
    elapsed = pd.concat(
        [
            pd.read_csv(w / "timing" / name)
            for name in ["server2.csv", "windows.csv", "mesh.csv"]
        ]
    )
    elapsed["host"] = elapsed["host"].map(
        lambda h: "server2" if h.lower() == "1110server2" else "Windows workstation"
    )
    elapsed.to_csv(out / "cam-timing.csv", index=False)
    counters = []
    for folder in ["newcam", "cam-half", "cam-quarter", "cam-eighth", "cam-sixteenth"]:
        for f in sorted((w / folder).glob("cad*-60-raw.stats.csv")):
            stats = pd.read_csv(
                f, usecols=["wall_s", "setup_s", "steps", "rays", "triangle_tests"]
            )
            stats["setting"] = folder + "/" + f.name.removesuffix("-60-raw.stats.csv")
            counters.append(stats)
    pd.concat(counters).to_csv(out / "cam-backend-work.csv", index=False)
    print(pd.DataFrame(scores).to_string(index=False))


def mechanism(view, out):
    marks = json.loads((view / "labels.json").read_text())
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    label_pos = {
        "Spring": (0.72, 0.84),
        "Follower": (0.15, 0.64),
        "Cam": (0.71, 0.28),
        "Driven shaft": (0.13, 0.23),
        "Contact": (0.72, 0.83),
        "Sphere center": (0.23, 0.18),
        "Shaft axis": (0.78, 0.24),
    }
    for axis, name, title in zip(
        axes,
        ["assembly", "detail"],
        [
            "Spring-guided follower and driven cam",
            "Contact detail at mid-lift, front half of plate removed",
        ],
    ):
        axis.imshow(plt.imread(view / (name + ".png")))
        axis.set_title(title, fontsize=10, loc="left")
        axis.axis("off")
        for label_text, xy in marks[name].items():
            axis.plot(
                *xy,
                marker="o",
                markersize=3,
                color="#502619",
                markeredgecolor="white",
                markeredgewidth=0.4,
                transform=axis.transAxes,
            )
            axis.annotate(
                label_text,
                xy=xy,
                xytext=label_pos[label_text],
                xycoords="axes fraction",
                textcoords="axes fraction",
                ha="center",
                va="center",
                fontsize=9,
                bbox=dict(boxstyle="round,pad=.22", fc="white", ec="none", alpha=0.93),
                arrowprops=dict(arrowstyle="-", color="#333333", lw=0.9),
            )
    figure.savefig(out / "cam-assembly.png", dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    report(a.work, a.out)
    mechanism(a.work / "cam-view", a.out)
