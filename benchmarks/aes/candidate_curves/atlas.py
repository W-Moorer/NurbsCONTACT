"""Build the mechanism selection atlas and reusable response figures from measured traces."""

import argparse
import csv
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import fitz
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np
from PIL import Image

BASE = Path("results/aes/candidate-curves")
ORDER = [
    "L01",
    "M01",
    "M02",
    "F01",
    "B01",
    "B02",
    "B03",
    "M03",
    "M04",
    "M05",
    "M06",
    *(f"P{i:02d}" for i in range(1, 15)),
]
PLATES = dict(
    zip(
        ORDER,
        [
            "unilateral-oscillator",
            "sphere-plane",
            "guided-balls",
            "free-rocker",
            "equipment-base",
            "equipment-base-grazing",
            "equipment-base-opposite",
            "ball-train",
            "eccentric-cam",
            "cam-array",
            "two-stage-reducer",
            "tip-stop-rocker",
            "tip-stop-rocker-fast",
            "opposed-rockers",
            "opposed-rockers-single-arm",
            "double-stop-shuttle",
            "double-stop-shuttle-leftward",
            "two-shoe-beam",
            "two-shoe-beam-leftward",
            "cam-rocker",
            "cam-rocker-fast",
            "wedge-plunger",
            "wedge-plunger-heavy",
            "split-jaw-press",
            "split-jaw-press-heavy",
        ],
        strict=True,
    )
)
CN = dict(
    zip(
        ORDER,
        [
            "已发表的单侧弹簧振子",
            "导向球撞平面",
            "双球对撞",
            "带裁剪双支点的自由摇座",
            "三脚设备底座 · 偏置限位",
            "三脚设备底座 · 临界擦碰",
            "三脚设备底座 · 对侧限位",
            "十二球传力链",
            "偏心凸轮与平底从动件",
            "六站弹簧耦合凸轮组",
            "两级共轴减速器",
            "铰接摇臂 · 中速撞停",
            "铰接摇臂 · 高速撞停",
            "对置摇臂 · 双臂启动",
            "对置摇臂 · 单臂启动",
            "双限位滑台 · 向右起动",
            "双限位滑台 · 向左起动",
            "双脚摆梁 · 右脚先落",
            "双脚摆梁 · 左脚先落",
            "球形偏心凸轮与摆杆 · 常速",
            "球形偏心凸轮与摆杆 · 高速",
            "楔块顶杆 · 轻载",
            "楔块顶杆 · 重载",
            "双颚压机 · 轻载下压",
            "双颚压机 · 重载下压",
        ],
        strict=True,
    )
)
INK, MUTED, ACCENT = "#172e39", "#425d67", "#007c82"
META = {"CreationDate": None, "ModDate": None, "Author": "NurbsCONTACT benchmark project"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelcolor": INK,
        "text.color": INK,
        "axes.edgecolor": "#a6b7bb",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "pdf.fonttype": 42,
        "pdf.compression": 9,
        "axes.unicode_minus": True,
        "axes.formatter.useoffset": False,
        "path.simplify": False,
    }
)
STYLE = {
    "ref": ("#182b34", "-", 1.9),
    "cad": ("#00788c", "--", 1.25),
    "drake": ("#ba4c17", "-.", 1.05),
    "mujoco": ("#258453", ":", 1.55),
    "constraint": ("#805d13", (0, (5, 2, 1, 2)), 1.15),
    "commercial": ("#8352a0", (0, (4, 2)), 1.10),
    "coarse": ("#bf374c", "-.", 1.25),
    "fine": ("#4674aa", ":", 1.25),
    "mesh": ("#b35016", (0, (4, 1.5, 1, 1.5)), 1.18),
    "patch": ("#79589c", (0, (2, 2)), 1.25),
}


def style(label, ref=False):
    if ref:
        return STYLE["ref"]
    if "Drake" in label:
        k = "drake"
    elif "constraint" in label:
        k = "constraint"
    elif "MuJoCo" in label:
        k = "mujoco"
    elif "RecurDyn" in label:
        k = "commercial"
    elif label in ("HHT 2 ms", "HHT endpoint"):
        k = "coarse"
    elif label.startswith(("HHT 0.",)):
        k = "fine"
    elif "Mesh" in label:
        k = "mesh"
    elif label in ("P2 event", "STEP patches"):
        k = "patch"
    else:
        k = "cad"
    return STYLE[k]


def read(base, key):
    obj = json.loads((base / "cases" / (key + ".json")).read_text(encoding="utf-8"))
    path = base / "cases" / (key + ".csv")
    with path.open(encoding="utf-8") as f:
        header = next(csv.reader(f))
    if header != [obj["x_label"], obj["reference_name"], *obj["methods"]]:
        raise ValueError(key)
    return obj, np.loadtxt(path, delimiter=",", skiprows=1)


def clean_axis(ax, label, x_label):
    ax.set_ylabel(label, fontsize=8.5, labelpad=4)
    ax.set_xlabel(x_label, fontsize=8.5, labelpad=2)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", color="#dce4e4", linewidth=0.48)
    ax.tick_params(length=2.6, width=0.55, labelsize=8)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    fmt = ScalarFormatter(useMathText=True, useOffset=False)
    fmt.set_powerlimits((-3, 4))
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.get_offset_text().set_fontsize(7.5)


def curve_panels(fig, m, data, *, x, y, w, h):
    """Full time trace, an unshifted signed difference, and a peak neighbourhood."""
    key = m["id"]
    labels = [m["reference_name"], *m["methods"]]
    t = data[:, 0]
    yname = m["y_label"]
    unit = yname.rsplit("(", 1)[-1].rstrip(")")
    full = fig.add_axes([x, y + 0.58 * h, w, 0.30 * h])
    diff = fig.add_axes([x, y + 0.035 * h, w * 0.455, 0.30 * h])
    zoom = fig.add_axes([x + w * 0.555, y + 0.035 * h, w * 0.445, 0.30 * h])
    peak = int(np.argmax(abs(data[:, 1])))
    radius = max(4, round(0.066 * (len(t) - 1)))
    if key == "M06":
        radius = 230
    if key == "L01":
        peak = int(np.rint(0.98 * (len(t) - 1)))
        radius = max(4, round(0.01 * (len(t) - 1)))
    lo = max(0, min(peak - radius, len(t) - 1 - 2 * radius))
    hi = min(len(t), lo + 2 * radius + 1)
    legend = []
    for j, label in enumerate(labels):
        color, ls, lw = style(label, j == 0)
        opts = dict(color=color, linestyle=ls, linewidth=lw, solid_capstyle="round")
        marker = (None, "o", "s", "^", "D", "v", "+")[j]
        for ax, ts, ys in ((full, t, data[:, j + 1]), (zoom, t[lo:hi], data[lo:hi, j + 1])):
            ax.plot(ts, ys, **opts, rasterized=(len(ts) > 18000))
            if j:
                stride = max(6, len(ts) // 5)
                mark = np.arange(round(j * stride / (len(labels) + 1)), len(ts), stride)
                ax.plot(
                    ts[mark],
                    ys[mark],
                    linestyle="none",
                    marker=marker,
                    ms=3.1,
                    mfc="white",
                    mec=color,
                    mew=0.8,
                )
        if j:
            diff.plot(t, data[:, j + 1] - data[:, 1], **opts, rasterized=(len(t) > 18000))
        legend.append(
            Line2D([], [], label=label, marker=marker, markersize=3.4, markerfacecolor="white", **opts)
        )
    for ax in (full, diff, zoom):
        clean_axis(ax, yname if ax is full else unit, m["x_label"])
    full.set_xlim(t[0], t[-1])
    diff.set_xlim(t[0], t[-1])
    zoom.set_xlim(t[lo], t[hi - 1])
    zoom.set_title(
        "Detail near the last cycle" if key == "L01" else "Detail around the reference peak",
        fontsize=9.3,
        loc="left",
        fontweight="bold",
        pad=7,
    )
    diff_title = "Difference from " + ("RecurDyn" if key == "M06" else "reference")
    amplitudes = np.max(np.abs(data[:, 2:] - data[:, 1:2]), axis=0)
    visible = amplitudes[amplitudes > 2e-12 * max(1.0, max(abs(data[:, 1])))]
    if len(visible) > 1 and max(visible) > 350 * min(visible):
        threshold = 10.0 ** np.floor(np.log10(np.median(visible) / 4))
        diff.set_yscale("symlog", linthresh=threshold, linscale=0.8, base=10)
        diff.yaxis.get_major_locator().set_params(numticks=7)
        diff_title += " (symlog)"
    diff.set_title(diff_title, loc="left", fontsize=9.3, fontweight="bold", pad=7)
    diff.axhline(0, color="#687c83", lw=0.5, zorder=0)
    fig.legend(
        handles=legend,
        loc="lower left",
        bbox_to_anchor=(x - 0.005, y + 0.908 * h),
        ncol=min(4, len(labels)),
        frameon=False,
        fontsize=8.3,
        columnspacing=1.35,
        handlelength=2.7,
        handletextpad=0.55,
        borderaxespad=0,
        labelspacing=0.45,
    )


def rows_line(m):
    bounds = m["extra"]
    k = m["id"]
    if k.startswith("P"):
        r = bounds["reference"]
        return (
            f"The observed pair carries load in {r['loaded_windows']} "
            f"{'interval' if r['loaded_windows']==1 else 'distinct intervals'}. "
            f"The largest sampled reference force is {r['peak_N']:.3f} N at {r['peak_time_s']*1000:.1f} ms. "
            f"The project solver's maximum same-time force error is {m['metrics']['NurbsCONTACT HHT']['max_abs']:.4g} N."
        )
    if k == "F01":
        runs = bounds["runs"]
        reference = bounds["physical_reference"]["body_angular_impulse_Nms"][1]
        endpoint = runs["HHT endpoint"]["body_angular_impulse_Nms"][1]
        guarded = runs["HHT event"]["body_angular_impulse_Nms"][1]
        return (
            f"A single 20 ms endpoint step gives a positive pitch impulse of {endpoint:+.6f} N m s. "
            f"Resolving the temporary second support gives {guarded:+.6f} N m s with event HHT, "
            f"compared with {reference:+.6f} N m s in the reference."
        )
    if k == "B02":
        return (
            "The 2 ms endpoint steps miss a 0.736 ms pulse with a 0.310 N peak. Both event methods detect the pulse "
            "at a 0.5 ms macrostep, but require 0.25 ms to meet the specified 0.1 ms event-time tolerance."
        )
    if k.startswith("B"):
        v = m["metrics"]
        return (
            f"The maximum same-time stop-force error is {v['HHT 2 ms']['max_abs']:.3f} N with 2 ms endpoint steps, "
            f"{v['CAD event']['max_abs']:.3f} N with CAD events, and {v['P2 event']['max_abs']:.3f} N "
            "with quadratic-triangle events."
        )
    if k == "L01":
        return m["evidence"]
    if k in ("M01", "M02"):
        return (
            f"The closed form predicts first contact at 40 ms and a peak of {max(m['reference_range']):.3f} N on the reporting grid. "
            "All four integrators are compared against the same physical spring."
        )
    if k in ("M03", "M04", "M05"):
        unit = m["y_label"].split("(")[-1][:-1]
        metrics = m["metrics"]
        return (
            f"RMS difference from DOP853 is {metrics['MuJoCo spring']['rms']:.3g} {unit} with the matched MuJoCo spring "
            f"and {metrics['MuJoCo constraint']['rms']:.3g} {unit} with its calibrated native constraint."
        )
    return (
        "Across 5 s the CAD Bézier result differs from RecurDyn by 42.16 N m RMS and the mesh result by 29.14 N m RMS. "
        "These distances measure agreement with another simulation."
    )


def scope(m):
    k = m["id"]
    if k == "L01":
        return "Junca and Rousselet, Section 2 (DOI 10.1007/978-3-540-89105-5_15). The assembly illustrates their scalar equation. All engines apply the same unilateral spring at their own positions."
    if k.startswith("P"):
        return (
            "Drake computes native point contact. MuJoCo applies the matched spring at its own distance witnesses. "
            "The project uses analytic primitives with its native HHT force assembly."
        ) + (
            " RecurDyn reports its native normal force at a 125 µs maximum step."
            if "RecurDyn native" in m["methods"]
            else ""
        )
    if k.startswith("B"):
        return (
            "CAD and six-node quadratic triangles share the event guard and support law. MuJoCo and Drake integrate their own free-body poses "
            "with that supplied law. Accepted HHT endpoints are linearly interpolated onto the common clock."
        )
    if k == "F01":
        return (
            "The moment is resolved in world axes about the moving mass centre. MuJoCo and Drake integrate free rigid bodies with the supplied trimmed-pad spring. "
            "Change in angular momentum independently checks the signed impulse."
        )
    if k in ("M01", "M02"):
        return (
            m["note"]
            + " Drake and RecurDyn use archived solver exports. Their forces were checked at their own poses."
        )
    if k == "M06":
        return m["note"] + " All four traces retain their original time origin."
    return "The MuJoCo constraint uses isolated-mass calibration. Drake uses native point contact. Contact-law differences affect the response even on identical geometry."


def setup_description(base, m):
    if not m["id"].startswith("P"):
        return m["configuration"]
    cases = json.loads((base / "mechanisms.json").read_text(encoding="utf-8"))
    s = next(case for case in cases if case["id"] == m["id"])
    if s["bodies"][0]["amplitude"]:
        b = s["bodies"][0]
        initial = f"The {b['name']} receives a {b['pulse_s']*1000:g} ms force pulse of amplitude {b['amplitude']:g} N."
    else:
        speeds = ", ".join(
            f"{b['v0']:g} {'rad/s' if b['joint']=='hinge' else 'm/s'} ({b['name']})" for b in s["bodies"]
        )
        initial = f"Initial joint speeds are {speeds}."
    return initial + f" The normal contact stiffness is {s['k']/1000:g} kN/m."


def textblock(fig, x, y, s, width=105, size=10, color=INK):
    fig.text(
        x,
        y,
        textwrap.fill(s, width=width, break_long_words=False),
        ha="left",
        va="top",
        fontsize=size,
        color=color,
        linespacing=1.4,
    )


def page(pdf, base, m, data):
    fig = plt.figure(figsize=(9.4, 11.45))
    k = m["id"]
    fig.text(
        0.065,
        0.966,
        k + "     /     " + ("Industrial comparator" if k == "M06" else "Contact dynamics"),
        color=ACCENT,
        fontsize=10,
        weight="bold",
    )
    title = m["family"] + "  ·  " + m["title"] if k.startswith("P") else m["title"]
    fig.text(0.065, 0.925, title, fontsize=18.2, weight="bold")
    model = Image.open(base / "models" / (PLATES[k] + ".png")).convert("RGB")
    # The atlas supplies its own page title. Keep all three view headings and captions.
    model = model.crop((0, 88, model.width, model.height))
    ax = fig.add_axes([0.045, 0.630, 0.91, 0.269])
    ax.imshow(model)
    ax.axis("off")
    textblock(fig, 0.075, 0.616, setup_description(base, m), width=112, size=9.0, color=MUTED)
    curve_panels(fig, m, data, x=0.093, y=0.208, w=0.855, h=0.365)
    fig.text(0.075, 0.160, "What the response shows", fontsize=10.6, weight="bold", color=ACCENT)
    textblock(fig, 0.075, 0.149, rows_line(m), width=108, size=9.5)
    textblock(fig, 0.075, 0.084, scope(m), width=114, size=8.8, color=MUTED)
    fig.text(0.925, 0.018, f"{ORDER.index(k)+2:02d}", ha="right", fontsize=8, color=MUTED)
    pdf.savefig(fig, dpi=220)
    plt.close(fig)
    response_figure(base / "curves" / f"{k}.pdf", m, data)


def response_figure(path, m, data):
    title = m["family"] + "  ·  " + m["title"] if m["id"].startswith("P") else m["title"]
    fig = plt.figure(figsize=(9.2, 5.9))
    fig.text(0.085, 0.945, title, fontsize=15, weight="bold")
    curve_panels(fig, m, data, x=0.093, y=0.112, w=0.855, h=0.79)
    fig.savefig(path, dpi=240, metadata=META, bbox_inches=None)
    plt.close(fig)


def contents(pdf, items):
    fig = plt.figure(figsize=(9.4, 11.45))
    fig.text(0.08, 0.930, "Contact dynamics", fontsize=33, weight="bold")
    fig.text(0.082, 0.886, "Mechanism and response atlas", fontsize=22, color=ACCENT)
    textblock(
        fig,
        0.083,
        0.842,
        "25 operating cases across 16 mechanical assemblies. Each case shows the assembly, its motion, the contact that drives the response, and synchronized histories from the solvers.",
        92,
        11,
    )
    fig.text(0.083, 0.733, "Case", fontsize=10, weight="bold")
    fig.text(0.172, 0.733, "Assembly and operating condition", fontsize=10, weight="bold")
    fig.text(0.898, 0.733, "Page", ha="right", fontsize=10, weight="bold")
    for i, k in enumerate(ORDER):
        m = items[k][0]
        yy = 0.708 - i * 0.0225
        fig.text(0.083, yy, k, fontsize=9.1, color=ACCENT, weight="bold")
        s = m["family"] + "  /  " + m["title"] if k.startswith("P") else m["title"]
        fig.text(0.172, yy, s, fontsize=9.1)
        fig.text(0.898, yy, str(i + 2), ha="right", fontsize=9.1)
    textblock(
        fig,
        0.083,
        0.131,
        "Reference curves use closed-form impact forces or independently integrated equations. The industrial reducer uses a commercial solver trace for comparison. A smaller difference there indicates closer agreement with that solver.",
        99,
        9.4,
        MUTED,
    )
    textblock(
        fig,
        0.083,
        0.060,
        "Numerical values, raw histories, geometry definitions, and engine provenance accompany the atlas. The zoomed view uses the same data and time origin as the full history.",
        105,
        8.7,
        MUTED,
    )
    pdf.savefig(fig)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", nargs="?", type=Path, default=BASE)
    p.add_argument("--case", choices=ORDER, help="export a single response figure")
    p.add_argument("--methods", nargs="+", help="solver labels to retain alongside the reference")
    p.add_argument("--output", type=Path, help="PDF destination for a selected case")
    a = p.parse_args()
    base = a.base
    if a.case:
        if not a.output or a.output.suffix.lower() != ".pdf":
            p.error("--case requires a PDF --output")
        m, data = read(base, a.case)
        selected = a.methods or m["methods"]
        if len(set(selected)) != len(selected) or any(label not in m["methods"] for label in selected):
            p.error("select distinct labels from: " + ", ".join(m["methods"]))
        columns = [0, 1, *[m["methods"].index(label) + 2 for label in selected]]
        a.output.parent.mkdir(parents=True, exist_ok=True)
        response_figure(a.output, {**m, "methods": selected}, data[:, columns])
        return
    if a.methods or a.output:
        p.error("--methods and --output apply to a single --case")
    (base / "curves").mkdir(parents=True, exist_ok=True)
    items = {k: read(base, k) for k in ORDER}
    with PdfPages(
        base / "atlas.pdf", metadata={**META, "Title": "Contact dynamics | Mechanism and response atlas"}
    ) as pdf:
        contents(pdf, items)
        for k, (m, data) in items.items():
            page(pdf, base, m, data)
    pdf_path = base / "atlas.pdf"
    with fitz.open(pdf_path) as document:
        index = document[0]
        outline = []
        for number, key in enumerate(ORDER, 1):
            (hit,) = index.search_for(key)
            hit.x1 = index.rect.width * 0.91
            index.insert_link({"kind": fitz.LINK_GOTO, "from": hit, "page": number, "to": fitz.Point(0, 0)})
            m = items[key][0]
            title = m["family"] + " / " + m["title"] if key.startswith("P") else m["title"]
            outline.append([1, f"{key}   {title}", number + 1])
        document.set_toc(outline)
        target = base / "atlas-indexed.pdf"
        document.save(target, deflate=True, no_new_id=True)
    target.replace(pdf_path)
    with (base / "comparison.csv").open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "case",
                "assembly",
                "output",
                "reference",
                "method",
                "samples",
                "rms",
                "max_abs",
                "sampled_min",
                "sampled_max",
            ]
        )
        for k, (m, _) in items.items():
            for method, v in m["metrics"].items():
                out.writerow(
                    [
                        k,
                        m["family"],
                        m["y_label"],
                        m["reference_name"],
                        method,
                        m["samples"],
                        v["rms"],
                        v["max_abs"],
                        v["sampled_min"],
                        v["sampled_max"],
                    ]
                )


if __name__ == "__main__":
    main()
