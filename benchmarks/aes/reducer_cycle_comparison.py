"""Compare closed-loop shaft loads on the archived RecurDyn time grid."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from cpu_cad_pressure_report import history
from reducer_local_cycle import digest


def plot_cycle(methods, path):
    from matplotlib import pyplot as plt

    labels = {
        "cad-compiled": "Compiled CAD",
        "cad-boundary": "CAD + trim search",
        "cad-boundary-96": "CAD + trim search, 96-grid",
    }
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 2.7), sharey=True, layout="constrained")
    positions = np.arange(len(methods))
    colors = ["#287e76" if name.startswith("cad") else "#526696" for name in methods]
    for ax, values, title, unit in [
        (axes[0], [m["run"]["cold_to_exit_s"] for m in methods.values()], "Elapsed time", "s"),
        (
            axes[1],
            [m["torque_rms_difference_Nm"] for m in methods.values()],
            "Shaft torque RMS difference",
            "N·m",
        ),
    ]:
        ax.barh(positions, values, color=colors, height=0.5)
        for pos, value in zip(positions, values):
            ax.annotate(f"{value:.1f}", (value, pos), (4, 0), textcoords="offset points", va="center")
        ax.set(xlim=(0, 1.23 * max(values)), xlabel=unit, title=title)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(
        positions,
        [
            labels[k] if k in labels else (
                f"Direct rays, n={m['run']['subdivisions']}, q={m['run']['ray_order']}"
                if m["run"]["method"] == "mesh-p2-rays" else f"Local quadratic mesh, n={m['run']['subdivisions']}"
            )
            for k, m in methods.items()
        ],
    )
    axes[0].invert_yaxis()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def compare(scene, reference, runs, out):
    data = {}
    metrics = {}
    with np.load(reference) as rd:
        for run in runs:
            summary = json.loads((run / "summary.json").read_text())
            key = summary["method"]
            if key == "mesh-p2-local":
                key += f"-n{summary['subdivisions']}"
            elif key == "mesh-p2-rays":
                key += f"-n{summary['subdivisions']}-q{summary['ray_order']}"
            if (
                key in metrics
                or summary["exit_code"]
                or summary["scene_sha256"] != digest(scene)
                or summary["response_sha256"] != digest(run / "response.csv")
            ):
                raise ValueError(f"Invalid paired run {run}")
            trace = history(run / "response.csv", scene)
            t = trace["time_s"]
            if summary["output_revolutions"] < 1 or len(t) != summary["steps"] + 1:
                raise ValueError("A complete output-shaft revolution is required")
            if "time_s" in data:
                np.testing.assert_allclose(t, data["time_s"], atol=1e-10, rtol=0)
            else:
                np.testing.assert_allclose(t, rd["time_s"][: len(t)], atol=1e-10, rtol=0)
                data.update(
                    time_s=t,
                    reference_torque_Nm=rd["rd_output_torque_Nm"][: len(t)],
                    original_reference_torque_Nm=rd["original_rd_torque_Nm"][: len(t)],
                    reference_output_speed_rad_s=rd["rd_speed"][: len(t), 2],
                )
            torque = trace["output_torque_Nm"]
            speed = trace["speed"][:, 2]
            data[key + "_torque_Nm"] = torque
            data[key + "_output_speed_rad_s"] = speed
            for series in (
                torque,
                speed,
                data["reference_torque_Nm"],
                data["original_reference_torque_Nm"],
                data["reference_output_speed_rad_s"],
            ):
                if not np.isfinite(series).all():
                    raise ValueError("Non-finite time history")
            with (run / "response.stats.csv").open() as stream:
                stat = next(csv.DictReader(stream))
            metrics[key] = dict(
                run=summary,
                native_setup_s=float(stat["setup_s"]),
                native_wall_s=float(stat["wall_s"]),
                subdivisions=int(stat["subdivisions"]),
                torque_rms_difference_Nm=float(np.sqrt(np.mean((torque - data["reference_torque_Nm"]) ** 2))),
                original_reference_torque_rms_difference_Nm=float(
                    np.sqrt(np.mean((torque - data["original_reference_torque_Nm"]) ** 2))
                ),
                peak_abs_torque_Nm=float(np.max(np.abs(torque))),
                output_speed_rms_difference_rad_s=float(
                    np.sqrt(np.mean((speed - data["reference_output_speed_rad_s"]) ** 2))
                ),
            )
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "shaft-history.npz", **data)
    report = dict(
        reference_sha256=digest(reference),
        samples=len(data["time_s"]),
        reference_peak_abs_torque_Nm=float(abs(data["reference_torque_Nm"]).max()),
        reference_to_reference_torque_rms_Nm=float(
            np.sqrt(np.mean((data["reference_torque_Nm"] - data["original_reference_torque_Nm"]) ** 2))
        ),
        methods=metrics,
    )
    (out / "cycle.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_cycle(metrics, out / "cycle.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("runs", nargs="+", type=Path)
    a = p.parse_args()
    compare(a.scene, a.reference, a.runs, a.out)
