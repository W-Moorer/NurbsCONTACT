"""Run the native CAD footprint and sparse impulse solve on the same STEP inputs."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from statistics import median

import numpy as np
from scipy.spatial.transform import Rotation
from song_public_scenes import scene


def write_rational_pads(path):
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    from OCP.TopoDS import TopoDS_Compound

    builder, pads = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(pads)
    # Millimetres; turn the chart poles away from the loaded bottom of the pad.
    for x, y in ((-130, -450), (135, -380), (100, 470), (-145, 390)):
        axes = gp_Ax2(gp_Pnt(x, y, -260), gp_Dir(1, 0, 0))
        sphere = BRepPrimAPI_MakeSphere(axes, 40).Shape()
        builder.Add(pads, BRepBuilderAPI_NurbsConvert(sphere, True).Shape())
    writer = STEPControl_Writer()
    if (
        writer.Transfer(pads, STEPControl_AsIs) != IFSelect_RetDone
        or writer.Write(str(path)) != IFSelect_RetDone
    ):
        raise RuntimeError("STEP export failed")
    if "RATIONAL_B_SPLINE_SURFACE" not in path.read_text():
        raise RuntimeError("fixture lost its rational surface representation")


def run(exe, args, folder, env):
    result = subprocess.run([str(exe), *map(str, args)], cwd=folder, env=env, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{args}: {result.stderr or result.returncode}")


def evaluate(exe, folder, key, repeats, env):
    if key.startswith("turntable"):
        speed = int(key[-1])
        solid, floor = ("box", 300, 300, 300, 0), ("cylinder", 2000, 100)
        duration = 6.0
        text = f"""nc-contact-v2
gravity 0 0 -9.81 0 2 1
body "ground.step" 0 0 0 .05 0 0 1 0 0 0 0 -1 0 0 0 0
body "body.step" 13.5 1 0 .455 0 0 1 0 0 0 0 -1 0 0 0 0
surface 0 1 5000 1 0 .5 .001 .020
drives 1
0 spin {speed} .5 .5
free-bodies 1
free 1 .2025 .2025 .2025 0 0 0 0 0 0 0 0 0
"""
    else:
        solid, floor, text, duration = scene("box_050" if key == "rational_pads" else key)
    run(exe, ["make", *floor, "ground.step"], folder, env)
    if key == "rational_pads":
        write_rational_pads(folder / "body.step")
        # Start with zero horizontal speed; analytic static support is mg.
        lines = text.splitlines()
        fields = lines[-1].split()
        fields[-6:] = ["0"] * 6
        lines[-1] = " ".join(fields)
        text = "\n".join(lines) + "\n"
        duration = 0.5
    else:
        run(exe, ["make", *solid, "body.step"], folder, env)
    (folder / "case.scene").write_text(text)
    modes = ("full", "adaptive")
    times = {m: [] for m in modes}
    geometry_times = {m: [] for m in modes}
    states, summary = {}, {}
    for rep in range(repeats):
        for mode in modes if rep % 2 == 0 else reversed(modes):
            run(
                exe,
                [
                    "case.scene",
                    0,
                    1 / 60,
                    duration,
                    1,
                    mode,
                    "--method",
                    "cad-occt",
                    "--solver",
                    "soccp",
                    "--patch-support",
                    mode,
                ],
                folder,
                env,
            )
            with (folder / f"{mode}.stats.csv").open() as f:
                stats = next(csv.DictReader(f))
            times[mode].append(float(stats["wall_s"]))
            geometry_times[mode].append(
                float(stats["cad_region_common_s"]) + float(stats["cad_region_extract_s"])
            )
            with (folder / f"{mode}.csv").open() as f:
                rows = list(csv.DictReader(f))
            columns = "time_s b1_x_m b1_y_m b1_z_m b1_qx b1_qy b1_qz b1_qw v0 v1 v2 b1_wx_rad_s b1_wy_rad_s b1_wz_rad_s p0_normal_N".split()
            trajectory = np.asarray([[float(r[k]) for k in columns] for r in rows])
            if len(rows) != 1 + round(duration * 60) or not np.isfinite(trajectory).all():
                raise ValueError("incomplete native trajectory")
            if rep:
                original = states[mode]
                delta = Rotation.from_quat(original[:, 4:8]).inv() * Rotation.from_quat(trajectory[:, 4:8])
                record = summary[mode]
                record["repeat_position_m"] = max(
                    record["repeat_position_m"],
                    float(np.linalg.norm(original[:, 1:4] - trajectory[:, 1:4], axis=1).max()),
                )
                record["repeat_angle_deg"] = max(
                    record["repeat_angle_deg"], float(np.rad2deg(delta.magnitude()).max())
                )
                record["median_s"] = median(times[mode])
                continue
            states[mode] = trajectory
            summary[mode] = {
                k: int(stats[k])
                for k in (
                    "accepted",
                    "subdivisions",
                    "cad_boolean_queries",
                    "impulse_solves",
                    "impulse_regions",
                    "impulse_iterations",
                    "cad_impulse_footprints",
                    "cad_impulse_spline_faces",
                    "cad_impulse_rational_faces",
                    "impulse_patch_accepts",
                    "impulse_patch_sites",
                    "impulse_patch_fallbacks",
                    "impulse_patch_spin_rejects",
                    "impulse_patch_slip_rejects",
                    "impulse_patch_moment_rejects",
                    "impulse_patch_residual_rejects",
                )
            }
            summary[mode].update(
                wall_s=times[mode],
                cad_common_and_extraction_s=geometry_times[mode],
                median_s=median(times[mode]),
                repeat_position_m=0.0,
                repeat_angle_deg=0.0,
                residual_m_s=float(stats["impulse_residual_m_s"]),
                final_normal_N=trajectory[-1, -1],
            )
    a, b = states.values()
    reference, trial = (Rotation.from_quat(s[:, 4:8]) for s in (a, b))
    for mode, rot in zip(modes, (reference, trial)):
        axis = rot.apply([0, 0, 1.0])
        tilt = np.rad2deg(np.arctan2(np.linalg.norm(axis[:, :2], axis=1), axis[:, 2]))
        summary[mode].update(final_tilt_deg=tilt[-1], peak_tilt_deg=float(tilt.max()))
        if key.startswith("incline"):
            dx = states[mode][-1, 1:4] - states[mode][0, 1:4]
            summary[mode]["downslope_m"] = (2 * dx[0] - dx[2]) / np.sqrt(5)
        if key.startswith("turntable"):
            s = states[mode]
            radial = np.linalg.norm(s[:, 1:3], axis=1)
            left = np.flatnonzero((radial > 2.15) | (s[:, 3] < -0.4))
            summary[mode].update(
                final_radius_m=radial[-1], first_exit_s=float(s[left[0], 0]) if len(left) else None
            )
    summary.update(
        frames=len(a),
        max_com_difference_m=float(np.linalg.norm(a[:, 1:4] - b[:, 1:4], axis=1).max()),
        max_orientation_difference_deg=float(np.rad2deg((reference.inv() * trial).magnitude()).max()),
        max_velocity_difference_m_s=float(np.linalg.norm(a[:, 8:11] - b[:, 8:11], axis=1).max()),
        max_angular_velocity_difference_rad_s=float(np.linalg.norm(a[:, 11:14] - b[:, 11:14], axis=1).max()),
    )
    if key in ("box_050", "box_055"):
        # Isolate the geometric change from the iterative shortcut on the same binary.
        run(
            exe,
            ["case.scene", 0, 1 / 60, duration, 1, "centroid", "--method", "cad-occt", "--solver", "soccp"],
            folder,
            env,
        )
        with (folder / "centroid.csv").open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != len(a):
            raise ValueError("incomplete centroid control")
        quat = [float(rows[-1][k]) for k in ("b1_qx", "b1_qy", "b1_qz", "b1_qw")]
        axis = Rotation.from_quat(quat).apply([0, 0, 1.0])
        summary["centroid_control_final_tilt_deg"] = float(
            np.rad2deg(np.arctan2(np.linalg.norm(axis[:2]), axis[2]))
        )
    return summary, columns, states


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--cases",
        nargs="+",
        default=["box_050", "box_055", "incline_050", "rational_pads", "turntable2", "turntable5"],
        choices=[
            "box_050",
            "box_055",
            "incline_040",
            "incline_050",
            "rational_pads",
            "turntable2",
            "turntable5",
        ],
    )
    p.add_argument("--dll-dir", type=Path, action="append", default=[])
    args = p.parse_args()
    if args.repeats < 1:
        p.error("--repeats must be positive")
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([*(str(v.resolve()) for v in args.dll_dir), env["PATH"]])
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    exe_sha = hashlib.sha256(args.exe.read_bytes()).hexdigest()
    for key in args.cases:
        with tempfile.TemporaryDirectory() as tmp:
            result, columns, states = evaluate(args.exe.resolve(), Path(tmp), key, args.repeats, env)
            if key == "rational_pads":
                if any(result[m]["cad_impulse_rational_faces"] == 0 for m in ("full", "adaptive")):
                    raise ValueError("the native Boolean query did not return a rational B-spline face")
                if result["adaptive"]["impulse_patch_accepts"] == 0:
                    raise ValueError("no prediction was accepted on the rational pad geometry")
                shutil.copyfile(Path(tmp) / "body.step", args.output / "rational-pads.step")
        result["exe_sha256"] = exe_sha
        results[key] = result
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        with gzip.open(args.output / f"{key}.csv.gz", "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(["mode", *columns])
            for mode, series in states.items():
                w.writerows(([mode, *row] for row in series))
        print(key, json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
