"""Replay published CGF rigid-contact scenes through the native CAD/SOCCP time loop."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


SOURCE = "https://github.com/matthcsong/fbf-sca-2026/tree/b3f3c5ca646b39a1bc4fbd8c3ebfb6810fee4bd0/paper_examples"
CASES = ("incline_040", "incline_050", "incline_055", "ball_paper", "ball_code", "box_050", "box_055")


def scene(name):
    slope = math.atan(.5) if name.startswith("incline") else 0.
    normal = (math.sin(slope), math.cos(slope))
    if name.startswith("ball"):
        radius, initial = (.05, 2.) if name == "ball_paper" else (.25, 4.)
        mass, depth, angle_speed, mu = 1., radius+.001, -200., .5
        inertia = [2*radius**2/5]*3
        solid = ("sphere", 1000*radius)
        ground = ("box", 30000, 1000, 100, 0)
        duration = 130/60 if name == "ball_paper" else 4.
    else:
        incline = name.startswith("incline")
        x, y, z = (1., 1., 1.) if incline else (.3, 1.2, .6)
        mass = x*y*z*(1000 if incline else 200)
        depth = z/2+(.001 if incline else 0.)
        initial, angle_speed, mu = (0. if incline else 4.), 0., int(name[-3:])/100
        inertia = [mass*a/12 for a in (y*y+z*z, x*x+z*z, x*x+y*y)]
        solid, ground = ("box", x*1000, y*1000, z*1000, 0), ("box", 10000, 3000, 100, 0)
        duration = 2.
    def body(file, m, height):
        return (f'body "{file}.step" {m} {height*normal[0]} 0 {height*normal[1]} '
                f'0 1 0 {slope} 0 0 0 -1 0 0 0 0')
    lines = ["nc-contact-v2", "gravity 0 0 -9.81 0 2 1", body("ground", 0, -.05),
             body("body", mass, depth), f"surface 0 1 5000 1 0 {mu} .001 .020", "drives 0",
             "free-bodies 1", "free 1 "+" ".join(map(str, [*inertia, 0, 0, 0, initial, 0, 0, 0, angle_speed, 0]))]
    return solid, ground, "\n".join(lines)+"\n", duration


def native(exe, work, name, rate):
    folder = work / f"{name}-{rate}"
    folder.mkdir()
    solid, ground, lines, duration = scene(name)
    def run(args):
        return subprocess.run([str(exe), *map(str, args)], cwd=folder, check=True,
                              text=True, capture_output=True, timeout=300)
    result = dict(scene=name, steps_per_second=rate, duration_s=duration)
    try:
        for shape, file in ((solid, "body.step"), (ground, "ground.step")):
            run(["make", *shape, file])
        (folder/"case.scene").write_text(lines, encoding="utf-8")
        run(["case.scene", 0, 1/rate, duration, 1, "out", "--method", "cad-occt", "--solver", "soccp"])
    except subprocess.CalledProcessError as e:
        return dict(result, completed=False, error=(e.stderr.strip() or str(e.returncode))), []
    except subprocess.TimeoutExpired:
        return dict(result, completed=False, error="300 s timeout"), []
    with (folder/"out.csv").open() as f:
        rows = []
        for frame in csv.DictReader(f):
            row = {k:float(frame[k]) for k in ("time_s","b1_x_m","b1_z_m","v0","v2","b1_wy_rad_s",
                                                "b1_qw","b1_qx","b1_qy","b1_qz","p0_normal_N","p0_friction_N")}
            row["pitch_deg"] = math.degrees(math.asin(max(-1., min(1., 2*(
                row["b1_qw"]*row["b1_qy"] - row["b1_qz"]*row["b1_qx"])))))
            row["body_z_tilt_deg"] = math.degrees(math.acos(max(-1., min(1., 1-2*(
                row["b1_qx"]**2 + row["b1_qy"]**2)))))
            rows.append(row)
    if (len(rows) != round(duration*rate)+1 or abs(rows[-1]["time_s"]-duration)>1e-8
            or not all(math.isfinite(v) for row in rows for v in row.values())):
        raise ValueError(f"incomplete/nonfinite run {name} at {rate} Hz")
    with (folder/"out.stats.csv").open() as f:
        stats = next(csv.DictReader(f))
    if stats["solver"] != "soccp":
        raise ValueError("wrong solver")
    final = rows[-1]
    result.update(completed=True, frames=len(rows), final_x_m=final["b1_x_m"], final_vx_m_s=final["v0"],
                  final_wy_rad_s=final["b1_wy_rad_s"], final_pitch_deg=final["pitch_deg"],
                  max_abs_pitch_deg=max(abs(r["pitch_deg"]) for r in rows),
                  peak_body_z_tilt_deg=max(r["body_z_tilt_deg"] for r in rows),
                  final_body_z_tilt_deg=final["body_z_tilt_deg"],
                  impulse_solves=int(stats["impulse_solves"]),
                  impulse_regions=int(stats["impulse_regions"]),
                  impulse_residual_m_s=float(stats["impulse_residual_m_s"]))
    if name.startswith("incline"):
        dx, dz = (final[k]-rows[0][k] for k in ("b1_x_m","b1_z_m"))
        result["slope_travel_m"] = (2*dx-dz)/math.sqrt(5)
        result["paper_reference_m"] = .5*max(0, 9.81*(1-2*int(name[-3:])/100)/math.sqrt(5))*duration**2
    if name.startswith("ball"):
        rad, v = (.05, 2.) if name == "ball_paper" else (.25, 4.)
        limit = (5*v-400*rad)/7
        roll = (v+200*rad)/(3.5*.5*9.81)
        sample = rows[math.ceil(roll*rate)]
        result.update(rolling_reference_vx=limit, rolling_reference_wy=limit/rad,
                      first_frame_after_reference_roll_s=sample["time_s"],
                      vx_at_reference_roll=sample["v0"], wy_at_reference_roll=sample["b1_wy_rad_s"],
                      x_at_reference_roll=sample["b1_x_m"], normal_at_reference_roll_N=sample["p0_normal_N"])
    return result, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--rates", type=int, nargs="+", default=[60,120])
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    exe = args.exe.resolve()
    args.output.mkdir(exist_ok=True, parents=True)
    runs = []
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(native, exe, Path(tmp), case, rate) for rate in args.rates for case in CASES]
        for f in futures:
            summary, rows = f.result()
            runs.append((summary, rows))
            print(json.dumps(summary), flush=True)
    with (args.output/"native-traces.csv.gz").open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="") as out:
                writer = None
                for summary, rows in runs:
                    for row in rows:
                        record = dict(scene=summary["scene"], steps_per_second=summary["steps_per_second"], **row)
                        if writer is None:
                            writer = csv.DictWriter(out, fieldnames=record, lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(record)
    payload = dict(upstream=SOURCE, exe_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                   runs=[s for s, _ in runs])
    (args.output/"native-summary.json").write_text(json.dumps(payload, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
