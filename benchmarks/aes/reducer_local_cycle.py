"""Drive the native HHT solver with local sampled-P2 or compiled CAD contact."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter

import psutil


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(args):
    process = psutil.Process()
    cpus = process.cpu_affinity()[: args.cores]
    if len(cpus) != args.cores:
        raise ValueError("Requested more logical CPUs than the process may use")
    process.cpu_affinity(cpus)
    # Import the geometry libraries after setting the thread-pool affinity.
    from reducer_local_p2 import AUDIT, LocalPair

    config = json.loads((AUDIT / "poses.json").read_text())
    if digest(args.scene) != config["scene_sha256"]:
        raise ValueError("Expected the frozen two-stage reducer load history")
    work = args.output
    work.mkdir(parents=True, exist_ok=False)
    command = [
        str(args.exe),
        str(args.scene),
        "0",
        str(config["dt_s"]),
        str(args.duration),
        "1",
        str(work / "response"),
        "--method",
        "cad-boundary" if args.method == "cad-boundary-96" else args.method,
        "--solver",
        "penalty",
        "--penalty-stiffness",
        "shared",
        "--geometry-update",
        "predictor",
        "--spectral-radius",
        "0",
        "--progress",
        str(work / "progress.csv"),
    ]
    pairs = {}
    assets = {}
    stage_names = [name for stage in config["stages"] for name in stage["parts"]]
    direct = args.method == "mesh-p2-rays"
    extension = {"mesh-p2-local": ".npz", "mesh-p2-rays": ".raymesh"}.get(args.method, ".ncpart")
    if direct:
        prep = json.loads((args.parts / "preparation.json").read_text())
        if args.subdivisions != prep["subdivisions"]:
            raise ValueError("P2 subdivision count differs from the prepared ray meshes")
    for name in stage_names:
        assets[name] = digest(args.parts / (name + extension))
        if direct and assets[name] != prep["parts"][name]["sha256"]:
            raise ValueError(f"Invalid native ray geometry for {name}")
    errors = []
    calls = 0
    start = perf_counter()
    if args.method == "mesh-p2-local":
        for stage in config["stages"]:
            pairs[tuple(stage["parts"])] = LocalPair(args.parts, stage, args.subdivisions)
    elif direct:
        command.extend(["--mesh-dir", str(args.parts), "--ray-order", str(args.ray_order)])
    else:
        command.extend(["--compiled-dir", str(args.parts)])
        if args.method == "cad-boundary-96":
            command.extend(["--cubature", "fixed96"])
    prepared = perf_counter()
    with (work / "native.log").open("w") as log:
        with subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1
        ) as solver:
            try:
                for line in solver.stdout:
                    kind, first, second, *values = line.split()
                    if kind != "Q" or len(values) != 14:
                        raise ValueError(f"Unexpected native query: {line}")
                    pose = list(map(float, values))
                    calls += 1
                    try:
                        regions = pairs[first, second].query(pose)
                    except ValueError as exc:
                        errors.append(dict(call=calls, parts=[first, second], pose=pose, reason=str(exc)))
                        reply = "U"
                    else:
                        reply = " ".join(
                            ["OK", str(len(regions)), *(repr(float(x)) for r in regions for x in r)]
                        )
                    solver.stdin.write(reply + "\n")
                    solver.stdin.flush()
            except BaseException:
                solver.kill()
                raise
            finally:
                solver.stdin.close()
            code = solver.wait()
    elapsed = perf_counter() - start
    summary = dict(
        method=args.method,
        scene_sha256=digest(args.scene),
        exe_sha256=digest(args.exe),
        assets=assets,
        dt_s=config["dt_s"],
        duration_s=args.duration,
        cpu_affinity=cpus,
        subdivisions=args.subdivisions if pairs or direct else None,
        ray_order=args.ray_order if direct else None,
        region_calls=calls if pairs else None,
        cold_to_exit_s=elapsed,
        python_geometry_setup_s=prepared - start,
        exit_code=code,
        unresolved_queries=len(errors) if pairs else None,
        first_unresolved=errors[:1],
        sector_counts={",".join(key): list(map(len, pair.caches)) for key, pair in pairs.items()},
    )
    trace = work / "response.csv"
    if code == 0:
        if not pairs:
            with (work / "response.stats.csv").open() as stream:
                summary["unresolved_queries"] = int(next(csv.DictReader(stream))["unresolved_queries"])
        with trace.open() as f:
            rows = list(csv.DictReader(f))
        first, last = rows[0], rows[-1]
        import math

        summary.update(
            steps=len(rows) - 1,
            final_time_s=float(last["time_s"]),
            output_revolutions=(float(last["q2"]) - float(first["q2"])) / (2 * math.pi),
            final_output_speed_rad_s=float(last["v2"]),
            peak_normal_N=[max(float(row[f"p{i}_normal_N"]) for row in rows) for i in (0, 1)],
            response_sha256=digest(trace),
        )
        if abs(summary["final_time_s"] - args.duration) > 1e-9:
            raise ValueError("Incomplete native trajectory")
    if errors:
        (work / "unresolved.json").write_text(json.dumps(errors, indent=2) + "\n")
    progress = work / "progress.csv"
    if progress.is_file():
        with progress.open() as stream:
            last = next(reversed(list(csv.DictReader(stream))), None)
        if last:
            summary["last_progress_s"] = float(last["time_s"])
    (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("parts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--method",
        choices=["cad-compiled", "cad-boundary", "cad-boundary-96", "mesh-p2-local", "mesh-p2-rays"],
        required=True,
    )
    parser.add_argument("--duration", type=float, default=0.14)
    parser.add_argument("--subdivisions", type=int, default=5)
    parser.add_argument("--ray-order", type=int, choices=range(1,33), default=1)
    parser.add_argument("--cores", type=int, default=4)
    args = parser.parse_args()
    if args.cores < 1 or args.subdivisions < 1:
        parser.error("expected positive cores and subdivisions")
    raise SystemExit(run(args))
