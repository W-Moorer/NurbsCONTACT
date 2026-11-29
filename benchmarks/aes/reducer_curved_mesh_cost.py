"""Time the three 25-pose audits with file loading and geometric setup included."""

import argparse
import csv
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from importlib.metadata import version

import numpy as np
import psutil

from reducer_curved_mesh import AUDIT, replay, sha256
from cpu_cad_pressure_report import wrench


def native(exe, parts, config):
    values = []
    query_s = 0.0
    for stage in config["stages"]:
        files = [parts / (name + ".ncpart") for name in stage["parts"]]
        inputs = "".join(" ".join(format(x, ".17g") for x in pose) + "\n" for pose in stage["poses"])
        proc = subprocess.run(
            [exe, *files, str(stage["limit_m"])], input=inputs, text=True, capture_output=True, check=True
        )
        for pose, line in zip(stage["poses"], proc.stdout.splitlines(), strict=True):
            data = json.loads(line)
            if not data["resolved"]:
                raise ValueError("Unresolved frozen CAD pose")
            load = wrench(
                data["regions"], pose[7:10], pose[10:13], stage["stiffness_N_m"], stage["limit_m"], True
            )
            values.append(load[-1])
            query_s += data["query_s"]
    return values, query_s


def measure(work, flat, exe, parts, subdivisions, repeats, cores, output):
    config = json.loads((AUDIT / "poses.json").read_text())
    builds = json.loads((AUDIT / "probe-builds.json").read_text())["cad-compiled"]
    exe_digest = sha256(exe)
    if any(sha256(parts / name) != digest for name, digest in builds["assets"].items()):
        raise ValueError("CAD part does not match the frozen baseline")
    with (AUDIT / "pose-loads.csv").open() as stream:
        archived = {
            (int(r["stage"]), int(r["step"])): float(r["shaft_Nm"])
            for r in csv.DictReader(stream)
            if r["method"] == "cad-compiled"
        }
    target = [archived[(s["stage"], step)] for s in config["stages"] for step in s["steps"]]
    available = psutil.Process().cpu_affinity()
    if not 1 <= cores <= len(available) or repeats < 2:
        raise ValueError("Request at least two repeats and a valid number of logical CPUs")
    psutil.Process().cpu_affinity(available[:cores])
    results = []
    p2_values = None
    if json.loads((flat / "preparation.json").read_text())["subdivisions"] != subdivisions:
        raise ValueError("Flat inputs must match the quadratic evaluation grid")
    methods = ("cad-compiled", "P2", "flat")
    with TemporaryDirectory() as temp:
        table = Path(temp) / "loads.csv"
        for pair in range(repeats + 1):
            offset = pair % len(methods)
            for method in methods[offset:] + methods[:offset]:
                start = perf_counter()
                if method == "cad-compiled":
                    values, query_s = native(exe, parts, config)
                    expected = target
                else:
                    replay(flat if method == "flat" else work, subdivisions, table, flat=method == "flat")
                    with table.open() as stream:
                        rows = list(csv.DictReader(stream))
                    if any(r["status"] != "resolved" for r in rows):
                        raise ValueError("Unresolved mesh result in matched-cost run")
                    query_s = sum(float(r["query_s"]) for r in rows)
                    values = [float(r["shaft_Nm"]) for r in rows]
                    if p2_values is None:
                        p2_values = values
                    expected = p2_values
                elapsed = perf_counter() - start
                if len(values) != len(target) or not np.allclose(values, expected, rtol=0, atol=1e-6):
                    raise ValueError(f"Load reproduction failed for {method}")
                results.append(
                    dict(pair=pair, warmup=pair == 0, method=method, batch_s=elapsed, query_s=query_s)
                )
                print(method, pair, f"{elapsed:.3f} s", flush=True)
    report = dict(
        logical_cpus=available[:cores],
        platform=platform.platform(),
        python=platform.python_version(),
        manifold3d=version("manifold3d"),
        subdivisions=subdivisions,
        native_exe_sha256=exe_digest,
        rows=results,
    )
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("flat", type=Path)
    parser.add_argument("exe", type=Path)
    parser.add_argument("parts", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--subdivisions", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cores", type=int, default=4)
    args = parser.parse_args()
    measure(
        args.work,
        args.flat,
        args.exe.resolve(),
        args.parts,
        args.subdivisions,
        args.repeats,
        args.cores,
        args.out,
    )
