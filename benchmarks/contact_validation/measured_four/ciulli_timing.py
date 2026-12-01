"""Time fresh 60 rpm runs and check that each reproduces the published load trace."""

import argparse
import csv
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
from open_impact import require_site


def measure(work, reference_root, exe, deflections):
    engines = ["recurdyn"] if sys.platform == "win32" else ["cad", "mujoco", "drake"]
    settings = {
        "cad": ("newcam/cad", ["--exe", str(exe)]),
        "mujoco": (
            "cam-refined/mujoco-native-critical-64",
            ["--native-ccd", "--critical", "--segments", "64", "--dt", ".00005"],
        ),
        "drake": ("cam-refined/drake-64", ["--segments", "64", "--dt", ".000125"]),
        "recurdyn": ("cam/recurdyn", []),
    }
    if deflections:
        require_site("cad")
        engines = []
        for d in deflections:
            if d <= 0:
                raise ValueError("A mesh deflection must be positive in metres")
            label = "cad-mesh-" + str(d)
            settings[label] = (
                "newcam/" + label,
                ["--exe", str(exe), "--deflection", str(d)],
            )
            engines.append(label)
    for e in engines:
        require_site("cad" if e.startswith("cad-mesh-") else e)
    if sys.platform == "linux":
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    work.mkdir(exist_ok=True, parents=True)
    if "cad" in engines or deflections:
        for name in ["cam.step", "plate.step"]:
            (work / name).write_bytes((reference_root / "newcam" / name).read_bytes())
    env = dict(
        os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    driver = Path(__file__).with_name("ciulli_cam.py")
    result = work / (
        "mesh.csv"
        if deflections
        else "windows.csv" if sys.platform == "win32" else "server2.csv"
    )
    with result.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "engine",
                "trial",
                "elapsed_s",
                "max_trace_change_N",
                "host",
                "logical_cpus",
            ]
        )
        for trial in range(3):
            for engine in (
                engines[trial % len(engines) :] + engines[: trial % len(engines)]
            ):
                path, args = settings[engine]
                selector = "cad" if engine.startswith("cad-mesh-") else engine
                cmd = [
                    sys.executable,
                    str(driver),
                    selector,
                    str(work),
                    "--rpm",
                    "60",
                    *args,
                ]
                start = time.perf_counter()
                subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL)
                elapsed = time.perf_counter() - start
                name = path.split("/")[1] + "-60-pixels.csv"

                def loads(folder):
                    return np.loadtxt(folder / name, skiprows=1, delimiter=",")[:, 1]

                change = np.max(
                    np.abs(loads(work) - loads(reference_root / path.split("/")[0]))
                )
                if change > 1e-4:
                    raise ValueError(f"Timed run altered the output: {change} N")
                writer.writerow(
                    [engine, trial + 1, round(elapsed, 6), change, platform.node(), 1]
                )
                stream.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("reference_root", type=Path)
    p.add_argument("--exe", type=Path)
    p.add_argument("--deflection", type=float, nargs="+", default=[])
    a = p.parse_args()
    measure(a.work, a.reference_root, a.exe, a.deflection)
