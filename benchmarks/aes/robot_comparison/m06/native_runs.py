"""Repeat the archived M06 project solver and RecurDyn models with fresh process clocks."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import local_recurdyn_slot, require_site
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
AES = ROOT / "benchmarks/aes"
sys.path.insert(0, str(AES))
sys.path.insert(0, str(AES / "candidate_curves"))
from commercial_shuttle import plot_channels
from cpu_backend_run import digest

CAD_INPUT = ROOT / "build/github-cpu-recheck/00d0f2a2"
RD_INPUT = ROOT / "build/robot-comparison/m06/published-inputs/matched-gmsh.rmd"
ARCHIVE = ROOT / "results/aes/cpu-bezier/standalone/responses.npz"


@local_recurdyn_slot()
def commercial(work, exe, source):
    start = time.perf_counter()
    if exe != (Path(os.environ["PATH_RECURDYN"]) / "Solver/RDSolverRun.exe").resolve():
        raise ValueError("Use the installed RecurDyn solver.")
    deck = work / "reducer.rmd"
    shutil.copyfile(source, deck)
    (work / "reducer.rss").write_text("SIM/DYN, END=5, STEP=50000\nSTOP\n", encoding="ascii")
    init = time.perf_counter() - start
    with (work / "commercial.log").open("wb") as log:
        tic = time.perf_counter()
        subprocess.run([str(exe), "reducer.rmd", "reducer.rss"], cwd=work, input=b"\n",
                       stdout=log, stderr=subprocess.STDOUT, check=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        solve = time.perf_counter() - tic
    tic = time.perf_counter()
    msg = (work / "reducer.msg").read_text(errors="replace")
    if "Analysis is accomplished successfully" not in msg:
        raise ValueError("commercial solver did not report successful completion")
    cpu = re.search(r"CPU Time\s*=\s*([\d.]+)\s*Second", msg)
    if not cpu:
        raise ValueError("commercial solver CPU clock missing")
    rplt = work / "reducer.rplt"
    cols = plot_channels(rplt)
    torque = cols["Contact/Solid Contact/Mesh1/TZ_SolidContact"] / 1000
    v = cols["Bodies/Shaft2/Vel_RZ"]
    values = np.column_stack((cols["TIME"], v, torque))
    details = dict(engine="RecurDyn 2023", initialization_s=init, solver_process_wall_s=solve,
                   solver_cpu_s=float(cpu.group(1)), source_sha256=digest(source),
                   raw_sha256=digest(rplt), executable_sha256=digest(exe),
                   phase_scope="Deck copy and command generation, then standalone solver from launch to exit including initialization and native RPLT writing.",
                   raw_channel="Contact/Solid Contact/Mesh1/TZ_SolidContact (N mm), /1000")
    return values, details, tic


def project(work, exe, scene, substeps):
    require_site("cad")
    from cpu_cad_pressure_report import history
    env = os.environ.copy()
    args = [exe, scene, "0", str(.0001/substeps), "5", str(substeps), work / "response", "--method", "cad-compiled",
            "--solver", "penalty", "--penalty-stiffness", "shared", "--geometry-update", "predictor",
            "--spectral-radius", "0", "--progress", work / "progress.csv"]
    with (work / "cad.log").open("wb") as log:
        tic = time.perf_counter()
        subprocess.run(args, env=env, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)
        process_wall = time.perf_counter() - tic
    tic = time.perf_counter()
    with (work / "response.stats.csv").open(newline="") as stream:
        stats = next(csv.DictReader(stream))
    if int(stats["steps"]) != 50000*substeps:
        raise ValueError("incomplete CAD solve")
    trace = history(work / "response.csv", scene)
    values = np.column_stack((trace["time_s"], trace["speed"][:, 2], trace["output_torque_Nm"]))
    details = dict(engine="NurbsCONTACT CAD", internal_step_s=.0001/substeps, initialization_s=float(stats["setup_s"]),
                   solver_wall_s=float(stats["wall_s"]), solver_process_wall_s=process_wall,
                   raw_sha256=digest(work / "response.csv"), source_sha256=digest(scene),
                   executable_sha256=digest(exe), requested_workers=env.get("OMP_NUM_THREADS"),
                   raw_channel="generalized_force2 minus binding, braking and applied shaft terms (N m)")
    return values, details, tic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["recurdyn", "cad"])
    parser.add_argument("work", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--cad-substeps",type=int,choices=[1,2,4],default=1)
    a = parser.parse_args()
    require_site(a.engine)
    work = a.work.resolve()
    work.mkdir(exist_ok=True, parents=True)
    if (work / "reducer.rplt").exists() or (work / "response.stats.csv").exists():
        raise FileExistsError("Choose a fresh work directory for each native simulation")
    if a.engine == "recurdyn":
        exe = a.exe or Path(os.environ["PATH_RECURDYN"]) / "Solver/RDSolverRun.exe"
        values, details, export_start = commercial(work, exe.resolve(), a.source or RD_INPUT)
        baseline = "recurdyn"
    else:
        exe = a.exe or ROOT / "build/server2-core/nc_contact_runtime"
        published = RD_INPUT.parent / "scene/common-200.scene"
        scene = a.source or (published if published.is_file() else CAD_INPUT / "inputs/scene/common-200.scene")
        values, details, export_start = project(work, exe.resolve(), scene, a.cad_substeps)
        baseline = "compiled"
    if not np.isfinite(values).all():
        raise ValueError("nonfinite native response")
    np.testing.assert_allclose(values[:,0], np.arange(50001)*.0001, rtol=0, atol=1e-9)
    np.savetxt(work / "trace.csv", values, delimiter=",", comments="", fmt="%.16g",
               header="time_s,v2_rad_s,output_contact_torque_Nm")
    details["export_and_extraction_s"] = time.perf_counter() - export_start
    with np.load(ARCHIVE) as frozen:
        details["max_difference_vs_archived_same_engine_Nm"] = float(
            max(abs(values[:,2] - frozen[f"{baseline}_output_torque_Nm"])))
    details["samples"] = len(values)
    details["physical_s"] = float(values[-1,0])
    details["output_dt_s"] = .0001
    (work / "native.json").write_text(json.dumps(details, indent=2) + "\n")
    print(json.dumps(details), flush=True)


if __name__ == "__main__":
    main()
