"""Measure fixed-order and affine-moment cubature in one closed-loop pad release."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from moment_study import box


SCENE = """nc-contact-v1
gravity 0 0 0 1 2 1
coordinate 1 0 0 0 0 0 0
body "small.step" 0 0 0 0 0 0 1 0 0 0 0 -1 0 0 0 0
body "large.step" 0 0 0 .0019 0 0 1 0 0 0 0 -1 0 0 0 1 0 0 0 1
surface 0 1 1e6 1 0 0 .0005 .00018
"""


def run(runtime, folder, mode):
    scene = folder / "release.scene"
    output = folder / mode
    start = perf_counter()
    subprocess.run(
        [
            str(runtime),
            str(scene),
            ".0001",
            ".0001",
            ".0024",
            "1",
            str(output),
            "--method",
            "cad-boundary",
            "--cubature",
            mode,
            "--penalty-stiffness",
            "shared",
            "--geometry-update",
            "newton",
            "--spectral-radius",
            "1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    elapsed = perf_counter() - start
    with output.with_suffix(".stats.csv").open() as f:
        stats = next(csv.DictReader(f))
    with output.with_suffix(".csv").open() as f:
        rows = list(csv.DictReader(f))
    t, q, v, force = np.array([[float(r[k]) for k in ("time_s", "q0", "v0", "p0_normal_N")] for r in rows]).T
    assert len(t) == 25 and force[0] > 0 and force[-1] == 0
    d, omega = 1e-4, 1000.0
    release = np.pi / (2 * omega)
    exact_q = np.where(t <= release, d * (1 - np.cos(omega * t)), d + d * omega * (t - release))
    exact_v = np.where(t <= release, d * omega * np.sin(omega * t), d * omega)
    exact_force = np.where(t <= release, 1e6 * d * np.cos(omega * t), 0.0)
    return np.array([q, v, force]), dict(
        process_s=elapsed,
        max_q_error_m=float(max(abs(q - exact_q))),
        max_v_error_m_s=float(max(abs(v - exact_v))),
        max_force_error_N=float(max(abs(force - exact_force))),
        first_zero_load_time_s=float(t[force == 0][0]),
        **{k: float(stats[k]) for k in ("wall_s", "setup_s")},
        **{
            k: int(stats[k])
            for k in (
                "accepted",
                "subdivisions",
                "force_evaluations",
                "cad_patch_queries",
                "cad_moment_cells",
                "cad_moment_columns_saved",
                "cad_quadrature_columns",
            )
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    study = dict(
        mass_kg=1,
        stiffness_N_m=1e6,
        initial_depth_m=1e-4,
        step_s=0.0001,
        duration_s=0.0024,
        analytic_release_s=np.pi / 2000,
        runs=[],
    )
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "release.scene").write_text(SCENE)
        box(folder / "small.ncpart", [1.0, 1.0, 1.0])
        box(folder / "large.ncpart", [1.4, 1.4, 1.0])
        for modes in [("fixed96", "fixed96-moments"), ("fixed96-moments", "fixed96")]:
            records = {}
            traces = {}
            for mode in modes:
                traces[mode], records[mode] = run(args.runtime, folder, mode)
            errors = np.max(np.abs(traces["fixed96"] - traces["fixed96-moments"]), axis=1)
            assert np.all(errors < [1e-11, 1e-8, 1e-5])
            records.update(
                zip(("max_mode_delta_q_m", "max_mode_delta_v_m_s", "max_mode_delta_force_N"), errors.tolist())
            )
            study["runs"].append(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(study, indent=2) + "\n")
