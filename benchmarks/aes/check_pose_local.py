"""Audit held-out pose order, cold starts, independent geometry and closed-loop work."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired(data):
    index = {
        (r["round"], r["stage"], r["mode"], r["reverse"], r["reset"]): {z["step"]: z for z in r["rows"]}
        for r in data["runs"]
    }
    results = []
    for (rnd, stage, mode, rev, reset), forward in index.items():
        if rev or reset:
            continue
        reverse = index[rnd, stage, mode, True, False]
        comparisons = {"reverse": reverse}
        if mode == "pose-adaptive":
            comparisons["reset"] = index[rnd, stage, mode, False, True]
            comparisons["other_round"] = index[1, stage, mode, False, False]
        for name, history in comparisons.items():
            if set(forward) != set(history) or not all(
                r["resolved"] for r in [*history.values(), *forward.values()]
            ):
                raise ValueError("Missing or unresolved pose")
            deltas = np.array([np.array(r["wrench"]) - history[i]["wrench"] for i, r in forward.items()])
            face_mismatches = sum(r["faces"] != history[i]["faces"] for i, r in forward.items())
            if mode == "pose-adaptive" and (face_mismatches or np.any(deltas)):
                raise ValueError(f"Pose-local mismatch in {name} stage {stage}: {deltas.max()}")
            results.append(
                dict(
                    round=rnd,
                    stage=stage,
                    mode=mode,
                    comparison=name,
                    max_axis_Nm=float(max(abs(deltas[:, -1]))),
                    face_mismatches=face_mismatches,
                    max_force_N=float(max(np.linalg.norm(deltas[:, 1:4], axis=1))),
                )
            )
    costs = [
        dict(
            round=r["round"],
            stage=r["stage"],
            mode=r["mode"],
            reverse=r["reverse"],
            reset=r["reset"],
            **{
                key: sum(row[key] for row in r["rows"])
                for key in ("query_s", "broad_s", "window_builds", "window_reuses", "rules", "converged")
            },
        )
        for r in data["runs"]
    ]
    return dict(matches=results, costs=costs)


def oracle(folder):
    ref = read(folder / "step-reference.json")["rows"]
    normal = {r["mode"]: {} for r in read(folder / "runs.json")["runs"]}
    for mode, file in (("mesh-obb", "mesh.json"), ("cad-compiled", "cad.json")):
        d = read(folder / file)
        expected = read(folder.parent.parent / "cpu-bezier/boundary/probe-builds.json")[mode]
        if (d["assets"], d["executable_sha256"]) != (expected["assets"], expected["executable_sha256"]):
            raise ValueError("Different baseline input")
        normal[mode] = {(r["stage"], r["step"]): (r["regions"], r["wrench"]) for r in d["rows"]}
    for r in read(folder / "runs.json")["runs"]:
        if r["round"] == 1 and not r["reverse"] and not r["reset"]:
            for row in r["rows"]:
                normal[r["mode"]][r["stage"], row["step"]] = (len(row["faces"]), row["wrench"])
    result = {}
    for method, rows in normal.items():
        errors = []
        for r in ref:
            count, w = rows[r["stage"], r["step"]]
            if w is None:
                raise ValueError("Unresolved independent comparison")
            delta = np.array(w) - r["wrench"]
            errors.append(
                dict(
                    stage=r["stage"],
                    step=r["step"],
                    delta_axis_Nm=float(delta[-1]),
                    force_error_N=float(np.linalg.norm(delta[1:4])),
                    count_match=count == r["regions"],
                )
            )
        result[method] = dict(
            rows=errors,
            max_axis_Nm=max(abs(e["delta_axis_Nm"]) for e in errors),
            median_axis_Nm=median(abs(e["delta_axis_Nm"]) for e in errors),
        )
    return result


def dynamics(folder):
    records = {}
    for mode in ("adaptive", "pose-adaptive"):
        prefix = folder / f"runtime-{mode}"
        with prefix.with_suffix(".stats.csv").open(newline="") as f:
            (stats,) = csv.DictReader(f)
        with prefix.with_suffix(".csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 501 or any(
            abs(float(row["time_s"]) - 0.0001 * i) > 1e-12 for i, row in enumerate(rows)
        ):
            raise ValueError("Incomplete 50 ms run")
        for row in rows:
            if not all(
                np.isfinite(float(row[key])) for key in ("q0", "q1", "q2", "p0_normal_N", "p1_normal_N")
            ):
                raise ValueError("Nonfinite response")
        records[mode] = dict(
            statistics=stats,
            sha256=hashlib.sha256(prefix.with_suffix(".csv").read_bytes()).hexdigest(),
            response=[list(map(float, (r["q2"], r["p0_normal_N"], r["p1_normal_N"]))) for r in rows],
        )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "runtime_folder", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = dict(
        main=paired(read(args.folder / "runs.json")),
        small=paired(read(args.folder / "small-runs.json")),
        independent=oracle(args.folder),
        closed_loop=dynamics(args.runtime_folder),
    )
    args.output.write_text(
        json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8"
    )
