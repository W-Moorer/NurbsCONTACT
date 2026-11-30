"""Summarize paired shaft torques. Preserve failures and component-count errors."""

import argparse
import csv
import json
from math import sqrt
from pathlib import Path
from statistics import mean


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return int(row["stage"]), int(row["step"])


def summarize(rows, reference):
    if len(rows) != len(reference) or {key(r) for r in rows} != set(reference):
        raise ValueError("paired sample set differs")
    errors = []
    matches = 0
    for r in rows:
        if r["shaft_Nm"] in (None, ""):
            continue
        truth = reference[key(r)]
        errors.append(float(r["shaft_Nm"]) - float(truth["shaft_Nm"]))
        matches += int(r["regions"]) == int(truth["regions"])
    # A method must deliver every requested output to receive a batch error.
    return dict(
        poses=len(rows),
        resolved=len(errors),
        matching_regions=matches,
        rmse_Nm=sqrt(mean(e * e for e in errors)) if len(errors) == len(rows) else None,
        max_abs_Nm=max(map(abs, errors)) if len(errors) == len(rows) else None,
    )


def from_json(path):
    rows = json.loads(path.read_text())["rows"]
    return [
        dict(
            stage=r["stage"],
            step=r["step"],
            regions=r["regions"],
            shaft_Nm=r["wrench"][-1] if r["resolved"] else None,
        )
        for r in rows
    ]


def main(folder):
    output = {}
    for n, orders in ((5, (1, 2, 4)), (6, (1, 2, 4, 8)), (8, (2,))):
        for q in orders:
            rows = [r for r in csv_rows(folder / f"n{n}-q{q}.csv") if r["held_out"] == "True"]
            step = {key(r): dict(shaft_Nm=r["reference_Nm"], regions=r["step_regions"]) for r in rows}
            if n == 8:
                boolean = [
                    r for r in csv_rows(folder.parent / "pose-loads.csv") if int(r["subdivisions"]) == n
                ]
            else:
                boolean = csv_rows(folder.parent / ("local-poses.csv" if n == 5 else "local-poses-n6.csv"))
            local = {key(r): r for r in boolean if key(r) in step}
            output[f"original-n{n}-q{q}"] = dict(
                vs_STEP=summarize(rows, step), vs_same_mesh=summarize(rows, local)
            )
    for cohort, orders in (("independent", (1, 2, 4, 8)), ("stratified", (2, 8))):
        fresh = folder / cohort
        step = {key(r): r for r in from_json(fresh / "step-reference.json")}
        boolean = csv_rows(fresh / "boolean-n6.csv")
        local = {key(r): r for r in boolean}
        output[cohort + "-boolean-n6"] = summarize(boolean, step)
        for method in ("cad-compiled", "cad-boundary", "fixed96"):
            output[cohort + "-" + method] = summarize(from_json(fresh / (method + ".json")), step)
        for q in orders:
            rows = csv_rows(fresh / f"n6-q{q}.csv")
            output[f"{cohort}-n6-q{q}"] = dict(
                vs_STEP=summarize(rows, step), vs_same_mesh=summarize(rows, local)
            )
        output[cohort + "-n8-q2"] = summarize(csv_rows(fresh / "n8-q2.csv"), step)
        output[cohort + "-n5-q1"] = summarize(csv_rows(fresh / "n5-q1.csv"), step)
    (folder / "pose-metrics.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
