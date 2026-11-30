"""Balanced timing of the scalar and localized surface searches on the same rotating fixture."""
import argparse
import json
import platform
import subprocess
from pathlib import Path

import numpy as np

from secondary_rotating import errors


METHODS = ["bisection", "bisection_bound", "feature_scalar", "chen_local", "chen_cached_local", "bisection_even"]
TIMERS = ["detect_s", "closed_loop_s", "driven_s", "local_chart_s", "rotating_chord_s", "official_obb_s"]
COUNTS = ["whole_arc_depth_bounds", "monotone_endpoint_depths", "bisection_midpoint_depths",
          "reflected_releases", "endpoint_rotation_bounds", "refined_crossing_brackets", "posed_checks",
          "proposal_node_cap", "official_calls", "official_hits", "visited_nodes", "online_local_chart_builds",
          "budget_caps", "fallback_crossings", "negative_rechecks", "always_loaded_proofs"]


def orders():
    # The six Williams orders balance position and immediate predecessor;
    # each order's reverse is also a member of this set.
    base = [0, 1, 5, 2, 4, 3]
    for i in range(6):
        row = [METHODS[(i+j)%6] for j in base]
        yield row


def run(exe, method, tol, steps, repeat):
    return json.loads(subprocess.check_output([exe, method, str(tol), str(steps), str(repeat)], text=True))


def summary(row, ref):
    flags = [(e["pad"], e["enter"]) for e in row["events"]]
    if flags != [(1,True),(2,True),(2,False),(1,False)]:
        raise AssertionError(f"incorrect event sequence {flags}")
    error = max(abs(np.array([e["angle_rad"] for e in row["events"]]) - ref["events_rad"]))
    if error > row["angle_tolerance_rad"]:
        raise AssertionError("angular target missed")
    return {"events":row["events"], "prescribed":row["driven"], "feedback":row["closed_loop"],
            "max_angle_error_rad":error, "closed_loop_errors":errors(row["closed_loop"],ref["closed_loop"]),
            "prescribed_errors":errors(row["driven"],ref["driven"]), "work":{k:row[k] for k in COUNTS}}


def validate(measurements):
    for result in measurements["methods"].values():
        for name in ["closed_loop_errors","prescribed_errors"]:
            e=result[name]
            if (e["event_times_s"]>1e-8 or e["peak_force_N"]>1e-4 or
                max(e["peak_rotor_moment_Nm"],e["peak_base_moment_Nm"])>1e-6 or
                max(e["rotor_angular_impulse_Nms"],e["base_angular_impulse_Nms"])>1e-8 or
                e["sampled_speeds_rad_s"]>1e-6):
                raise AssertionError(f"common mechanical tolerance failed: {e}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable",type=Path)
    parser.add_argument("--directory",type=Path,default=Path("results/aes/contact-research/rotating-events"))
    args=parser.parse_args()
    ref=json.loads((args.directory/"chen.json").read_text())["reference"]
    exe=args.executable.resolve()
    out={"platform":platform.platform(), "reference_file":"chen.json", "tolerance_rad":2e-7, "nominal_steps":64,
         "methods":{}, "blocks":[], "coarse_control":{}, "timings":{}}
    for method in METHODS:
        out["coarse_control"][method]=summary(run(exe,method,2e-5,32,1),ref)
    for order in orders():
        block=[]
        for method in order:
            row=run(exe,method,2e-7,64,4)
            result=summary(row,ref)
            if method in out["methods"] and result!=out["methods"][method]:
                raise AssertionError(f"nondeterministic outputs for {method}")
            out["methods"][method]=result
            record={"method":method,"prepare_s":row["prepare_s"],**{k:row[k] for k in TIMERS}}
            record["closed_cycle_s"]=(np.array(row["detect_s"])+row["closed_loop_s"]).tolist()
            block.append(record)
        out["blocks"].append(block)
    for method in METHODS:
        samples=[next(r for r in block if r["method"]==method) for block in out["blocks"]]
        timing={"preparation_median_s":np.median([r["prepare_s"] for r in samples]),
                "first_cycle_including_preparation_median_s":np.median([r["prepare_s"]+r["closed_cycle_s"][0] for r in samples])}
        for key in [*TIMERS,"closed_cycle_s"]:
            # Equal weight per position block. Each process has one first run
            # and three repeated runs using the same geometry.
            medians=np.array([np.median(r[key][1:]) for r in samples])
            timing[key]={"block_median":np.median(medians),"min":min(medians),"max":max(medians)}
        out["timings"][method]=timing
    baseline=out["methods"]["chen_local"]
    cached=out["methods"]["chen_cached_local"]
    if baseline["events"]!=cached["events"] or baseline["feedback"]!=cached["feedback"]:
        raise AssertionError("endpoint rotation caching changed the mechanical trajectory")
    validate(out)
    args.directory.joinpath("bisection.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
