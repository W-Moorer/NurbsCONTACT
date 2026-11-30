"""Prepare the sampled P2 assets and audit native penetration against frozen STEP poses."""

import argparse
import csv
import json
import random
import struct
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np

from reducer_curved_mesh import AUDIT, linearized_mesh, sha256


def prepare(args):
    if args.n < 1:
        raise ValueError("expected positive P2 subdivisions")
    source = json.loads((args.source / "preparation.json").read_text())
    args.assets.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, meta in source["assets"].items():
        part = Path(name).stem
        path = args.source / (part + ".npz")
        if sha256(path) != meta["archive_sha256"]:
            raise ValueError(f"unexpected P2 geometry for {part}")
        start = perf_counter()
        xyz, faces = linearized_mesh(path, args.n)
        out = args.assets / (part + ".raymesh")
        with out.open("wb") as stream:
            stream.write(struct.pack("<8sII", b"NCRAY001", len(xyz), len(faces)))
            (xyz * 0.001).astype("<f8").tofile(stream)
            faces.astype("<u4").tofile(stream)
        stats[part] = dict(
            facets=len(faces),
            bytes=out.stat().st_size,
            setup_s=perf_counter() - start,
            source_sha256=meta["archive_sha256"],
            sha256=sha256(out),
        )
    (args.assets / "preparation.json").write_text(
        json.dumps(dict(subdivisions=args.n, parts=stats), indent=2) + "\n"
    )


def replay(args):
    from cpu_cad_pressure_report import wrench

    assets = json.loads((args.assets / "preparation.json").read_text())
    cfg = json.loads((args.audit / "poses.json").read_text())
    truth = json.loads((args.audit / "step-reference.json").read_text())
    refs = {(row["stage"], row["step"]): row for row in truth["rows"]}
    rows = []
    for stage in cfg["stages"]:
        paths = [args.assets / (p + ".raymesh") for p in stage["parts"]]
        if any(sha256(path) != assets["parts"][path.stem]["sha256"] for path in paths):
            raise ValueError("ray mesh digest mismatch")
        pairs = list(zip(stage["steps"], stage["poses"], strict=True))
        if "targets" in cfg:
            pairs = [(step, pose) for step, pose in pairs if step in cfg["targets"]]
        inputs = "".join(" ".join(map(str, pose)) + "\n" for _, pose in pairs)
        cmd = [str(args.exe), *map(str, paths), str(stage["limit_m"]), str(args.order)]
        run = subprocess.run(cmd, input=inputs, text=True, stdout=subprocess.PIPE, check=True)
        for line, (step, pose) in zip(run.stdout.splitlines(), pairs, strict=True):
            sample = json.loads(line)
            ref = refs[stage["stage"], step]
            regions = sample["regions"] if sample["resolved"] else None
            force = wrench(regions, pose[7:10], pose[10:13], stage["stiffness_N_m"], stage["limit_m"], True)
            ok = force is not None and np.isfinite(force).all()
            held_out = stage.get("held_out_steps", cfg.get("targets", []))
            rows.append(
                dict(
                    stage=stage["stage"],
                    step=step,
                    held_out=step in held_out,
                    subdivisions=assets["subdivisions"],
                    order=args.order,
                    status="resolved" if ok else "unresolved",
                    regions=len(regions) if regions is not None else None,
                    step_regions=ref["regions"],
                    shaft_Nm=force[-1] if ok else None,
                    reference_Nm=ref["wrench"][-1],
                    query_s=sample["query_s"],
                )
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def holdout(args):
    """Take six predetermined times across the five-second trajectory on both gear pairs."""
    cfg = json.loads((AUDIT / "poses.json").read_text())
    timings = json.loads((AUDIT.parent / "standalone/simulation-timing/cpu-worker-scaling.json").read_text())
    (record,) = [
        r
        for r in timings["cpu_runs"]
        if r["variant"] == "fused"
        and r["method"] == "cad-compiled"
        and r["threads"] == 4
        and r["steps"] == 50000
    ]
    if sha256(args.trajectory) != record["response_sha256"] or record["scene_sha256"] != cfg["scene_sha256"]:
        raise ValueError("unexpected trajectory or scene for new holdout")
    steps = [501, 4001, 14001, 24001, 34001, 47001]
    if args.stratified:
        rng = random.Random(20261130)
        steps = [rng.randint(1 + i * 50000 // 6, (i + 1) * 50000 // 6) for i in range(6)]
    with args.trajectory.open(newline="") as stream:
        records = {i: row for i, row in enumerate(csv.DictReader(stream)) if i in steps}
    for stage in cfg["stages"]:
        if set(steps).intersection(stage["steps"]):
            raise ValueError("new holdout overlaps original audit")
        axes = [stage["poses"][0][3:6], stage["poses"][0][10:13]]
        poses = []
        for step in steps:
            r = records[step]
            if abs(float(r["time_s"]) - step * cfg["dt_s"]) > 1e-9:
                raise ValueError("unexpected trajectory time")
            pose = []
            for side in range(2):
                body = 2 * (stage["stage"] - 1) + side
                pose.extend(float(r[f"b{body}_{d}_m"]) for d in "xyz")
                pose.extend(axes[side])
                pose.append(float(r[f"b{body}_angle_rad"]))
            poses.append(pose)
        stage.update(steps=steps, poses=poses, held_out_steps=steps)
    cfg["trajectory_sha256"] = record["response_sha256"]
    args.assets.mkdir(parents=True, exist_ok=True)
    (args.assets / "poses.json").write_text(json.dumps(cfg, indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("prepare")
    p.add_argument("source", type=Path)
    p.add_argument("assets", type=Path)
    p.add_argument("n", type=int)
    p.set_defaults(action=prepare)
    p = sub.add_parser("holdout")
    p.add_argument("trajectory", type=Path)
    p.add_argument("assets", type=Path)
    p.add_argument(
        "--stratified", action="store_true", help="Select a seeded step in each sixth of the trace"
    )
    p.set_defaults(action=holdout)
    p = sub.add_parser("replay")
    p.add_argument("exe", type=Path)
    p.add_argument("assets", type=Path)
    p.add_argument("order", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--audit", type=Path, default=AUDIT)
    p.set_defaults(action=replay)
    args = parser.parse_args()
    args.action(args)
