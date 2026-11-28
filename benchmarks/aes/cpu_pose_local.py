"""Match pose-local and cached adaptive pressure integration on frozen reducer trajectories."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

from cpu_backend_run import digest
from cpu_boundary_replay import replay
from cpu_cad_pressure_report import wrench


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/aes/cpu-bezier"
STARTS = (3073, 21229, 36283)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(trajectory):
    reference = read(BASE / "standalone/simulation-timing/cpu-worker-scaling.json")
    record = next(
        r
        for r in reference["cpu_runs"]
        if r["variant"] == "fused"
        and r["method"] == "cad-compiled"
        and r["threads"] == 4
        and r["steps"] == 50000
    )
    if digest(trajectory) != record["response_sha256"]:
        raise ValueError("Wrong frozen response")
    steps = [s + i for s in STARTS for i in range(8)]
    with trajectory.open(newline="") as f:
        rows = {i: r for i, r in enumerate(csv.DictReader(f)) if i in steps}
    stages = []
    for stage in read(BASE / "boundary/poses.json")["stages"]:
        poses = []
        for n in steps:
            row = rows[n]
            if abs(float(row["time_s"]) - n * 0.0001) > 1e-10:
                raise ValueError("Wrong trajectory time")
            pose = []
            for side in range(2):
                body = 2 * (stage["stage"] - 1) + side
                pose.extend(float(row[f"b{body}_{axis}_m"]) for axis in "xyz")
                pose.extend(stage["poses"][0][7 * side + 3 : 7 * side + 6])
                pose.append(float(row[f"b{body}_angle_rad"]))
            poses.append(pose)
        stages.append(
            {
                **{k: stage[k] for k in ("stage", "parts", "stiffness_N_m", "limit_m")},
                "steps": steps,
                "poses": poses,
            }
        )
    return dict(
        trajectory_sha256=record["response_sha256"],
        scene_sha256=record["scene_sha256"],
        dt_s=0.0001,
        targets=[s + 4 for s in STARTS],
        stages=stages,
    )


def measure(exe, assets, stage, mode, reverse, reset):
    files = [assets / (name + ".ncpart") for name in stage["parts"]]
    stiff, limit = stage["stiffness_N_m"], stage["limit_m"]
    args = [exe, *files, str(limit), "--trim-boundary", mode, str(stiff), "1", "10", "0.5"]
    if reset:
        args.append("--reset-each")
    seq = list(zip(stage["steps"], stage["poses"], strict=True))
    if reverse:
        seq.reverse()
    payload = "".join(" ".join(format(v, ".17g") for v in pose) + "\n" for _, pose in seq)
    result = subprocess.run(
        args,
        input=payload,
        capture_output=True,
        text=True,
        timeout=1800,
        env={**os.environ, "OMP_NUM_THREADS": "4"},
    )
    if result.returncode:
        raise RuntimeError(result.stderr)
    rows = []
    for (step, pose), line in zip(seq, result.stdout.splitlines(), strict=True):
        r = json.loads(line)
        w = wrench(r["regions"], pose[7:10], pose[10:13], stiff, limit, True) if r["resolved"] else None
        if r["resolved"] and w is None:
            raise ValueError("Invalid pressure region")
        rows.append(
            dict(
                step=step,
                resolved=r["resolved"],
                wrench=None if w is None else w.tolist(),
                faces=r.get("group_faces"),
                **{
                    k: r[k]
                    for k in (
                        "query_s",
                        "broad_s",
                        "window_builds",
                        "window_reuses",
                        "rules",
                        "converged",
                        "search_s",
                        "group_s",
                        "area_s",
                    )
                },
            )
        )
    return dict(stage=stage["stage"], mode=mode, reverse=reverse, reset=reset, rows=rows)


def experiment(exe, assets, fixture, rounds):
    cases = read(fixture)
    expected = read(BASE / "boundary/probe-builds.json")["adaptive"]["assets"]
    if any(digest(assets / name) != value for name, value in expected.items()):
        raise ValueError("Wrong CAD assets")
    configs = [
        ("adaptive", False, False),
        ("pose-adaptive", False, False),
        ("pose-adaptive", False, True),
        ("pose-adaptive", True, False),
        ("adaptive", True, False),
    ]
    runs = []
    for j in range(rounds):
        for stage in cases["stages"]:
            order = configs if (j + stage["stage"]) % 2 else configs[::-1]
            for mode, reverse, reset in order:
                runs.append(dict(round=j + 1, **measure(exe, assets, stage, mode, reverse, reset)))
    return dict(
        executable_sha256=digest(exe), pose_sha256=digest(fixture), assets=expected, threads=4, runs=runs
    )


def small_motion(fixture):
    data = read(fixture)
    for stage in data["stages"]:
        ids, poses = [], []
        for i in (0, 8, 16):
            first, second = stage["poses"][i : i + 2]
            for j in range(7):
                ids.append(stage["steps"][i] * 32 + j)
                poses.append([a + (b - a) * j / 32 for a, b in zip(first, second, strict=True)])
        stage.update(steps=ids, poses=poses)
    data.update(
        targets=[],
        parameter="Each id is 32 times the parent step plus the substep; angles interpolate about the recorded fixed axes.",
    )
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("trajectory", type=Path)
    small = sub.add_parser("substeps")
    small.add_argument("fixture", type=Path)
    for command in ("measure", "reference"):
        parser = sub.add_parser(command)
        for name in ("exe", "assets", "fixture"):
            parser.add_argument(name, type=Path)
        if command == "measure":
            parser.add_argument("--rounds", default=2, type=int)
    for parser in sub.choices.values():
        parser.add_argument("out", type=Path)
    args = p.parse_args()
    if args.command == "prepare":
        output = prepare(args.trajectory)
    elif args.command == "substeps":
        output = small_motion(args.fixture)
    elif args.command == "reference":
        data = read(args.fixture)
        for stage in data["stages"]:
            poses = dict(zip(stage["steps"], stage["poses"], strict=True))
            stage.update(steps=data["targets"], poses=[poses[n] for n in data["targets"]])
        output = replay(data, args.exe.resolve(), args.assets, "step-refined")
        expected = read(BASE / "boundary/step-reference.json")
        if (output["assets"], output["executable_sha256"]) != (
            expected["assets"],
            expected["executable_sha256"],
        ):
            raise ValueError("Different original STEP assets or oracle")
    else:
        if args.rounds < 1:
            p.error("Use at least one paired round")
        output = experiment(args.exe.resolve(), args.assets, args.fixture, args.rounds)
    args.out.write_text(json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
