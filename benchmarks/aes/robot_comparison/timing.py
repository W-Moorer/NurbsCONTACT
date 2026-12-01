"""Measure a complete fresh-process workflow, in round-robin order across engines.

The JSON specification contains case, duration_s, output_dt_s, repeats and runs.
Each run supplies name, argv, evidence, trace, phases and a description of threads.
Paths and arguments may use {run}, replaced by the current repetition's directory.
Only completed, validated trajectories contribute to the efficiency comparison.
"""
import argparse
from contextlib import contextmanager
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import socket
import statistics
import subprocess
import sys
import time


from execution_site import require_site

ROOT = Path(__file__).resolve().parents[3]
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hardware():
    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                           r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    import psutil
    return dict(cpu=cpu, host=socket.gethostname(), os=platform.platform(),
                physical_cores=psutil.cpu_count(logical=False), logical_cores=os.cpu_count(),
                installed_ram_bytes=psutil.virtual_memory().total)


def read_grid(path, duration, output_dt, column, time_column):
    rows_expected = round(duration / output_dt) + 1
    if not math.isclose((rows_expected - 1) * output_dt, duration, abs_tol=1e-10, rel_tol=0):
        raise ValueError("duration and reporting period must be commensurate")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        count = 0
        for index, row in enumerate(reader):
            if not math.isclose(float(row[time_column]), index * output_dt, rel_tol=0, abs_tol=1e-9):
                raise ValueError(f"invalid time at row {index + 2} of {path}")
            if not math.isfinite(float(row[column])):
                raise ValueError(f"invalid {column} at row {index + 2} of {path}")
            count += 1
    if count != rows_expected:
        raise ValueError(f"{path}: expected {rows_expected} frames, found {count}")
    return count


def measure(spec, engine, out, trial, threads):
    base = out / engine["name"] / str(trial)
    work = base
    protocol_hash = hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    attempt = 1
    while work.exists():
        accepted = work / "measurement.json"
        if accepted.is_file():
            old = json.loads(accepted.read_text())
            if old["protocol_sha256"] != protocol_hash or digest(ROOT / old["trace"]) != old["trace_sha256"]:
                raise ValueError(f"prior measurement no longer matches {accepted}")
            return old
        attempt += 1
        work = base.with_name(f"{trial}-attempt{attempt}")
    work.mkdir(parents=True, exist_ok=False)
    # Repository-relative paths work on the local workstation and server2.
    prefix = os.path.relpath(work, ROOT).replace("\\", "/")
    expand = lambda value: value.replace("{run}", prefix)
    command = [expand(arg) for arg in engine["argv"]]
    env = os.environ.copy()
    env.update({name: str(threads) for name in THREAD_VARS})
    start_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    with (work / "process.log").open("wb") as log:
        tic = time.perf_counter()
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        wall = time.perf_counter() - tic
    result.check_returncode()
    evidence_path = ROOT / expand(engine["evidence"])
    trace_path = ROOT / expand(engine["trace"])
    evidence = json.loads(evidence_path.read_text(encoding="utf-8-sig"))
    phases = {}
    for phase, field in engine["phases"].items():
        value = evidence
        for key in field.split("."):
            value = value[key]
        phases[phase] = float(value)
        if not math.isfinite(phases[phase]) or phases[phase] < 0:
            raise ValueError(f"Invalid phase {phase} from {evidence_path}")
    count = read_grid(trace_path, spec["duration_s"], spec["output_dt_s"],
                      engine["column"], engine.get("time_column", "time_s"))
    record = dict(engine=engine["name"], repetition=trial, start_utc=start_utc, argv=command,
                  process_wall_s=wall, **phases, samples=count,
                  protocol_sha256=protocol_hash, trace=trace_path.relative_to(ROOT).as_posix(),
                  input_hashes=spec["input_hashes"], trace_sha256=digest(trace_path),
                  engine_record_sha256=digest(evidence_path),
                  thread_settings=engine["thread_settings"], requested_threads=threads)
    (work / "measurement.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


@contextmanager
def exclusive_timing():
    lock = ROOT / "build/robot-comparison/timing.lck"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as stream:
        if stream.tell()==0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream,fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run(specfile, out):
    spec = json.loads(specfile.read_text(encoding="utf-8-sig"))
    from m06.timing_spec import engine_runs
    allowed = {entry["name"]: entry["argv"] for entry in engine_runs()}
    for item in spec["runs"]:
        require_site(item["name"])
        if item["argv"] != allowed.get(item["name"]):
            raise ValueError(f"Unregistered timing command for {item['name']}")
    if spec["threads"] != 1:
        raise ValueError("The comparison protocol requires one math-library thread.")
    for name, expected in spec["input_hashes"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"changed benchmark input: {name}")
    engines = spec["runs"]
    if spec["repeats"] < 1 or len({r["name"] for r in engines}) != len(engines):
        raise ValueError("invalid repetition count or duplicate engine")
    out.mkdir(parents=True, exist_ok=True)
    with exclusive_timing():
        records = []
        host = hardware()
        for rep in range(spec["repeats"]):
            offset = rep % len(engines)
            for engine in engines[offset:] + engines[:offset]:
                record = measure(spec, engine, out, rep + 1, spec["threads"])
                records.append(record)
                print(engine["name"], rep + 1, record["process_wall_s"], flush=True)
                totals = {}
                for name in {item["engine"] for item in records}:
                    values = [r["process_wall_s"] for r in records if r["engine"] == name]
                    totals[name] = dict(n=len(values), median_s=statistics.median(values),
                                        min_s=min(values), max_s=max(values))
                (out / "timing.json").write_text(json.dumps(dict(case=spec["case"], hardware=host,
                        physical_duration_s=spec["duration_s"], output_dt_s=spec["output_dt_s"],
                        scope=spec["scope"], measurements=records, process_wall=totals), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.spec, args.out.resolve())
