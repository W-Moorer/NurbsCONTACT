"""Reproduce the closed-loop ruled-profile event study and independent ODE reference."""

import argparse
import json
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import solve_ivp


UNIT = 2.0**-20
END = 0.054
TIME = np.linspace(0, END, 541)
COLUMNS = ["closure_m", "velocity_m_s", "moment_Nm", "left_force_N", "right_force_N"]


def reactions(q, secondary):
    """Independent direct spring arithmetic at symmetric overlap centroids."""
    primary = 1e6 * (q + 80 * UNIT) / (1 + int(secondary))
    extra = 0.5e6 * (q - 38 * UNIT) if secondary else 0.0
    right = 1e6 * (q + 70 * UNIT)
    moment = 0.53125 * (primary - right) + 0.46875 * extra
    return primary + extra, right, moment


def reference(max_step):
    trace = np.empty((len(TIME), len(COLUMNS)))
    event_times, extremes = [], []
    start, state, secondary = 0.0, np.array([0.0, 0.020, 0.0]), False
    while start < END:
        def derivatives(t, y):
            left, right, moment = reactions(y[0], secondary)
            return [y[1], (150 * UNIT * 1e6 - left - right) / 10, moment]

        def transition(t, y):
            return y[0] - 38 * UNIT

        transition.direction = -1 if secondary else 1
        transition.terminal = True

        def turnaround(t, y):
            return y[1]

        sol = solve_ivp(derivatives, (start, END), state, method="DOP853", events=[transition, turnaround],
                        max_step=max_step, rtol=1e-12, atol=[1e-16, 1e-15, 1e-15], dense_output=True)
        if not sol.success:
            raise RuntimeError(sol.message)
        stop = sol.t[-1]
        mask = (TIME >= start) & (TIME <= stop)
        q, v, _ = sol.sol(TIME[mask])
        left, right, moment = reactions(q, secondary)
        trace[mask] = np.column_stack([q, v, moment, left, right])
        critical = [start, stop, *sol.t_events[1]]
        extreme_q = sol.sol(critical)[0]
        extremes.extend(reactions(extreme_q, secondary)[2])
        state = sol.y[:, -1]
        if sol.t_events[0].size:
            event_times.append(stop)
            secondary = not secondary
        start = stop
    return dict(events_s=event_times, min_moment_Nm=min(extremes), max_moment_Nm=max(extremes),
                peak_abs_moment_Nm=max(abs(np.asarray(extremes))), angular_impulse_Nms=state[2]), trace


def read_case(exe, scratch, name, mode, macro, tol):
    summary = scratch / (name + ".json")
    trace = scratch / (name + ".csv")
    subprocess.run([exe, mode, str(macro), str(tol), summary, trace], check=True)
    data = json.loads(summary.read_text())
    samples = np.genfromtxt(trace, delimiter=",", names=True)
    if not np.allclose(samples["time_s"], TIME, rtol=0, atol=1e-16):
        raise ValueError("sample times differ")
    return data, np.column_stack([samples[c] for c in COLUMNS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/aes/contact-research/secondary-events"))
    args = parser.parse_args()
    exe = args.executable.resolve()
    subprocess.run([exe, "--self-test"], check=True)
    pulse = json.loads(subprocess.check_output([exe, "--pulse"], text=True))
    pulse["exact_peak_change_Nm"] = 30
    pulse["exact_impulse_change_Nms"] = -0.05995555555555556
    coarse_ref, coarse_trace = reference(0.00010)
    ref, ref_trace = reference(0.00005)
    samples = [ref_trace]
    names = ["reference"]
    study = {
        "platform": platform.platform(), "python": platform.python_version(), "scipy": scipy.__version__,
        "prescribed_pulse": pulse, "reference": ref,
        "reference_halved_step_differences": {
            "max_event_time_s": max(abs(np.array(ref["events_s"]) - coarse_ref["events_s"])),
            "max_closure_m": float(np.max(abs(ref_trace[:, 0] - coarse_trace[:, 0]))),
            "peak_Nm": abs(ref["peak_abs_moment_Nm"] - coarse_ref["peak_abs_moment_Nm"]),
            "impulse_Nms": abs(ref["angular_impulse_Nms"] - coarse_ref["angular_impulse_Nms"]),
        },
        "cases": {},
    }
    design = [("endpoint", "endpoint", .009, 1e-9), ("endpoint_fine", "endpoint", .00001, 1e-9)]
    for mode in ["cad", "p2"]:
        design.extend((f"{mode}_{label}", mode, step, tol) for label, step, tol in [
            ("loose", .009, 1e-5), ("mid", .009, 1e-7), ("tight", .009, 1e-9), ("half_step", .0045, 1e-9)])
    with tempfile.TemporaryDirectory() as scratch:
        for name, mode, macro, tol in design:
            data, trace = read_case(exe, Path(scratch), name, mode, macro, tol)
            events = [e["time_s"] for e in data["events"]]
            errors = np.max(np.abs(trace - ref_trace), axis=0)
            data["max_sample_errors"] = dict(zip(COLUMNS, errors))
            data["min_left_force_N"], data["min_right_force_N"] = trace[:, 3:].min(axis=0)
            data["peak_abs_error_Nm"] = abs(data["peak_abs_moment_Nm"] - ref["peak_abs_moment_Nm"])
            data["angular_impulse_error_Nms"] = abs(data["angular_impulse_Nms"] - ref["angular_impulse_Nms"])
            data["max_event_time_error_s"] = (float(np.max(abs(np.array(events) - ref["events_s"])))
                                              if len(events) == len(ref["events_s"]) else None)
            data["warm_median_s"] = float(np.median(data["warm_online_s"]))
            data["amortized_10_s"] = (data["prepare_s"] + data["online_s"] + sum(data["warm_online_s"])) / 10
            study["cases"][name] = data
            if name in ["endpoint", "endpoint_fine", "cad_tight", "p2_tight"]:
                names.append(name)
                samples.append(trace)
    for name in ["cad_tight", "p2_tight", "cad_half_step", "p2_half_step"]:
        row = study["cases"][name]
        if not (row["max_event_time_error_s"] is not None and row["max_event_time_error_s"] < 3e-8
                and row["max_sample_errors"]["closure_m"] < 1e-9 and row["angular_impulse_error_Nms"] < 1e-6
                and row["peak_abs_error_Nm"] < 1e-4 and min(row["min_left_force_N"], row["min_right_force_N"]) > 0):
            raise ValueError(f"closed-loop accuracy failed for {name}")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(study, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    header = ",".join(["time_s"] + [f"{name}_{column}" for name in names for column in COLUMNS])
    np.savetxt(args.output / "trajectory.csv", np.column_stack([TIME, *samples]), delimiter=",",
               header=header, comments="", fmt="%.12g")


if __name__ == "__main__":
    main()
