"""Closed-loop six-DOF equipment-base comparison, in SI units."""

import argparse
import csv
import json
import math
import platform
import subprocess
from pathlib import Path
from statistics import median

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation

MASS, K, DURATION, PULSE = 120.0, 1.8e6, 0.12, 0.045
INERTIA = np.array([3.204, 4.996, 6.4])
CASES = [
    ("nominal", 65e-6, 0.26, 1, "face"),
    ("tight", 25e-6, 0.26, 1, "face"),
    ("wide", 118e-6, 0.26, 1, "face"),
    ("near_threshold", 166.4e-6, 0.26, 1, "face"),
    ("clear", 210e-6, 0.26, 1, "face"),
    ("short_lever", 65e-6, 0.16, 1, "face"),
    ("opposite_side", 65e-6, 0.26, -1, "face"),
    ("edge", 65e-6, 0.26, 1, "edge"),
    ("vertex", 65e-6, 0.26, 1, "vertex"),
]
# Policy, macrostep count, active-stop step cap. Both representations share the event predicate.
MODES = {
    "coarse_uniform": ("uniform", 60, 0.00025),
    "event": ("event", 240, 0.000125),
    "matched_uniform": ("uniform", 960, 0.000125),
}
WIDTH = 4e-6
LIMITS = {
    "peak_stop_N": 1.0,
    "peak_abs_My_Nm": 0.5,
    "peak_tilt_rad": 5e-6,
    "terminal_tilt_pose_rad": 5e-6,
    "stop_impulse_Ns": 0.003,
    "body_impulse_Nms": 0.025,
    "floor_impulse_Nms": 0.025,
    "event_time_s": 0.0001,
}


def geometry(case):
    _, gap, arm, side, shape = case
    gravity = MASS * 9.81
    rear = gravity * 0.18 / (0.18 + 0.135) / 2
    base = np.array(
        [
            [-0.205, -0.135, -0.18 - rear / K],
            [0.205, -0.135, -0.18 - rear / K],
            [0.0, 0.18, -0.18 - (gravity - 2 * rear) / K],
            [side * arm, 0.12, -0.18 + gap],
        ]
    )
    lo = np.full((4, 2), -0.006)
    if shape in {"edge", "vertex"}:
        lo[3, 0] = 0.0007
    if shape == "vertex":
        lo[3, 1] = 0.0006
    base[:, 2] -= 30 * (np.maximum(lo, 0.0) ** 2).sum(axis=1)
    return base, lo


class Model:
    def __init__(self, case):
        self.base, self.lo = geometry(case)

    def loads(self, x):
        r = Rotation.from_quat(x[3:7]).as_matrix()
        n = r[2]
        if n[2] <= 0:
            raise RuntimeError("The reference assumes an upward-facing convex directional height")
        station = -n[:2] / (60 * n[2])
        # Exact Euclidean projection onto the chamfered box. The chamfer joins
        # (.006,.003) and (.003,.006), and the lower trim lies below both ends.
        uv = np.clip(station, self.lo, 0.006)
        cut = uv.sum(axis=1) > 0.009
        if cut.any():
            xproj = np.clip((station[0] - station[1] + 0.009) / 2, 0.003, 0.006)
            uv[cut] = (xproj, 0.009 - xproj)
        arms = self.base.copy()
        arms[:, :2] += uv
        arms[:, 2] += 30 * (uv * uv).sum(axis=1)
        world = arms @ r.T
        gap = x[2] + world[:, 2]
        normal = K * np.maximum(-gap, 0.0)
        total = normal.sum()
        moment = np.array([world[:, 1] @ normal, -world[:, 0] @ normal, 0.0])
        floor = -moment + np.array([-x[1] * total, x[0] * total, 0])
        return r, gap, normal, total, moment, floor

    def derivative(self, t, x):
        r, _, normal, total, moment, floor = self.loads(x)
        pulse = math.sin(math.pi * t / PULSE) ** 2 if t < PULSE else 0.0
        u, v, w = x[10:13]
        qx, qy, qz, qr = x[3:7]
        rate = 0.5 * np.array(
            [
                qr * u + qy * w - qz * v,
                qr * v + qz * u - qx * w,
                qr * w + qx * v - qy * u,
                -qx * u - qy * v - qz * w,
            ]
        )
        torque = r.T @ (moment + np.array([9, 65, 2]) * pulse)
        gyro = np.array(
            [
                (INERTIA[2] - INERTIA[1]) * v * w,
                (INERTIA[0] - INERTIA[2]) * u * w,
                (INERTIA[1] - INERTIA[0]) * u * v,
            ]
        )
        return np.r_[
            x[7:10],
            rate,
            [17 * pulse / MASS, -11 * pulse / MASS, total / MASS - 9.81],
            (torque - gyro) / INERTIA,
            moment,
            floor,
            normal[3],
        ]

    def observations(self, x):
        r, gap, n, total, moment, _ = self.loads(x)
        return np.r_[
            gap[3], n, total, math.asin(-r[2, 0]), math.atan2(math.hypot(*r[2, :2]), r[2, 2]), moment[1]
        ]


def run_reference(case, step, rtol, output=None):
    model = Model(case)
    x0 = np.r_[[0, 0, 0.18], [0, 0, 0, 1], np.zeros(13)]

    def switch(t, x):
        return model.loads(x)[1][3]

    s = solve_ivp(
        model.derivative,
        (0, DURATION),
        x0,
        method="DOP853",
        max_step=step,
        rtol=rtol,
        atol=rtol * 1e-3,
        dense_output=True,
        events=switch,
    )
    if not s.success:
        raise RuntimeError(s.message)
    times = np.linspace(0, DURATION, 481)
    obs = np.array([model.observations(x) for x in s.sol(times).T])

    def peak(index, absolute=False, sign=1):
        vals = sign * (np.abs(obs[:, index]) if absolute else obs[:, index])
        best = max(vals[0], vals[-1])
        for i in (
            np.flatnonzero(
                (vals[1:-1] >= vals[:-2])
                & (vals[1:-1] >= vals[2:])
                & ((vals[1:-1] > vals[:-2]) | (vals[1:-1] > vals[2:]))
            )
            + 1
        ):

            def neg(t):
                y = model.observations(s.sol(t))[index]
                return -sign * (abs(y) if absolute else y)

            best = max(
                best,
                -minimize_scalar(
                    neg, bounds=(times[i - 1], times[i + 1]), method="bounded", options={"xatol": 1e-13}
                ).fun,
            )
        return float(best * sign)

    if output:
        with output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                "time_s,stop_gap_m,foot_A_N,foot_B_N,foot_C_N,stop_N,total_N,pitch_rad,tilt_rad,body_My_Nm".split(
                    ","
                )
            )
            writer.writerows(np.column_stack((times, obs)))
    x = s.y[:, -1]
    return dict(
        events_s=s.t_events[0].tolist(),
        peak_stop_N=peak(4),
        min_primary_N=min(peak(i, sign=-1) for i in (1, 2, 3)),
        peak_abs_My_Nm=peak(8, True),
        peak_tilt_rad=peak(7),
        body_impulse_Nms=x[13:16].tolist(),
        floor_impulse_Nms=x[16:19].tolist(),
        stop_impulse_Ns=x[19],
        terminal_q=[*x[:3], x[6], *x[3:6]],
        nfev=s.nfev,
    )


def errors(run, ref):
    t = np.array(run["events_s"])
    other = np.array(ref["events_s"])

    def quat(row):
        q = row["terminal_q"]
        return Rotation.from_quat([*q[4:], q[3]])

    return dict(
        peak_stop_N=abs(run["peak_stop_N"] - ref["peak_stop_N"]),
        peak_abs_My_Nm=abs(run["peak_abs_My_Nm"] - ref["peak_abs_My_Nm"]),
        peak_tilt_rad=abs(run["peak_tilt_rad"] - ref["peak_tilt_rad"]),
        stop_impulse_Ns=abs(run["stop_impulse_Ns"] - ref["stop_impulse_Ns"]),
        body_impulse_Nms=np.linalg.norm(np.array(run["body_impulse_Nms"]) - ref["body_impulse_Nms"]),
        floor_impulse_Nms=np.linalg.norm(np.array(run["floor_impulse_Nms"]) - ref["floor_impulse_Nms"]),
        terminal_tilt_pose_rad=(quat(run).inv() * quat(ref)).magnitude(),
        terminal_com_m=np.linalg.norm(np.array(run["terminal_q"][:3]) - ref["terminal_q"][:3]),
        event_count_matches=len(t) == len(other),
        event_time_s=float(np.max(abs(t - other))) if len(t) == len(other) and len(t) else None,
    )


def meets_tolerances(error):
    return bool(
        error["event_count_matches"]
        and all(error[key] is None or error[key] <= bound for key, bound in LIMITS.items())
    )


def summarize_timing(record):
    record["setup_s"] = median(record["raw_setup_s"])
    record["online_s"] = median(record["raw_online_s"])
    record["one_trajectory_s"] = median(
        [a + b for a, b in zip(record["raw_setup_s"], record["raw_online_s"])]
    )


def refine_grazing_control(data, executable):
    row = data["cases"]["near_threshold"]
    runs = {}
    for repeat in range(data["timing_repeats"]):
        for rep in (("cad", "p2") if repeat % 2 == 0 else ("p2", "cad")):
            command = [
                executable,
                rep,
                "event",
                str(row["clearance_m"]),
                str(row["arm_m"]),
                str(row["side"]),
                row["trim"],
                "480",
                "0.000125",
                str(WIDTH),
            ]
            run = json.loads(subprocess.check_output(command))
            record = runs.setdefault(rep, dict(run, raw_setup_s=[], raw_online_s=[]))
            record["raw_setup_s"].append(run["setup_s"])
            record["raw_online_s"].append(run["online_s"])
    for r in runs.values():
        summarize_timing(r)
        r["errors"] = errors(r, row["reference"])
        r["meets_common_tolerances"] = meets_tolerances(r["errors"])
        if not r["meets_common_tolerances"]:
            raise RuntimeError("the grazing refinement did not recover the physical tolerance")
    data["grazing_refinement"] = {
        "case": "near_threshold",
        "macrostep_s": 0.00025,
        "active_cap_s": 0.000125,
        "event_width_s": WIDTH,
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.repeats < 1:
        raise ValueError("repeats must be positive")
    data = {
        "mass_kg": MASS,
        "inertia_kgm2": INERTIA.tolist(),
        "stiffness_N_m": K,
        "floor": "world z=0",
        "duration_s": DURATION,
        "torque_pulse_Nm": [9, 65, 2],
        "force_pulse_N": [17, -11, 0],
        "pulse_duration_s": PULSE,
        "envelope_m": [0.64, 0.48, 0.30],
        "initial_COM_m": [0, 0, 0.18],
        "foot_xy_m": [[-0.205, -0.135], [0.205, -0.135], [0, 0.18]],
        "stop_y_m": 0.12,
        "curvature_per_m": 30,
        "policy": MODES,
        "event_width_s": WIDTH,
        "timing_repeats": args.repeats,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "comparison_tolerances": LIMITS,
        "geometry_audit": json.loads(subprocess.check_output([args.exe, "--geometry-audit"])),
        "cases": {},
    }

    def command(case, rep, tag):
        _, gap, arm, side, shape = case
        policy, steps, active = MODES[tag]
        return [
            args.exe,
            rep,
            policy,
            str(gap),
            str(arm),
            str(side),
            shape,
            str(steps),
            str(active),
            str(WIDTH),
        ]

    for case in CASES:
        name, gap, arm, side, shape = case
        row = dict(clearance_m=gap, arm_m=arm, side=side, trim=shape, runs={})
        modes = [(rep, tag) for tag in MODES for rep in ("cad", "p2")]
        for repeat in range(args.repeats):
            order = modes[repeat % len(modes) :] + modes[: repeat % len(modes)]
            if repeat % 2:
                order = order[::-1]
            for rep, tag in order:
                run = json.loads(subprocess.check_output(command(case, rep, tag)))
                key = f"{rep}_{tag}"
                record = row["runs"].setdefault(key, dict(run, raw_setup_s=[], raw_online_s=[]))
                record["raw_setup_s"].append(run["setup_s"])
                record["raw_online_s"].append(run["online_s"])
        for record in row["runs"].values():
            summarize_timing(record)
        data["cases"][name] = row
        print(name, row["runs"]["cad_event"]["peak_stop_N"], row["runs"]["cad_event"]["events_s"], flush=True)
    for case in CASES:
        name = case[0]
        row = data["cases"][name]
        coarse = run_reference(case, 0.0010, 2e-9)
        ref = run_reference(case, 0.0005, 1e-11, args.out / "trace.csv" if name == "nominal" else None)
        row["reference"] = ref
        row["reference_coarser"] = coarse
        row["reference_refinement"] = errors(coarse, ref)
        for r in row["runs"].values():
            r["errors"] = errors(r, ref)
            r["meets_common_tolerances"] = meets_tolerances(r["errors"])
        for tag in MODES:
            row.setdefault("representation_difference", {})[tag] = errors(
                row["runs"]["p2_" + tag], row["runs"]["cad_" + tag]
            )
        if name == "nominal":
            for rep in ("cad", "p2"):
                subprocess.check_output(command(case, rep, "event") + [args.out / f"trace-{rep}.csv"])
        print("reference", name, ref["peak_stop_N"], ref["peak_tilt_rad"], flush=True)
    for name, row in data["cases"].items():
        delta = row["reference_refinement"]
        if (
            row["reference"]["min_primary_N"] < 20
            or not delta["event_count_matches"]
            or (delta["event_time_s"] or 0) > 1e-6
            or delta["peak_stop_N"] > 1e-4
            or delta["peak_tilt_rad"] > 1e-10
            or delta["body_impulse_Nms"] > 1e-5
        ):
            raise RuntimeError(f"reference refinement or primary force check failed, {name}: {delta}")
        for tag, diff in row["representation_difference"].items():
            if (
                not diff["event_count_matches"]
                or (diff["event_time_s"] or 0) > 1e-8
                or diff["peak_stop_N"] > 1e-5
                or diff["body_impulse_Nms"] > 1e-7
                or diff["peak_tilt_rad"] > 1e-10
            ):
                raise RuntimeError(f"curved-triangle agreement failed, {name}/{tag}: {diff}")
        for rep in ("cad", "p2"):
            r = row["runs"][rep + "_event"]
            candidates = r["terminal_candidates"]
            want = ("face", "edge", "vertex").index(row["trim"])
            if any(h - l > WIDTH or pad != 3 or feature != want for l, h, pad, feature in candidates):
                raise RuntimeError(f"terminal width, foot identity or physical incidence failed, {name}")
            if any(not any(l <= event <= h for l, h, _, _ in candidates) for event in r["events_s"]):
                raise RuntimeError(f"an interpolated crossing lies outside every terminal enclosure, {name}")
    refine_grazing_control(data, args.exe)
    (args.out / "results.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
