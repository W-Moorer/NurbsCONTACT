"""Independent six-DOF reference for two trimmed paraboloidal support pads."""

import argparse
import json
import platform
import subprocess
from pathlib import Path
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation

MASS = 20.0
INERTIA = np.array([0.051, 0.068, 0.089])
K = 140000.0
T = 0.02
PADS = [
    ([0, 0, -0.0545], 40, [[-0.004, -0.004], [0.004, -0.004], [0.004, 0.004], [-0.004, 0.004]]),
    (
        [0.035, 0.001, -0.05245],
        48,
        [[-0.003, -0.0035], [0.0038, -0.0035], [0.0038, 0.001], [0.001, 0.0035], [-0.003, 0.0035]],
    ),
]
PADS = [(np.array(c), a, np.array(u), np.roll(u, -1, axis=0) - u) for c, a, u in PADS]


def minimum(n, info):
    center, curvature, vertices, directions = info
    # Minimize the directional height on every edge and in the interior.
    a = n[2] * curvature
    candidates = vertices
    if a > 0:
        station = -n[:2] / (2 * a)
        fractions = ((station - vertices) * directions).sum(axis=1) / (directions**2).sum(axis=1)
        candidates = vertices + np.clip(fractions, 0, 1)[:, None] * directions
        vectors = station - vertices
        if np.all(directions[:, 0] * vectors[:, 1] - directions[:, 1] * vectors[:, 0] >= 0):
            candidates = np.vstack((candidates, station))
    xyz = center + np.column_stack((candidates, curvature * (candidates**2).sum(axis=1)))
    return xyz[np.argmin(xyz @ n)]


def mechanics(x):
    rotation = Rotation.from_quat(x[3:7]).as_matrix()
    arms = np.array([rotation @ minimum(rotation[2], p) for p in PADS])
    gap = x[2] + arms[:, 2]
    normal = K * np.maximum(-gap, 0)
    force = np.array([0, 0, normal.sum()])
    moment = np.array([arms[:, 1] @ normal, -arms[:, 0] @ normal, 0])
    floor = -moment - np.cross(x[:3], force)
    return rotation, gap, normal, force, moment, floor


def derivative(t, x):
    rotation, _, _, force, moment, floor = mechanics(x)
    omega = x[10:13]
    q = x[3:6]
    w = x[6]
    rate = 0.5 * np.r_[w * omega + np.cross(q, omega), -q @ omega]
    acceleration = (rotation.T @ moment - np.cross(omega, INERTIA * omega)) / INERTIA
    return np.r_[x[7:10], rate, (force + [0.71, -0.43, -9.81 * MASS]) / MASS, acceleration, moment, floor]


def integrate(dt, rtol):
    init = np.r_[
        [0.014, -0.008, 0.05225],
        Rotation.from_rotvec([-0.20, 0, 0]).as_quat(),
        [0.11, -0.08, 0],
        [20, 0.35, 2.2],
        np.zeros(6),
    ]

    def change(t, x):
        return mechanics(x)[1][1]

    s = solve_ivp(
        derivative,
        [0, T],
        init,
        method="DOP853",
        max_step=dt,
        rtol=rtol,
        atol=rtol * 1e-3,
        dense_output=True,
        events=change,
    )
    if not s.success:
        raise RuntimeError(s.message)
    return s


def reference(dt, rtol):
    s = integrate(dt, rtol)

    def peak(index):
        def component(t):
            state = mechanics(s.sol(t))
            if index == 0:
                return abs(state[4][1])
            if index == 1:
                return state[2][1]
            return state[1][0]

        # Bracket every sampled local extremum and retain the two time boundaries.
        grid = np.linspace(0, T, 129)
        y = np.array([component(t) for t in grid])
        best = max(y[0], y[-1])
        for i in range(1, len(y) - 1):
            if y[i] >= y[i - 1] and y[i] >= y[i + 1] and (y[i] > y[i - 1] or y[i] > y[i + 1]):
                opt = minimize_scalar(
                    lambda t: -component(t),
                    bounds=(grid[i - 1], grid[i + 1]),
                    method="bounded",
                    options={"xatol": 1e-13},
                )
                best = max(best, -opt.fun)
        return float(best)

    x = s.y[:, -1]
    return dict(
        events_s=s.t_events[0].tolist(),
        body_angular_impulse_Nms=x[13:16].tolist(),
        floor_angular_impulse_Nms=x[16:19].tolist(),
        terminal_com_m=x[:3].tolist(),
        terminal_xyzw=x[3:7].tolist(),
        peak_abs_My_Nm=peak(0),
        peak_secondary_N=peak(1),
        max_primary_gap_m=peak(2),
    )


def errors(run, ref):
    t = np.array(run["events_s"])
    q = run["terminal_q"]
    quat = Rotation.from_quat([*q[4:7], q[3]])
    return dict(
        event_time_s=(
            float(max(abs(t - ref["events_s"]))) if len(t) == len(ref["events_s"]) and len(t) else None
        ),
        peak_abs_My_Nm=abs(run["peak_abs_My_Nm"] - ref["peak_abs_My_Nm"]),
        signed_Jy_Nms=abs(run["body_angular_impulse_Nms"][1] - ref["body_angular_impulse_Nms"][1]),
        body_J_vector_Nms=float(
            np.linalg.norm(np.array(run["body_angular_impulse_Nms"]) - ref["body_angular_impulse_Nms"])
        ),
        floor_J_vector_Nms=float(
            np.linalg.norm(np.array(run["floor_angular_impulse_Nms"]) - ref["floor_angular_impulse_Nms"])
        ),
        terminal_COM_m=float(np.linalg.norm(np.array(q[:3]) - ref["terminal_com_m"])),
        terminal_attitude_rad=float((quat.inv() * Rotation.from_quat(ref["terminal_xyzw"])).magnitude()),
    )


def check_study(result):
    ref, coarse = result["reference"], result["reference_coarser"]
    for r in (ref, coarse):
        if len(r["events_s"]) != 2 or r["max_primary_gap_m"] >= 0:
            raise RuntimeError("the reference lost the persistent or the secondary support")
    for key, threshold in [
        ("events_s", 1e-9),
        ("body_angular_impulse_Nms", 1e-8),
        ("floor_angular_impulse_Nms", 1e-8),
        ("peak_abs_My_Nm", 1e-6),
    ]:
        if np.max(np.abs(np.asarray(ref[key]) - coarse[key])) > threshold:
            raise RuntimeError(f"reference refinement failed for {key}")
    endpoint, event = result["endpoints"], result["event"]
    if (
        endpoint["events_s"]
        or endpoint["peak_secondary_N"] != 0
        or endpoint["body_angular_impulse_Nms"][1] <= 0
    ):
        raise RuntimeError("the coarse control no longer reproduces the hidden support")
    if (
        event["hidden_trials"] < 1
        or event["errors"]["event_time_s"] is None
        or event["errors"]["event_time_s"] > 2e-6
        or event["errors"]["signed_Jy_Nms"] > 1e-5
        or event["errors"]["terminal_COM_m"] > 5e-6
        or abs(event["peak_secondary_N"] - ref["peak_secondary_N"]) > 0.01
    ):
        raise RuntimeError("the event method lost the reference load or trajectory")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    refined = reference(0.00005, 2e-11)
    coarser = reference(0.0001, 1e-10)
    result = dict(
        platform=platform.platform(),
        processor=platform.processor(),
        scipy=scipy.__version__,
        numpy=np.__version__,
        reference=refined,
        reference_coarser=coarser,
    )
    if args.reference_only:
        print(json.dumps(result, indent=2))
        return
    cases = [
        (1, "endpoint", "endpoints", 0.00025),
        (1, "event", "event", 0.00025),
        (1, "event", "event_fine", 0.0000625),
        (80, "endpoint", "uniform", 0.00025),
        (320, "endpoint", "uniform_fine", 0.0000625),
    ]
    all_runs = {tag: [] for _, _, tag, _ in cases}
    for repeat in range(len(cases)):
        for steps, policy, tag, active in cases[repeat:] + cases[:repeat]:
            all_runs[tag].append(
                json.loads(subprocess.check_output([args.exe, str(steps), policy, "0.000001", str(active)]))
            )
    for tag, runs in all_runs.items():
        result[tag] = dict(runs[0], timings_s=[r["seconds"] for r in runs], errors=errors(runs[0], refined))
    check_study(result)
    (args.out / "free-rigid.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
