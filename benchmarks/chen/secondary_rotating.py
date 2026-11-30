"""Independent space/time refinement and matched Chen/source rotating-pad runs."""

import argparse
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar


PADS = [(-0.025, 0.10165), (0.010, 0.10027), (0.040, 0.10027)]
H, K, TRIM, HALF = 0.100, 60.0, 0.0388, 0.012
THETA0, THETA1 = -0.125, 0.125


def depth(theta, u, v, radius):
    return -H + u * np.sin(theta) - (-radius + K * (u * u + v * v)) * np.cos(theta)


def critical_angles():
    events = []
    for i, (y, r) in enumerate(PADS):

        def gap(theta):
            v = min(0.0, TRIM - y)
            return -minimize_scalar(
                lambda u: -depth(theta, u, v, r),
                bounds=(-HALF, HALF),
                method="bounded",
                options={"xatol": 1e-12},
            ).fun

        if gap(THETA0) > 0:
            assert i == 0 and gap(THETA1) > 0
            continue
        for a, b, on in [(THETA0, 0, True), (0, THETA1, False)]:
            events.append((brentq(gap, a, b, xtol=1e-14), i, on))
    return sorted(events)


def evaluator(order):
    xi, weights = np.polynomial.legendre.leggauss(order)

    def wrench(theta, active):
        c, s = np.cos(theta), np.sin(theta)
        out = np.zeros(5)
        for i in active:
            y, radius = PADS[i]
            u0 = s / (2 * K * c)
            # Direct 2D integration over the rotated patch, including its
            # projection Jacobian. No slice moments from the C++ implementation.
            rr = max(0, depth(theta, u0, 0, radius) / (K * c)) ** 0.5
            if rr == 0 or TRIM - y <= -rr:
                continue
            va, vb = -np.pi / 2, np.arcsin(min(1, (TRIM - y) / rr))
            phi = (va + vb) / 2 + (vb - va) / 2 * xi
            v = rr * np.sin(phi)[:, None]
            half_width = rr * np.cos(phi)[:, None]
            u = u0 + half_width * xi
            d = depth(theta, u, v, radius)
            x = u * c + (-radius + K * (u * u + v * v)) * s
            dvdu = weights[:, None] * weights[None, :] * half_width**2 * (c + 2 * K * u * s)
            dw = d * dvdu
            volume = dw.sum()
            if volume <= 0:
                continue
            xmean, vmean = (dw * x).sum() / volume, (dw * v).sum() / volume
            inverse = lambda z: z * c + (-radius + K * (z * z + vmean * vmean)) * s - xmean
            chord = max(0.0, depth(theta, brentq(inverse, -HALF, HALF, xtol=1e-15), vmean, radius))
            N = 100000 * chord / len(active)
            out += N * np.array([1, y + vmean, -xmean, -(y + vmean + 0.012), xmean - 0.008])
        return out

    return wrench


def reference(order, max_step):
    wrench = evaluator(order)
    events = critical_angles()
    states = {}
    for free, name in [(False, "driven"), (True, "closed_loop")]:
        active = {0}
        q = np.r_[THETA0, 25.0, np.zeros(5)]
        time = 0.0
        times, peaks = [], np.zeros(3)
        sampled_times, sampled_speeds = [0.0], [25.0]
        for target, i, enter in [*events, (THETA1, None, None)]:

            def rhs(t, state):
                f = wrench(state[0], active)
                return np.r_[state[1], f[2] / 0.002 if free else 0.0, f]

            def boundary(t, state):
                return state[0] - target

            boundary.terminal = True
            boundary.direction = 1

            def norms(theta):
                f = wrench(theta, active)
                return np.array([f[0], np.hypot(f[1], f[2]), np.hypot(f[3], f[4])])

            a = q[0]
            grid = np.linspace(a, target, 25)
            sampled = np.array([norms(t) for t in grid])
            peaks = np.maximum(peaks, sampled.max(axis=0))
            for j in range(3):
                for m in (
                    np.flatnonzero(
                        (sampled[1:-1, j] > sampled[:-2, j]) & (sampled[1:-1, j] >= sampled[2:, j])
                    )
                    + 1
                ):
                    opt = minimize_scalar(
                        lambda t: -norms(t)[j],
                        bounds=grid[[m - 1, m + 1]],
                        method="bounded",
                        options={"xatol": 1e-13},
                    )
                    peaks[j] = max(peaks[j], -opt.fun)
            sol = solve_ivp(
                rhs,
                (time, 0.02),
                q,
                events=boundary,
                method="DOP853",
                atol=1e-13,
                rtol=4e-12,
                max_step=max_step,
                dense_output=True,
            )
            if not sol.success or len(sol.t_events[0]) != 1:
                raise ValueError(sol.message)
            q, time = sol.y[:, -1], sol.t[-1]
            while len(sampled_times) <= 40:
                angle = THETA0 + (THETA1 - THETA0) * len(sampled_times) / 40
                if angle > target + 1e-13:
                    break
                when = (
                    brentq(lambda t: sol.sol(t)[0] - angle, sol.t[0], time)
                    if angle < target - 1e-13
                    else time
                )
                sampled_times.append(when)
                sampled_speeds.append(sol.sol(when)[1])
            if i is not None:
                times.append(time)
                if enter:
                    active.add(i)
                else:
                    active.remove(i)
        states[name] = dict(
            event_times_s=times,
            sampled_times_s=sampled_times,
            sampled_speeds_rad_s=sampled_speeds,
            final_time_s=time,
            final_speed_rad_s=q[1],
            peak_force_N=peaks[0],
            peak_rotor_moment_Nm=peaks[1],
            peak_base_moment_Nm=peaks[2],
            rotor_linear_impulse_Ns=q[2],
            rotor_angular_impulse_Nms=[q[3], q[4], 0.0],
            base_angular_impulse_Nms=[q[5], q[6], 0.0],
        )
    return {"events_rad": [e[0] for e in events], **states}


def errors(a, b):
    return {
        key: (
            float(np.max(np.abs(np.array(a[key]) - value))) if np.shape(a[key]) == np.shape(value) else None
        )
        for key, value in b.items()
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("executable", type=Path)
    ap.add_argument(
        "--output", type=Path, default=Path("results/aes/contact-research/rotating-events/chen.json")
    )
    args = ap.parse_args()
    refined = reference(24, 0.0001)
    coarse = reference(12, 0.0002)
    data = {
        "platform": platform.platform(),
        "scipy": scipy.__version__,
        "tdib_commit": "b70aa3e95ab4f75d2166df7e0cbe52b64515a3cb",
        "reference": refined,
        "geometry_m": {
            "pad_y_radius_pairs": PADS,
            "pad_uv_half_extent": HALF,
            "local_height": "-radius + curvature*(u*u+v*v)",
            "curvature_per_m": K,
            "fixed_plane_x": [-0.030, 0.030],
            "fixed_plane_y": [-0.050, TRIM],
            "rotor_pivot": [0, 0, H],
            "base_moment_origin": [0.008, -0.012, 0],
        },
        "mechanics": {
            "initial_angle_rad": THETA0,
            "final_angle_rad": THETA1,
            "initial_speed_rad_s": 25.0,
            "rotor_inertia_kg_m2": 0.002,
            "pair_shared_spring_N_per_m": 100000.0,
            "matched_angle_samples": 41,
        },
        "reference_refinement": {m: errors(coarse[m], refined[m]) for m in ["driven", "closed_loop"]},
        "runs": [],
    }
    for tol, steps, repeats in [(2e-5, 32, 1), (2e-7, 64, 3)]:
        methods = ["chen", "strata", "chen_local", "strata_local", "feature"]
        if steps == 64:
            methods.append("endpoint")
        for method in methods:
            raw = subprocess.check_output(
                [args.executable.resolve(), method, str(tol), str(steps), str(repeats)], text=True
            )
            row = json.loads(raw)
            row["max_event_angle_error_rad"] = (
                max(abs(np.array([e["angle_rad"] for e in row["events"]]) - refined["events_rad"]))
                if row["events"]
                else None
            )
            row["errors"] = {m: errors(row[m], refined[m]) for m in ["driven", "closed_loop"]}
            if method != "endpoint" and (
                [e["pad"] for e in row["events"]] != [1, 2, 2, 1] or row["max_event_angle_error_rad"] > tol
            ):
                raise ValueError("incorrect crossing sequence")
            if method.startswith("chen") and (row["official_calls"] == 0 or row["official_hits"] == 0):
                raise ValueError("no official patch proposals")
            data["runs"].append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
