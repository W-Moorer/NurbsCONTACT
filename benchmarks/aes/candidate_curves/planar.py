"""Run native/contact/reference trajectories and audit external engine outputs on the same physical grid."""

import argparse
import hashlib
import json
import subprocess
from math import cos, hypot, pi, sin
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from common import write_case


def reference(s, times, half):
    bodies = s["bodies"]
    n = len(bodies)
    masses = [b["inertia"] if b["joint"] == "hinge" else b["mass"] for b in bodies]

    def evaluate(t, state):
        q, v = state[:n], state[n:]
        effort = [
            b["bias"]
            - b["spring"] * (u - b["rest"])
            - b["damping"] * velocity
            + (b["amplitude"] * sin(pi * t / b["pulse_s"]) ** 2 if t < b["pulse_s"] else 0.0)
            for b, u, velocity in zip(bodies, q, v)
        ]
        sites = []
        for f in s["features"]:
            u, w = f["centre"]
            dx = dz = 0.0
            i = f["body"]
            if i >= 0:
                b = bodies[i]
                if b["joint"] == "hinge":
                    c, ss = cos(q[i]), sin(q[i])
                    u, w = c * u + ss * w, -ss * u + c * w
                    dx, dz = w, -u
                else:
                    dx, dz = b["axis"]
                    u += dx * q[i]
                    w += dz * q[i]
                u += b["anchor"][0]
                w += b["anchor"][1]
            sites.append((u, w, dx, dz))
        forces = []
        for a, b in s["pairs"]:
            fa, fb = s["features"][a], s["features"][b]
            ax, az, adu, adw = sites[a]
            bx, bz, bdu, bdw = sites[b]
            if fa["kind"] == "plane":
                if fa["body"] >= 0 and bodies[fa["body"]]["joint"] == "hinge":
                    raise ValueError("reference requires a fixed face normal")
                nx, nz = fa["normal"]
                gap = nx * (bx - ax) + nz * (bz - az) - fb["radius"]
            else:
                length = hypot(bx - ax, bz - az)
                nx, nz = (bx - ax) / length, (bz - az) / length
                gap = length - fa["radius"] - fb["radius"]
            load = s["k"] * max(-gap, 0.0)
            forces.append(load)
            if fa["body"] >= 0:
                effort[fa["body"]] -= load * (nx * adu + nz * adw)
            if fb["body"] >= 0:
                effort[fb["body"]] += load * (nx * bdu + nz * bdw)
        return effort, forces

    def rhs(t, y):
        effort, _ = evaluate(t, y)
        return [*y[n:], *(value / m for value, m in zip(effort, masses))]

    initial = [b["q0"] for b in bodies] + [b["v0"] for b in bodies]
    sol = solve_ivp(
        rhs,
        (0.0, s["duration"]),
        initial,
        method="DOP853",
        rtol=1e-11 if half else 1e-9,
        atol=1e-13 if half else 1e-11,
        max_step=0.00025 if half else 0.0005,
        t_eval=times,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    f = [evaluate(t, y)[1][s["watch"]] for t, y in zip(times, sol.y.T)]
    return np.column_stack((times, f, sol.y[:n].T))


def serialise(s, step, path):
    row = lambda values: " ".join(map(str, values))
    lines = [
        row(
            [
                len(s["bodies"]),
                len(s["features"]),
                len(s["pairs"]),
                s["watch"],
                s["duration"],
                step,
                s["output_dt"],
                s["k"],
            ]
        )
    ]
    for b in s["bodies"]:
        lines.append(
            row(
                [
                    b["joint"],
                    *b["anchor"],
                    *b["axis"],
                    *(
                        b[k]
                        for k in [
                            "mass",
                            "inertia",
                            "spring",
                            "damping",
                            "q0",
                            "v0",
                            "rest",
                            "bias",
                            "amplitude",
                            "pulse_s",
                        ]
                    ),
                ]
            )
        )
    for f in s["features"]:
        lines.append(row([f["kind"], f["body"], *f["centre"], f["radius"], *f["normal"]]))
    lines.extend(row(pair) for pair in s["pairs"])
    path.write_text("\n".join(lines) + "\n")


def collect(s, exe, work, out):
    count = round(s["duration"] / s["output_dt"]) + 1
    t = np.linspace(0.0, s["duration"], count)
    key = s["id"]
    ref = reference(s, t, True)
    rc = reference(s, t, False)
    if max(ref[:, 1]) <= 0.1:
        raise ValueError(f"{key} has no material contact response")
    if ref[0, 1] > 1e-6 or ref[-1, 1] > 1e-6:
        raise ValueError(
            f"{key}: output window must include approach and final release of the measured pair"
        )
    names = {"native": "NurbsCONTACT HHT", "drake": "Drake point contact", "mujoco": "MuJoCo matched law"}
    curves = {}
    detail = {}
    states = {"reference_q": ref[:, 2:], "time_s": t}
    for method, label in names.items():
        if method != "native":
            expected = hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()
            if (work / "external" / f"{key}-{method}.sha256").read_text().strip() != expected:
                raise ValueError(f"{key}: {method} recorded a different configuration")
        traces = []
        for level, mul in [("base", 1), ("fine", 0.5)]:
            if method == "native":
                path = work / f"{key}-{method}-{level}.csv"
                spec = work / f"{key}-{level}.txt"
                serialise(s, s["dt"] * mul, spec)
                subprocess.run([exe, spec, path], check=True)
                arr = np.loadtxt(path, delimiter=",", skiprows=1)
            else:
                arr = np.loadtxt(work / "external" / f"{key}-{method}-{level}.csv", delimiter=",")
            if arr.shape != ref.shape or not np.isfinite(arr).all() or max(abs(arr[:, 0] - t)) > 1e-9:
                raise ValueError(f"{key}/{method}: inconsistent grid, body count or nonfinite value")
            traces.append(arr)
        coarse, fine = traces
        curves[label] = fine[:, 1]
        states[method + "_q"] = fine[:, 2:]
        detail[method] = dict(
            refinement_max_N=float(max(abs(coarse[:, 1] - fine[:, 1]))),
            fine_reference_max_q_error_by_joint=np.max(abs(fine[:, 2:] - ref[:, 2:]), axis=0).tolist(),
            fine_peak_N=float(max(fine[:, 1])),
            fine_impulse_Ns=float(np.trapezoid(fine[:, 1], t)),
        )
    i = int(np.argmax(ref[:, 1]))
    active = ref[:, 1] > 1.0e-6
    peaks = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    if max(abs(ref[:, 1] - rc[:, 1])) > max(2e-4, 0.0001 * max(ref[:, 1])):
        raise ValueError(f"{key}: independent reference changed materially")
    geometry_dir = out / "poses"
    geometry_dir.mkdir(exist_ok=True)
    np.savez_compressed(geometry_dir / (key + ".npz"), **states)
    refdata = dict(
        peak_N=float(ref[i, 1]),
        peak_time_s=float(t[i]),
        impulse_Ns=float(np.trapezoid(ref[:, 1], t)),
        loaded_windows=int(len(peaks)),
        ref_refinement_max_N=float(max(abs(ref[:, 1] - rc[:, 1]))),
        snapshots=dict(
            initial=ref[0, 2:].tolist(), peak=ref[i, 2:].tolist(), terminal=ref[-1, 2:].tolist()
        ),
    )
    summary = dict(
        model=s["key"],
        time_step_displayed_s=s["dt"] / 2,
        sample_grid_s=s["output_dt"],
        reference=refdata,
        engines=detail,
        versions={
            m: (work / "external" / (m + "-version.txt")).read_text().strip() for m in ["drake", "mujoco"]
        },
    )
    # Commercial comparisons, when independently available, are included only on an identical grid.
    sources = [
        "results/aes/candidate-curves/mechanisms.json",
        "benchmarks/aes/candidate_curves/mechanisms.cpp",
        "benchmarks/aes/candidate_curves/external.py",
        "benchmarks/aes/candidate_curves/planar.py",
    ]
    recorded = out / "commercial" / f"{key}.csv"
    if recorded.exists():
        external = np.genfromtxt(recorded, delimiter=",", names=True)
        if len(external) != len(t) or max(abs(external["time_s"] - t)) > 1e-9:
            raise ValueError("commercial time grid mismatch")
        manifest = recorded.with_suffix(".json")
        commercial = json.loads(manifest.read_text(encoding="utf-8"))
        curves["RecurDyn native"] = external[commercial["measured"]]
        summary["commercial"] = commercial
        sources.extend(["results/aes/candidate-curves/commercial/" + p.name for p in (recorded, manifest)])
    body_text = ", ".join(f"{b['name']} {b['v0']:g}" for b in s["bodies"])
    config = (
        f"{s['description']} {s['title']}. Initial joint speeds ({body_text}) in rad/s for hinges and m/s for slides. "
        f"Normal stiffness {s['k']:g} N/m. All joints and drive values are specified in mechanisms.json."
    )
    note = (
        "Drake uses its native point-contact solver. MuJoCo advances its own joints and uses its signed-distance "
        "queries with a linear spring applied at the witnesses. NurbsCONTACT uses the analytic plane/spherical "
        "region query and its regional force assembly. Springs are frictionless; gravity is disabled."
    )
    write_case(
        out,
        key,
        s["title"],
        s["family"],
        "dynamics",
        t,
        ref[:, 1],
        curves,
        x_label="Time (s)",
        y_label="Normal force (N)",
        reference_name="DOP853 reference",
        configuration=config,
        evidence="Independent generalized-coordinate equations with explicit gap gradients; two DOP853 tolerances and step caps. "
        "All three other engines are repeated at 125 and 62.5 microseconds. Curves use the finer step.",
        note=note,
        sources=sources,
        extra=summary,
    )
    print(
        key,
        f"peak {max(ref[:,1]):.3f} N",
        *[f"{m} {max(abs(curves[l]-ref[:,1])):.5g}" for m, l in names.items()],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe", type=Path)
    p.add_argument("spec", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ids", nargs="+")
    a = p.parse_args()
    a.work.mkdir(exist_ok=True, parents=True)
    for s in json.loads(a.spec.read_text()):
        if not a.ids or s["id"] in a.ids:
            collect(s, a.exe.resolve(), a.work, a.out)


if __name__ == "__main__":
    main()
