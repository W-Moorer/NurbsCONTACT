"""Run the six-DOF two-pad rocker, its DOP853 reference, MuJoCo and Drake."""

import argparse
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from supports import rotation_matrix, ROOT, HERE

if "--drake-worker" not in sys.argv:
    sys.path.insert(0, str(HERE.parent))
    import rotating_rigid_reference as ref
    from scipy.optimize import minimize_scalar

MASS, K, T = 20.0, 140000.0, 0.02
INERTIA = np.array([0.051, 0.068, 0.089])
COM0 = np.array([0.014, -0.008, 0.05225])
Q0 = np.array([math.cos(0.1), -math.sin(0.1), 0, 0])
V0 = np.array([0.11, -0.08, 0.0])
OMEGA0 = np.array([20.0, 0.35, 2.2])  # body coordinates
STEPS = (0.0001, 0.000025)
CENTERS = np.array([[0, 0, -0.0545], [0.035, 0.001, -0.05245]])
CURVATURE = np.array([40.0, 48.0])
TRIMS = [
    np.array([[-0.004, -0.004], [0.004, -0.004], [0.004, 0.004], [-0.004, 0.004]]),
    np.array([[-0.003, -0.0035], [0.0038, -0.0035], [0.0038, 0.001], [0.001, 0.0035], [-0.003, 0.0035]]),
]
LO = np.array([v.min(axis=0) for v in TRIMS])
HI = np.array([v.max(axis=0) for v in TRIMS])
CUT_A, CUT_B = TRIMS[1][2], TRIMS[1][3]
CUT_E = CUT_B - CUT_A


def loads(xyz, rot):
    # Exact Euclidean projection for the two convex trims. The pentagon
    # removes a single corner of its bounding rectangle.
    n = rot[2]
    if n[2] <= 0:
        raise ArithmeticError("convex crown directional curvature lost")
    unconstrained = -n[:2] / (2 * CURVATURE[:, None] * n[2])
    uv = np.clip(unconstrained, LO, HI)
    v = uv[1] - CUT_A
    if CUT_E[0] * v[1] < CUT_E[1] * v[0]:
        fraction = np.clip((unconstrained[1] - CUT_A) @ CUT_E / (CUT_E @ CUT_E), 0.0, 1.0)
        uv[1] = CUT_A + fraction * CUT_E
    material = CENTERS + np.column_stack((uv, CURVATURE * (uv * uv).sum(axis=1)))
    arms = material @ rot.T
    gap = xyz[2] + arms[:, 2]
    normal = K * np.maximum(-gap, 0.0)
    force = np.array([0.0, 0.0, normal.sum()])
    moment = np.array([arms[:, 1] @ normal, -arms[:, 0] @ normal, 0.0])
    return gap, normal, force, moment


def sample(t, xyz, q):
    gap, n, force, m = loads(xyz, rotation_matrix(q))
    floor = -m - np.cross(xyz, force)
    return [t, *gap, *n, *m, *floor]


def momentum(q, omega_body):
    return rotation_matrix(q) @ (INERTIA * omega_body)


def external_summary(a, xyz, q, omega_body):
    t, g = a[:, 0], a[:, 2]
    idx = np.flatnonzero((g[:-1] < 0) != (g[1:] < 0))
    event = t[idx] + np.diff(t)[idx] * g[idx] / (g[idx] - g[idx + 1])
    ji = np.trapezoid(a[:, 5:8], t, axis=0)
    delta_l = momentum(q, omega_body) - momentum(Q0, OMEGA0)
    return dict(
        events_s=event.tolist(),
        peak_secondary_N=float(max(a[:, 4])),
        peak_abs_My_Nm=float(max(abs(a[:, 6]))),
        max_primary_gap_m=float(max(a[:, 1])),
        body_angular_impulse_Nms=ji.tolist(),
        floor_angular_impulse_Nms=np.trapezoid(a[:, 8:11], t, axis=0).tolist(),
        terminal_q=[*xyz, *q],
        terminal_body_omega_rad_s=list(omega_body),
        world_body_angular_momentum_change_Nms=delta_l.tolist(),
        impulse_minus_momentum_change_Nms=(ji - delta_l).tolist(),
    )


def mujoco_run(dt):
    import mujoco as mj

    body_xml = f'<mujoco><option timestep="{dt}" gravity="0 0 -9.81" integrator="RK4"/><worldbody><body name="base"><freejoint/><inertial pos="0 0 0" mass="20" diaginertia=".051 .068 .089"/></body></worldbody></mujoco>'
    model = mj.MjModel.from_xml_string(body_xml)
    d = mj.MjData(model)
    b = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "base")
    d.qpos[:] = np.r_[COM0, Q0]
    d.qvel[:] = np.r_[V0, OMEGA0]
    calls = 0

    def callback(m, data):
        nonlocal calls
        calls += 1
        _, _, f, tau = loads(data.xipos[b], data.xmat[b].reshape(3, 3))
        mj.mj_applyFT(m, data, f + [0.71, -0.43, 0], tau, data.xipos[b], b, data.qfrc_passive)

    old = mj.get_mjcb_passive()
    mj.set_mjcb_passive(callback)
    try:
        mj.mj_forward(model, d)
        speed = np.zeros(6)
        mj.mj_objectVelocity(model, d, mj.mjtObj.mjOBJ_BODY, b, speed, 0)
        np.testing.assert_allclose(speed, np.r_[rotation_matrix(Q0) @ OMEGA0, V0], atol=1e-12, rtol=0)
        vals = [sample(0.0, d.qpos[:3], d.qpos[3:])]
        for _ in range(round(T / dt)):
            mj.mj_step(model, d)
            vals.append(sample(d.time, d.qpos[:3], d.qpos[3:]))
        a = np.asarray(vals)
        report = external_summary(a, d.qpos[:3], d.qpos[3:], d.qvel[3:])
        return a, dict(
            report,
            engine="MuJoCo " + mj.__version__,
            integrator="RK4",
            dt_s=dt,
            wrench_evaluations=calls,
            initial_world_spatial_velocity=speed.tolist(),
        )
    finally:
        mj.set_mjcb_passive(old)


def drake_run(dt):
    from pydrake.common.value import AbstractValue
    from pydrake.multibody.math import SpatialForce
    from pydrake.multibody.plant import MultibodyPlant, ExternallyAppliedSpatialForce
    from pydrake.multibody.tree import SpatialInertia, UnitInertia
    from pydrake.systems.analysis import Simulator, ResetIntegratorFromFlags
    from pydrake.systems.framework import DiagramBuilder, LeafSystem

    builder = DiagramBuilder()
    plant = builder.AddSystem(MultibodyPlant(0.0))
    body = plant.AddRigidBody("rocker", SpatialInertia(MASS, [0, 0, 0], UnitInertia(*(INERTIA / MASS))))
    plant.Finalize()

    class Wrench(LeafSystem):
        def __init__(self):
            super().__init__()
            self.calls = 0
            self.input = self.DeclareVectorInputPort("plant_state", 13)
            self.DeclareAbstractOutputPort(
                "wrench", lambda: AbstractValue.Make([ExternallyAppliedSpatialForce()]), self.calc
            )

        def calc(self, ctx, out):
            self.calls += 1
            x = self.input.Eval(ctx)
            _, _, f, m = loads(x[4:7], rotation_matrix(x[:4]))
            ext = ExternallyAppliedSpatialForce()
            ext.body_index = body.index()
            ext.p_BoBq_B = np.zeros(3)
            ext.F_Bq_W = SpatialForce(tau=m, f=f + [0.71, -0.43, 0])
            out.set_value([ext])

    w = builder.AddSystem(Wrench())
    builder.Connect(plant.get_state_output_port(), w.get_input_port())
    builder.Connect(w.get_output_port(), plant.get_applied_spatial_force_input_port())
    diagram = builder.Build()
    sim = Simulator(diagram)
    ctx = plant.GetMyMutableContextFromRoot(sim.get_mutable_context())
    plant.SetPositions(ctx, np.r_[Q0, COM0])
    speed = np.r_[rotation_matrix(Q0) @ OMEGA0, V0]
    plant.SetVelocities(ctx, speed)
    np.testing.assert_allclose(body.EvalSpatialVelocityInWorld(ctx).get_coeffs(), speed, atol=1e-12, rtol=0)
    solver = ResetIntegratorFromFlags(sim, "runge_kutta3", dt)
    solver.set_fixed_step_mode(True)
    sim.Initialize()
    vals = []
    for i in range(round(T / dt) + 1):
        if i:
            sim.AdvanceTo(i * dt)
        p = plant.GetPositions(ctx)
        vals.append(sample(sim.get_context().get_time(), p[4:7], p[:4]))
    a = np.asarray(vals)
    omega_body = rotation_matrix(p[:4]).T @ body.EvalSpatialVelocityInWorld(ctx).rotational()
    report = external_summary(a, p[4:7], p[:4], omega_body)
    return a, dict(
        report,
        engine="Drake " + importlib.metadata.version("drake"),
        integrator="RK3",
        dt_s=dt,
        wrench_evaluations=w.calls,
        steps=solver.get_num_steps_taken(),
        initial_world_spatial_velocity=speed.tolist(),
    )


def drake_worker(tmp):
    for i, dt in enumerate(STEPS):
        arr, stats = drake_run(dt)
        np.save(tmp / f"drake-{i}.npy", arr)
        (tmp / f"drake-{i}.json").write_text(json.dumps(stats, allow_nan=False))
    print("Drake coarse and fine trajectories complete", flush=True)


def quad_check(a):
    if (
        a[0, 0] != 0
        or abs(a[-1, 0] - T) > 1e-12
        or not np.all(np.diff(a[:, 0]) > 0)
        or not np.isfinite(a).all()
    ):
        raise ArithmeticError("trace incomplete")


def reference(dt, rtol, grid):
    s = ref.integrate(dt, rtol)
    xs = s.sol(grid).T
    rows = []
    for t, x in zip(grid, xs):
        _, g, n, _, m, floor = ref.mechanics(x)
        rows.append([t, *g, *n, *m, *floor])
    arr = np.array(rows)
    quad_check(arr)

    def extremum(col, sign=1, absolute=False):
        vals = sign * (abs(arr[:, col]) if absolute else arr[:, col])
        best, i = max((vals[i], i) for i in (0, len(vals) - 1))
        t = grid[i]
        for j in (
            np.flatnonzero(
                (vals[1:-1] >= vals[:-2])
                & (vals[1:-1] >= vals[2:])
                & ((vals[1:-1] > vals[:-2]) | (vals[1:-1] > vals[2:]))
            )
            + 1
        ):

            def fun(tm):
                _, g, n, _, m, _ = ref.mechanics(s.sol(tm))
                y = {1: g[0], 4: n[1], 6: m[1]}[col]
                return -sign * (abs(y) if absolute else y)

            sol = minimize_scalar(
                fun, bounds=(grid[j - 1], grid[j + 1]), method="bounded", options={"xatol": 1e-13}
            )
            if -sol.fun > best:
                best, t = -sol.fun, float(sol.x)
        return float(sign * best), float(t)

    x = s.y[:, -1]
    q = np.r_[x[6], x[3:6]]
    ji = x[13:16]
    jl = x[16:19]
    abs_m, m_time = extremum(6, absolute=True)
    peak, pt = extremum(4)
    delta = momentum(q, x[10:13]) - momentum(Q0, OMEGA0)
    poses = []
    for t in (0.0, T / 2, T):
        x0 = s.sol(t)
        _, _, n, _, m, _ = ref.mechanics(x0)
        poses.append(
            dict(
                time_s=t,
                com_m=x0[:3].tolist(),
                xyzw=x0[3:7].tolist(),
                normal_forces_N=n.tolist(),
                body_moment_Nm=m.tolist(),
            )
        )
    row = dict(
        events_s=s.t_events[0].tolist(),
        peak_secondary_N=peak,
        peak_secondary_time_s=pt,
        peak_abs_My_Nm=abs_m,
        peak_abs_My_time_s=m_time,
        max_primary_gap_m=extremum(1)[0],
        body_angular_impulse_Nms=ji.tolist(),
        floor_angular_impulse_Nms=jl.tolist(),
        terminal_com_m=x[:3].tolist(),
        terminal_xyzw=x[3:7].tolist(),
        terminal_body_omega_rad_s=x[10:13].tolist(),
        world_body_angular_momentum_change_Nms=delta.tolist(),
        impulse_minus_momentum_change_Nms=(ji - delta).tolist(),
        pose_samples=poses,
        rtol=rtol,
        max_step_s=dt,
        nfev=s.nfev,
    )
    return arr, row


def native(exe, tmp, steps, policy, active, tag):
    path = tmp / (tag + ".csv")
    cmd = [exe, str(steps), policy, "0.000001", str(active), tmp / (tag + ".trial"), path]
    stats = json.loads(subprocess.check_output(cmd))
    stats.pop("seconds")
    arr = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    quad_check(arr)
    if abs(np.trapezoid(arr[:, 2], arr[:, 0]) - stats["body_angular_impulse_Nms"][1]) > 1e-12:
        raise ArithmeticError("HHT accepted endpoint trace disagrees with its signed angular impulse")
    stats["max_primary_gap_m"] = stats.pop("max_sampled_primary_gap_m")
    stats.update(
        macrosteps=steps,
        policy=policy,
        active_step_cap_s=active,
        terminal_width_s=1e-6,
        accepted_time_s=arr[:, 0].tolist(),
        accepted_secondary_N=arr[:, 1].tolist(),
        accepted_body_My_Nm=arr[:, 2].tolist(),
    )
    return arr, stats


def compare(run, r):
    e = ref.errors(run, r)
    e["same_event_count"] = len(run["events_s"]) == len(r["events_s"])
    e["secondary_peak_N"] = abs(run["peak_secondary_N"] - r["peak_secondary_N"])
    return e


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exe",
        type=Path,
        default=ROOT / "build/aes-contact-studies/native/Release/nc_rotating_rigid_loads.exe",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results/aes/candidate-curves")
    parser.add_argument("--wsl-distro", default="Ubuntu-24.04-Drake")
    parser.add_argument("--drake-python", default="/home/drake/.venvs/nc-sap-158/bin/python")
    parser.add_argument("--drake-worker", type=Path)
    args = parser.parse_args()
    if args.drake_worker:
        drake_worker(args.drake_worker)
        return
    from common import write_case

    grid = np.linspace(0, T, 801)
    a0, r0 = reference(0.0001, 1e-10, grid)
    a, r = reference(0.00005, 2e-11, grid)
    delta_ref = {
        "events_max_s": float(max(abs(np.array(r["events_s"]) - r0["events_s"]))),
        "My_common_time_max_Nm": float(max(abs(a[:, 6] - a0[:, 6]))),
        "peak_secondary_force_N": abs(r["peak_secondary_N"] - r0["peak_secondary_N"]),
        "body_impulse_vector_Nms": float(
            np.linalg.norm(np.array(r["body_angular_impulse_Nms"]) - r0["body_angular_impulse_Nms"])
        ),
    }
    if (
        len(r["events_s"]) != 2
        or r["max_primary_gap_m"] >= 0
        or r["body_angular_impulse_Nms"][1] >= 0
        or delta_ref["events_max_s"] > 1e-9
        or delta_ref["My_common_time_max_Nm"] > 1e-6
        or delta_ref["body_impulse_vector_Nms"] > 1e-8
        or np.linalg.norm(r["impulse_minus_momentum_change_Nms"]) > 1e-9
    ):
        raise ArithmeticError(f"reference refinement or momentum balance failure: {delta_ref}")
    solvers = {}
    curves = {}
    coarse = {}
    secondary = {}
    (ROOT / "build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "build", prefix="rocker-curves-") as folder:
        work = Path(folder).resolve()
        script = Path(__file__).resolve().relative_to(ROOT).as_posix()
        wt = work.relative_to(ROOT).as_posix()
        cmd = (
            ["wsl", "-d", args.wsl_distro, "--", args.drake_python] if os.name == "nt" else [sys.executable]
        )
        subprocess.run(cmd + [script, "--drake-worker", wt], cwd=ROOT, check=True)
        for label, n, mode, active, tag in [
            ("HHT event", 1, "event", 0.00025, "event"),
            ("HHT endpoint", 1, "endpoint", 0.00025, "endpoint"),
            ("HHT 0.0625 ms", 320, "endpoint", 0.0000625, "uniform"),
        ]:
            arr, run = native(args.exe, work, n, mode, active, tag)
            curves[label] = np.interp(grid, arr[:, 0], arr[:, 2])
            secondary[label] = np.interp(grid, arr[:, 0], arr[:, 1]).tolist()
            solvers[label] = dict(run, errors=compare(run, r))
        for name in ("MuJoCo", "Drake"):
            runs = []
            for i, dt in enumerate(STEPS):
                if name == "MuJoCo":
                    arr, run = mujoco_run(dt)
                else:
                    arr = np.load(work / f"drake-{i}.npy")
                    run = json.loads((work / f"drake-{i}.json").read_text())
                quad_check(arr)
                run["errors"] = compare(run, r)
                runs.append((arr, run))
            old, oldstat = runs[0]
            fine, newstat = runs[1]
            curves[name] = np.interp(grid, fine[:, 0], fine[:, 6])
            secondary[name] = np.interp(grid, fine[:, 0], fine[:, 4]).tolist()
            solvers[name] = newstat
            if (
                not newstat["errors"]["same_event_count"]
                or newstat["errors"]["event_time_s"] > 5e-7
                or newstat["errors"]["signed_Jy_Nms"] > 2e-6
                or newstat["max_primary_gap_m"] >= 0
                or np.linalg.norm(newstat["impulse_minus_momentum_change_Nms"]) > 5e-6
            ):
                raise ArithmeticError(f"{name} fine trajectory failed: {newstat}")
            coarse[name] = dict(
                summary=oldstat,
                time_s=old[:, 0].tolist(),
                body_My_Nm=old[:, 6].tolist(),
                secondary_N=old[:, 4].tolist(),
                common_time_My_change_Nm=float(
                    max(abs(old[:, 6] - np.interp(old[:, 0], fine[:, 0], fine[:, 6])))
                ),
                signed_Jy_change_Nms=abs(
                    oldstat["body_angular_impulse_Nms"][1] - newstat["body_angular_impulse_Nms"][1]
                ),
            )
    endpoint = solvers["HHT endpoint"]
    guard = solvers["HHT event"]
    if (
        endpoint["body_angular_impulse_Nms"][1] <= 0
        or endpoint["events_s"]
        or endpoint["peak_secondary_N"] != 0
        or not guard["errors"]["same_event_count"]
        or guard["hidden_trials"] < 1
        or guard["errors"]["signed_Jy_Nms"] > 1e-5
    ):
        raise ArithmeticError("coarse control or guarded trajectory changed")
    extra = dict(
        physical_reference=r,
        coarser_reference=r0,
        reference_refinement=delta_ref,
        runs=solvers,
        coarse_external_controls=coarse,
        secondary_force_N=dict(DOP853=a[:, 4].tolist(), **secondary),
        geometry=dict(
            mass_kg=MASS,
            inertia_kgm2=INERTIA.tolist(),
            pad_centers_body_m=CENTERS.tolist(),
            curvatures_m_inv=CURVATURE.tolist(),
            trimmed_uv_m=[p.tolist() for p in TRIMS],
            stiffness_N_m=K,
            world_floor_z_m=0.0,
            initial_body_omega_rad_s=OMEGA0.tolist(),
            initial_world_com_velocity_m_s=V0.tolist(),
            external_world_force_N=[0.71, -0.43, -9.81 * MASS],
        ),
        grid="0 to 20 ms, spaced 25 µs. Linear interpolation of each method's unshifted time trace, no fit.",
        impulse="Body angular impulse integrates contact torque about the moving COM. The independent reference accumulates torque in the ODE. External-engine signed impulses use each solver's contact torque and are checked against change in world angular momentum. Fixed-floor impulses are provided separately.",
        software={
            "reference": "SciPy " + importlib.metadata.version("scipy"),
            "MuJoCo": solvers["MuJoCo"]["engine"],
            "Drake": solvers["Drake"]["engine"],
        },
    )
    ev = r["events_s"]
    j = r["body_angular_impulse_Nms"][1]
    evidence = (
        f"Secondary support acts from {1e3*ev[0]:.3f} to {1e3*ev[1]:.3f} ms, with peak {r['peak_secondary_N']:.3f} N. "
        f"Reference signed angular impulse about y is {j:.6f} N m s; the single endpoint step gives {endpoint['body_angular_impulse_Nms'][1]:+.6f} N m s."
    )
    obj = write_case(
        args.out,
        "F01",
        "Hidden support reverses angular impulse",
        "Free rocker",
        "dynamics",
        grid * 1000,
        a[:, 6],
        curves,
        x_label="Time (ms)",
        y_label="Body contact moment about y (N m)",
        reference_name="DOP853",
        configuration="20 kg free rocker, initially tilted by −0.2 rad with three-axis spin. A persistent square-trimmed crown and an offset pentagonally trimmed crown press against a plane.",
        evidence=evidence,
        note="HHT compares a single 20 ms endpoint step, full-trial event refinement, and uniform fine stepping. MuJoCo RK4 and Drake RK3 advance native free joints with the exact trimmed-crown spring wrench supplied at each integration stage. The curves are signed contact moments about the moving COM.",
        sources=[
            "benchmarks/aes/candidate_curves/free_rocker.py",
            "benchmarks/aes/candidate_curves/supports.py",
            "benchmarks/aes/rotating_rigid_loads.cpp",
            "benchmarks/aes/rotating_rigid_reference.py",
            "results/aes/contact-research/rotating-events/free-rigid.json",
            "https://mujoco.readthedocs.io/en/stable/programming/simulation.html",
            "https://drake.mit.edu/pydrake/pydrake.multibody.plant.html",
        ],
        extra=extra,
    )
    print(evidence, {k: v["max_abs"] for k, v in obj["metrics"].items()}, flush=True)


if __name__ == "__main__":
    main()
