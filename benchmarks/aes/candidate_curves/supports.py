"""Run independent free-body engine integrations and compare stop reaction at common times.

From the repository root, run python benchmarks/aes/candidate_curves/supports.py.
The Windows default uses the installed Drake WSL environment. On Linux supply
--exe and use an interpreter containing both Drake and MuJoCo.
"""

import argparse
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

# The campaign runs engines serially; avoid implicit BLAS thread pools.
for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if "--drake-worker" not in sys.argv:
    from scipy.integrate import solve_ivp
    from scipy.optimize import minimize_scalar

    sys.path.insert(0, str(HERE.parent))
    import support_base as base

SELECTION = {
    "B01": ("nominal", "Nominal equipment stop"),
    "B02": ("near_threshold", "Near-grazing equipment stop"),
    "B03": ("opposite_side", "Opposite-side equipment stop"),
}
EXTERNAL_STEPS = (0.00025, 0.0000625)
COLUMNS = (
    "time_s",
    "stop_gap_m",
    "stop_N",
    "min_primary_N",
    "tilt_rad",
    "body_mx",
    "body_my",
    "body_mz",
    "floor_mx",
    "floor_my",
    "floor_mz",
)
SOURCES = [
    "benchmarks/aes/candidate_curves/supports.py",
    "benchmarks/aes/support_base.cpp",
    "benchmarks/aes/support_base.py",
    "results/aes/contact-research/support-base/README.md",
    "https://mujoco.readthedocs.io/en/stable/programming/simulation.html",
    "https://drake.mit.edu/pydrake/pydrake.multibody.plant.html",
]


def case_for(case_id):
    return next(case for case in base.CASES if case[0] == SELECTION[case_id][0])


def rotation_matrix(q):
    w, x, y, z = np.asarray(q) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


class Wrench:
    """Geometry callback shared by the two external engines, independent of the reference projection algorithm."""

    def __init__(self, case):
        if isinstance(case, dict):
            self.centers, trim = np.asarray(case["centers"]), case["trim"]
        else:
            self.centers, _ = base.geometry(case)
            trim = case[-1]
        if trim != "face":
            raise ValueError("These three profiles use the same pentagonal footprint on every foot")
        self.vertices = np.array(
            [[-0.006, -0.006], [0.006, -0.006], [0.006, 0.003], [0.003, 0.006], [-0.006, 0.006]]
        )
        self.edges = np.roll(self.vertices, -1, axis=0) - self.vertices
        self.norm2 = (self.edges * self.edges).sum(axis=1)

    def loads(self, xyz, rot):
        n = rot[2]
        a = n[2] * 30
        if a <= 0:
            raise ArithmeticError("negative directional crown curvature")
        station = -n[:2] / (2 * a)
        delta = station - self.vertices
        if np.any(self.edges[:, 0] * delta[:, 1] < self.edges[:, 1] * delta[:, 0]):
            alpha = np.clip((delta * self.edges).sum(axis=1) / self.norm2, 0, 1)
            points = self.vertices + alpha[:, None] * self.edges
            station = points[np.argmin(points @ n[:2] + a * (points * points).sum(axis=1))]
        material = self.centers + [station[0], station[1], 30 * (station @ station)]
        arms = material @ rot.T
        gap = xyz[2] + arms[:, 2]
        normal = base.K * np.maximum(-gap, 0.0)
        total = normal.sum()
        moment = np.array([arms[:, 1] @ normal, -arms[:, 0] @ normal, 0.0])
        return gap, normal, total, moment

    def applied(self, t, xyz, rot):
        _, _, total, moment = self.loads(xyz, rot)
        pulse = math.sin(math.pi * t / base.PULSE) ** 2 if t < base.PULSE else 0.0
        return np.array([17 * pulse, -11 * pulse, total]), moment + np.array([9, 65, 2]) * pulse

    def observation(self, t, q):
        xyz = q[:3]
        rot = rotation_matrix(q[3:7])
        gap, normal, total, moment = self.loads(xyz, rot)
        floor = -moment + np.array([-xyz[1] * total, xyz[0] * total, 0.0])
        return [
            t,
            gap[3],
            normal[3],
            min(normal[:3]),
            math.atan2(math.hypot(*rot[2, :2]), rot[2, 2]),
            *moment,
            *floor,
        ]


def metrics(values, terminal):
    a = dict(zip(COLUMNS, values.T))
    t = a["time_s"]
    g = a["stop_gap_m"]
    idx = np.flatnonzero((g[:-1] < 0) != (g[1:] < 0))
    events = t[idx] + np.diff(t)[idx] * g[idx] / (g[idx] - g[idx + 1])
    return dict(
        events_s=events.tolist(),
        peak_stop_N=float(max(a["stop_N"])),
        peak_stop_time_s=float(t[a["stop_N"].argmax()]) if max(a["stop_N"]) > 0 else None,
        min_primary_N=float(min(a["min_primary_N"])),
        peak_tilt_rad=float(max(a["tilt_rad"])),
        peak_abs_My_Nm=float(max(abs(a["body_my"]))),
        stop_impulse_Ns=float(np.trapezoid(a["stop_N"], t)),
        body_impulse_Nms=[float(np.trapezoid(a["body_m" + i], t)) for i in "xyz"],
        floor_impulse_Nms=[float(np.trapezoid(a["floor_m" + i], t)) for i in "xyz"],
        terminal_q=list(terminal),
    )


def mujoco_run(case, dt):
    import mujoco as mj

    w = Wrench(case)
    model = mj.MjModel.from_xml_string(
        f"""<mujoco><option timestep="{dt}" gravity="0 0 -9.81" integrator="RK4"/>
        <worldbody><body name="base" pos="0 0 .18"><freejoint/>
        <inertial pos="0 0 0" mass="120" diaginertia="3.204 4.996 6.4"/></body></worldbody></mujoco>"""
    )
    data = mj.MjData(model)
    body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "base")
    calls = 0

    def passive(m, d):
        nonlocal calls
        calls += 1
        force, moment = w.applied(d.time, d.xipos[body], d.xmat[body].reshape(3, 3))
        mj.mj_applyFT(m, d, force, moment, d.xipos[body], body, d.qfrc_passive)

    old = mj.get_mjcb_passive()
    mj.set_mjcb_passive(passive)
    try:
        vals = [w.observation(0.0, data.qpos)]
        for _ in range(round(base.DURATION / dt)):
            mj.mj_step(model, data)
            vals.append(w.observation(float(data.time), data.qpos))
        a = np.array(vals)
        summary = metrics(a, data.qpos)
        summary.update(
            engine=f"MuJoCo {mj.__version__}", integrator="RK4", dt_s=dt, wrench_evaluations=calls
        )
        return a, summary
    finally:
        mj.set_mjcb_passive(old)


def drake_run(case, dt):
    from pydrake.common.value import AbstractValue
    from pydrake.math import RigidTransform
    from pydrake.multibody.math import SpatialForce
    from pydrake.multibody.plant import MultibodyPlant, ExternallyAppliedSpatialForce
    from pydrake.multibody.tree import SpatialInertia, UnitInertia
    from pydrake.systems.analysis import Simulator, ResetIntegratorFromFlags
    from pydrake.systems.framework import DiagramBuilder, LeafSystem

    w = Wrench(case)
    builder = DiagramBuilder()
    plant = builder.AddSystem(MultibodyPlant(0.0))
    body = plant.AddRigidBody(
        "base", SpatialInertia(base.MASS, [0, 0, 0], UnitInertia(*(base.INERTIA / base.MASS)))
    )
    plant.Finalize()

    class ExternalLoads(LeafSystem):
        def __init__(self):
            super().__init__()
            self.calls = 0
            self.input = self.DeclareVectorInputPort("free_state", 13)
            self.DeclareAbstractOutputPort(
                "forces", lambda: AbstractValue.Make([ExternallyAppliedSpatialForce()]), self.output
            )

        def output(self, context, value):
            self.calls += 1
            x = self.input.Eval(context)
            rot = rotation_matrix(x[:4])
            f, m = w.applied(context.get_time(), x[4:7], rot)
            force = ExternallyAppliedSpatialForce()
            force.body_index = body.index()
            force.p_BoBq_B = np.zeros(3)
            force.F_Bq_W = SpatialForce(tau=m, f=f)
            value.set_value([force])

    ext = builder.AddSystem(ExternalLoads())
    builder.Connect(plant.get_state_output_port(), ext.get_input_port())
    builder.Connect(ext.get_output_port(), plant.get_applied_spatial_force_input_port())
    diagram = builder.Build()
    sim = Simulator(diagram)
    pc = plant.GetMyMutableContextFromRoot(sim.get_mutable_context())
    plant.SetFreeBodyPose(pc, body, RigidTransform([0, 0, 0.18]))
    integrator = ResetIntegratorFromFlags(sim, "runge_kutta3", dt)
    integrator.set_fixed_step_mode(True)
    sim.Initialize()
    vals = []
    for i in range(round(base.DURATION / dt) + 1):
        if i:
            sim.AdvanceTo(i * dt)
        pos = plant.GetPositions(pc)
        q = np.r_[pos[4:7], pos[:4]]
        vals.append(w.observation(sim.get_context().get_time(), q))
    a = np.array(vals)
    summary = metrics(a, q)
    summary.update(
        engine=f"Drake {importlib.metadata.version('drake')}",
        integrator="RungeKutta3Integrator",
        dt_s=dt,
        wrench_evaluations=ext.calls,
        steps=integrator.get_num_steps_taken(),
    )
    return a, summary


def run_reference(case, out_times, dt, rtol):
    model = base.Model(case)
    start = np.r_[[0, 0, 0.18], [0, 0, 0, 1], np.zeros(13)]
    sol = solve_ivp(
        model.derivative,
        (0, base.DURATION),
        start,
        method="DOP853",
        max_step=dt,
        rtol=rtol,
        atol=rtol * 1e-3,
        dense_output=True,
        events=lambda t, x: model.loads(x)[1][3],
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    obs = np.array([model.observations(s) for s in sol.sol(out_times).T])

    def peak(index, sign=1, absolute=False):
        y = sign * (abs(obs[:, index]) if absolute else obs[:, index])
        best, t = max((y[i], out_times[i]) for i in (0, len(y) - 1))
        for i in (
            np.flatnonzero(
                (y[1:-1] >= y[:-2]) & (y[1:-1] >= y[2:]) & ((y[1:-1] > y[:-2]) | (y[1:-1] > y[2:]))
            )
            + 1
        ):

            def neg(t):
                z = model.observations(sol.sol(t))[index]
                return -sign * (abs(z) if absolute else z)

            opt = minimize_scalar(
                neg, bounds=(out_times[i - 1], out_times[i + 1]), method="bounded", options={"xatol": 1e-13}
            )
            if -opt.fun > best:
                best, t = -opt.fun, opt.x
        return float(sign * best), float(t)

    p, pt = peak(4)
    x = sol.y[:, -1]
    summary = dict(
        events_s=sol.t_events[0].tolist(),
        peak_stop_N=p,
        peak_stop_time_s=pt if p > 0 else None,
        min_primary_N=min(peak(i, -1)[0] for i in (1, 2, 3)),
        peak_abs_My_Nm=peak(8, absolute=True)[0],
        peak_tilt_rad=peak(7)[0],
        stop_impulse_Ns=float(x[19]),
        body_impulse_Nms=x[13:16].tolist(),
        floor_impulse_Nms=x[16:19].tolist(),
        terminal_q=[*x[:3], x[6], *x[3:6]],
        nfev=sol.nfev,
        rtol=rtol,
        max_step_s=dt,
    )
    return obs[:, 4], summary


def drake_worker(work):
    global base
    plan = json.loads((work / "plan.json").read_text())
    base = SimpleNamespace(**plan["constants"])
    base.INERTIA = np.asarray(base.INERTIA)
    for case_id, case in plan["cases"].items():
        for j, dt in enumerate(EXTERNAL_STEPS):
            arr, summary = drake_run(case, dt)
            np.save(work / f"{case_id}-drake-{j}.npy", arr)
            (work / f"{case_id}-drake-{j}.json").write_text(json.dumps(summary, allow_nan=False))
        print("Drake", case_id, flush=True)


def start_drake(args, work):
    plan = {
        "constants": {k: getattr(base, k) for k in ("MASS", "K", "PULSE", "DURATION")},
        "cases": {
            k: {"centers": base.geometry(case_for(k))[0].tolist(), "trim": case_for(k)[-1]}
            for k in SELECTION
        },
    }
    plan["constants"]["INERTIA"] = base.INERTIA.tolist()
    (work / "plan.json").write_text(json.dumps(plan))
    script = Path(__file__).resolve().relative_to(ROOT).as_posix()
    folder = work.relative_to(ROOT).as_posix()
    if os.name == "nt":
        cmd = ["wsl", "-d", args.wsl_distro, "--", args.drake_python, script, "--drake-worker", folder]
    else:
        cmd = [sys.executable, script, "--drake-worker", folder]
    subprocess.run(cmd, cwd=ROOT, check=True)


def validation(run, ref):
    e = base.errors(run, ref)
    failed = [key for key, lim in base.LIMITS.items() if e[key] is not None and e[key] > lim]
    if not e["event_count_matches"]:
        failed.append("event_count")
    return {"errors": e, "failed": failed}


def native(case, exe, work, rep, mode, steps, active, tag, grid):
    path = work / (tag + ".csv")
    _, gap, arm, side, shape = case
    command = [
        exe,
        rep,
        mode,
        str(gap),
        str(arm),
        str(side),
        shape,
        str(steps),
        str(active),
        str(base.WIDTH),
        path,
    ]
    row = json.loads(subprocess.check_output(command))
    trace = np.genfromtxt(path, delimiter=",", names=True)
    if trace["time_s"][0] != 0 or not np.isclose(trace["time_s"][-1], base.DURATION, rtol=0, atol=2e-12):
        raise ValueError("incomplete accepted trace")
    for key in ("online_s", "setup_s"):
        row.pop(key)
    row["peak_stop_time_s"] = (
        float(trace["time_s"][trace["stop_N"].argmax()]) if max(trace["stop_N"]) > 0 else None
    )
    row["mode"] = {
        "representation": rep,
        "policy": mode,
        "macrosteps": steps,
        "active_cap_s": active,
        "terminal_width_s": base.WIDTH,
    }
    row["accepted_endpoint_times_s"] = trace["time_s"].tolist()
    row["accepted_endpoint_stop_N"] = trace["stop_N"].tolist()
    return np.interp(grid, trace["time_s"], trace["stop_N"]), row


def write_profile(case_id, args, work):
    from common import write_case

    case = case_for(case_id)
    grid = np.linspace(0, base.DURATION, 1921)
    coarse_curve, coarse_ref = run_reference(case, grid, 0.0005, 1e-10)
    ref_curve, ref = run_reference(case, grid, 0.00025, 3e-12)
    ref_check = validation(coarse_ref, ref)
    ref_check["common_grid_max_N"] = float(np.max(abs(coarse_curve - ref_curve)))
    if (
        ref_check["failed"]
        or ref_check["common_grid_max_N"] > 1e-4
        or ref_check["errors"]["body_impulse_Nms"] > 1e-6
        or (ref_check["errors"]["event_time_s"] or 0) > 2e-8
    ):
        raise ArithmeticError(f"{case_id}: DOP853 refinement {ref_check}")

    methods = {}
    raw = {}
    for label, rep, policy, steps, act, tag in [
        ("CAD event", "cad", "event", 240, 0.000125, "cad-event"),
        ("P2 event", "p2", "event", 240, 0.000125, "p2-event"),
        ("HHT 2 ms", "cad", "uniform", 60, 0.00025, "uniform-2ms"),
        ("HHT 0.125 ms", "cad", "uniform", 960, 0.000125, "uniform-fine"),
    ]:
        methods[label], run = native(case, args.exe, work, rep, policy, steps, act, case_id + tag, grid)
        raw[label] = dict(run, **validation(run, ref))
    if np.max(abs(methods["CAD event"] - methods["P2 event"])) > 1e-6:
        raise ArithmeticError(f"{case_id}: force oracles diverged")
    refinements = {}
    for engine in ("MuJoCo", "Drake"):
        rr = []
        for i, dt in enumerate(EXTERNAL_STEPS):
            if engine == "MuJoCo":
                a, row = mujoco_run(case, dt)
            else:
                a = np.load(work / f"{case_id}-drake-{i}.npy")
                row = json.loads((work / f"{case_id}-drake-{i}.json").read_text())
            if not np.isclose(a[-1, 0], base.DURATION, rtol=0, atol=2e-12):
                raise ArithmeticError("incomplete external integration")
            rr.append((a, dict(row, **validation(row, ref))))
        c, cr = rr[0]
        f, fr = rr[1]
        fine = np.interp(grid, f[:, 0], f[:, 2])
        methods[engine] = fine
        raw[engine] = fr
        on_coarse = np.interp(c[:, 0], f[:, 0], f[:, 2])
        ref_at_coarse = np.interp(c[:, 0], grid, ref_curve)
        refinements[engine] = {
            "coarse": cr,
            "coarse_time_s": c[:, 0].tolist(),
            "coarse_stop_N": c[:, 2].tolist(),
            "coarse_vs_fine_at_coarse_times_max_N": float(np.max(abs(on_coarse - c[:, 2]))),
            "coarse_vs_reference_at_coarse_times_max_N": float(np.max(abs(ref_at_coarse - c[:, 2]))),
            "fine_vs_reference_at_all_plotted_times_max_N": float(np.max(abs(fine - ref_curve))),
        }
    follow = {}
    if case_id == "B02":
        for rep in ("cad", "p2"):
            _, row = native(
                case, args.exe, work, rep, "event", 480, 0.000125, case_id + rep + "-refinement", grid
            )
            follow[rep] = dict(row, **validation(row, ref))
    reftext = (
        f"DOP853 peak {ref['peak_stop_N']:.5g} N at {ref['peak_stop_time_s']*1000:.4f} ms; "
        f"{len(ref['events_s'])//2} contact window(s); stop impulse {ref['stop_impulse_Ns']:.6g} N s."
    )
    tag, gap, arm, side, _ = case
    cfg = f"120 kg free base on three preloaded feet. Fourth stop at x={side*arm:+.2f} m with {gap*1e6:g} µm clearance."
    note = (
        "MuJoCo RK4 and Drake RK3 integrate native free-body dynamics with the same externally supplied, "
        "geometry-dependent spring wrench reevaluated at each integrator stage. All curves show the stop load on "
        "each solver's own trajectory, sampled at common physical times. HHT loads are linearly interpolated "
        "between accepted endpoints. The fine external step is 0.0625 ms; its 0.25 ms control is recorded in the metadata."
    )
    if case_id == "B02":
        note += " The 2 ms control missed the pulse. The 0.5 ms event macrostep exceeded the 100 µs timing limit; both 0.25 ms event follow-ups passed."
    extra = {
        "software": {
            "reference": f"SciPy {importlib.metadata.version('scipy')} DOP853",
            "host_numpy": np.__version__,
            "MuJoCo": raw["MuJoCo"]["engine"],
            "Drake": raw["Drake"]["engine"],
        },
        "physical_reference": ref,
        "coarser_reference": coarse_ref,
        "reference_refinement": ref_check,
        "limits": base.LIMITS,
        "runs": raw,
        "external_step_refinements": refinements,
        "grazing_refinements": follow,
        "contact_law": "Independent compressive vertical springs, k=1.8e6 N/m; contact torque is about the moving COM. All engines evaluate instantaneous crown minima.",
        "engine_support": "Native HHT: original-face and quadratic-triangle force queries and a common original-chart event guard. MuJoCo and Drake: supplied additive compliant contact wrench, native floating-body dynamics and gravity, no native collision geometries.",
        "grid": "0..120 ms in 0.0625 ms increments; no phase alignment, amplitude scaling or fitted material constants.",
    }
    obj = write_case(
        args.out,
        case_id,
        SELECTION[case_id][1],
        "Equipment base",
        "dynamics",
        grid * 1000,
        ref_curve,
        methods,
        x_label="Time (ms)",
        y_label="Stop normal force (N)",
        reference_name="DOP853",
        configuration=cfg,
        evidence=reftext,
        note=note,
        sources=SOURCES,
        extra=extra,
    )
    print(
        case_id,
        reftext,
        {k: (raw[k]["failed"], round(obj["metrics"][k]["max_abs"], 6)) for k in methods},
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exe", type=Path, default=ROOT / "build/aes-contact-studies/native/Release/nc_support_base.exe"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results/aes/candidate-curves")
    parser.add_argument("--wsl-distro", default="Ubuntu-24.04-Drake")
    parser.add_argument("--drake-python", default="/home/drake/.venvs/nc-sap-158/bin/python")
    parser.add_argument("--drake-worker", type=Path)
    args = parser.parse_args()
    if args.drake_worker:
        drake_worker(args.drake_worker)
        return
    (ROOT / "build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="support-curves-", dir=ROOT / "build") as tmp:
        work = Path(tmp).resolve()
        start_drake(args, work)
        for case_id in SELECTION:
            write_profile(case_id, args, work)


if __name__ == "__main__":
    main()
