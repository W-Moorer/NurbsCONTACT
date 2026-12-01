"""Junca–Rousselet unilateral oscillator, 50 periods, simulated on one clock."""

import argparse
import json
import math
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

PERIOD = math.pi * (1 + 1 / math.sqrt(1.1))
END = 50 * PERIOD
N = math.ceil(END / 0.0025)
STRIDE = 20
assert N % STRIDE == 0
GRID = np.arange(0, N + 1, STRIDE) * (END / N)


def mujoco_run(dt, steps_per_sample):
    import mujoco as mj

    xml = f"""<mujoco><option gravity="0 0 0" timestep="{dt:.17g}" integrator="RK4"/>
    <worldbody><body><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
    <joint type="slide" axis="1 0 0" damping="0" stiffness="1"/></body></worldbody></mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    data.qpos[0] = 1

    def load(model, data):
        data.qfrc_applied[0] = -0.1 * max(0.0, data.qpos[0])

    trace = [1.0]
    mj.set_mjcb_control(load)
    try:
        for _ in GRID[1:]:
            mj.mj_step(model, data, nstep=steps_per_sample)
            trace.append(float(data.qpos[0]))
    finally:
        mj.set_mjcb_control(None)
    if abs(data.time - END) > 3e-8:
        raise ValueError("MuJoCo clock")
    return trace


def drake_run(dt, steps_per_sample):
    from pydrake.multibody.plant import MultibodyPlant
    from pydrake.multibody.tree import PrismaticJoint, SpatialInertia, UnitInertia
    from pydrake.systems.analysis import ResetIntegratorFromFlags, Simulator
    from pydrake.systems.framework import DiagramBuilder, LeafSystem

    class Springs(LeafSystem):
        def __init__(self):
            super().__init__()
            self.state = self.DeclareVectorInputPort("state", 2)
            self.DeclareVectorOutputPort("force", 1, self.force)

        def force(self, ctx, out):
            q = self.state.Eval(ctx)[0]
            out.SetAtIndex(0, -q - 0.1 * max(q, 0))

    builder = DiagramBuilder()
    p = builder.AddSystem(MultibodyPlant(time_step=0.0))
    p.mutable_gravity_field().set_gravity_vector(np.zeros(3))
    body = p.AddRigidBody("slider", SpatialInertia(1.0, [0, 0, 0], UnitInertia(1.0, 1.0, 1.0)))
    p.AddJoint(PrismaticJoint("axis", p.world_frame(), body.body_frame(), [1.0, 0, 0]))
    p.Finalize()
    spring = builder.AddSystem(Springs())
    builder.Connect(p.get_state_output_port(), spring.get_input_port())
    builder.Connect(spring.get_output_port(), p.get_applied_generalized_force_input_port())
    diagram = builder.Build()
    sim = Simulator(diagram)
    ctx = p.GetMyMutableContextFromRoot(sim.get_mutable_context())
    p.SetPositions(ctx, [1.0])
    solver = ResetIntegratorFromFlags(sim, "runge_kutta2", dt)
    solver.set_fixed_step_mode(True)
    sim.Initialize()
    trace = [1.0]
    for t in GRID[1:]:
        sim.AdvanceTo(t)
        trace.append(float(p.GetPositions(ctx)[0]))
    return trace


def run(args):
    out = args.out / "cases" / "L01-sources"
    out.mkdir(exist_ok=True, parents=True)
    compute = mujoco_run if args.engine == "mujoco" else drake_run
    data = [compute(END / N * factor, STRIDE // factor) for factor in (2, 1)]
    np.savetxt(
        out / (args.engine + ".csv"),
        np.column_stack([GRID, *data]),
        delimiter=",",
        header="time_s,coarse_q_m,fine_q_m",
        comments="",
        fmt="%.17g",
    )
    (out / (args.engine + ".json")).write_text(
        json.dumps(
            {
                "engine": args.engine,
                "version": version(args.engine),
                "coarse_dt_s": END / N * 2,
                "fine_dt_s": END / N,
                "integrator": "RK4" if args.engine == "mujoco" else "RK2",
            }
        )
        + "\n"
    )


def collect(args):
    from common import write_case
    from legacy import native_environment, native_id

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from literature_validation import oscillator_reference

    native_environment()
    args.work.mkdir(exist_ok=True, parents=True)
    raw = args.work / "published-oscillator.csv"
    exe = args.exe.resolve()
    subprocess.run([exe, "unilateral-oscillator", "1", "0.1", "1", ".0025", str(END), raw], check=True)
    rawdata = np.loadtxt(raw, delimiter=",", skiprows=1, usecols=(0, 1, 3))
    np.testing.assert_allclose(rawdata[::STRIDE, 0], GRID, rtol=0, atol=3e-8)
    q, half, free, period = oscillator_reference(GRID, 1.0, 0.1, 1.0)
    np.testing.assert_allclose(rawdata[:, 2], 0.1 * np.maximum(0.0, rawdata[:, 1]), rtol=0, atol=1e-14)
    idx = np.flatnonzero((rawdata[1:, 1] > 0) != (rawdata[:-1, 1] > 0))
    if len(idx) != 100:
        raise ValueError("native event count")
    t0, q0 = rawdata[idx, :2].T
    t1, q1 = rawdata[idx + 1, :2].T
    event_errors = (
        t0 - q0 * (t1 - t0) / (q1 - q0) - (np.arange(50)[:, None] * period + [half, half + free]).ravel()
    )
    curves = {"NurbsCONTACT HHT": rawdata[::STRIDE, 2]}
    details = {}
    for engine, method in [("mujoco", "MuJoCo RK4"), ("drake", "Drake RK2")]:
        path = args.out / "cases" / "L01-sources" / (engine + ".csv")
        table = np.loadtxt(path, delimiter=",", skiprows=1)
        np.testing.assert_allclose(table[:, 0], GRID, atol=1e-12, rtol=0)
        curves[method] = 0.1 * np.maximum(table[:, 2], 0.0)
        details[engine] = json.loads(path.with_suffix(".json").read_text())
        details[engine]["max_refinement_N"] = float(
            max(abs(0.1 * np.maximum(table[:, 1], 0.0) - curves[method]))
        )
        if np.count_nonzero(np.diff(table[:, 2] > 0)) != 100:
            raise ValueError("external event count")
    extra = dict(
        native=native_id(exe),
        period_s=period,
        cycles=50,
        events=len(idx),
        max_native_event_error_s=float(max(abs(event_errors))),
        engines=details,
        reference_step="closed-form piecewise harmonic branches",
        native_dt_s=END / N,
    )
    write_case(
        args.out,
        "L01",
        "Fifty periods of unilateral spring contact",
        "Single-sided spring oscillator",
        "dynamics",
        GRID,
        0.1 * np.maximum(0.0, q),
        curves,
        x_label="Time (s)",
        y_label="Unilateral spring force (N)",
        reference_name="Piecewise analytic",
        configuration="Unit mass and amplitude, unit bilateral stiffness, unilateral stiffness 0.1. Release from rest in compression.",
        evidence=f"All three engines traverse all 100 contact transitions in 50 periods. The native HHT maximum transition-time error is {1e3*extra['max_native_event_error_s']:.4f} ms.",
        note="The paper specifies a scalar equation and free parameters. All integrators use that same law. The Blender model illustrates its two springs and slider.",
        sources=[
            "https://doi.org/10.1007/978-3-540-89105-5_15",
            "https://doi.org/10.1093/imamat/hxq045",
            "benchmarks/aes/literature_validation.py",
            "benchmarks/aes/candidate_curves/oscillator.py",
            "benchmarks/hht/main.cpp",
            "results/aes/literature-validation.json",
            "results/aes/candidate-curves/cases/L01-sources",
        ],
        extra=extra,
    )
    print(extra, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=["mujoco", "drake", "collect"])
    p.add_argument("--out", type=Path, default=Path("results/aes/candidate-curves"))
    p.add_argument("--work", type=Path, default=Path("build/candidate-curves"))
    p.add_argument(
        "--exe", type=Path, default=Path("build/aes-contact-studies/index-release/Release/nc_hht.exe")
    )
    args = p.parse_args()
    if args.engine == "collect":
        collect(args)
    else:
        run(args)
