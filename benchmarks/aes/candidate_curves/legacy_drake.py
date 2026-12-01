"""Additional native Drake point contacts for the twelve-ball train and coupled cam followers."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from pydrake.geometry import AddContactMaterial, Box, ProximityProperties, Sphere
from pydrake.math import RigidTransform
from pydrake.multibody.plant import AddMultibodyPlantSceneGraph, ContactModel, CoulombFriction
from pydrake.multibody.tree import (
    FixedOffsetFrame,
    PrismaticJoint,
    RevoluteJoint,
    UnitInertia,
    SpatialInertia,
)
from pydrake.systems.analysis import ResetIntegratorFromFlags, Simulator
from pydrake.systems.framework import DiagramBuilder, LeafSystem

from legacy_coupled import Mechanism, DURATION, SAMPLE, K


def run(case, dt):
    m = Mechanism(case)

    class Drive(LeafSystem):
        def __init__(self):
            super().__init__()
            self.state = self.DeclareVectorInputPort("state", 2 * m.n)
            self.DeclareVectorOutputPort("loads", m.n, self.calc)

        def calc(self, context, output):
            q, v = np.split(self.state.Eval(context), 2)
            output.SetFromVector(m.smooth(context.get_time(), q, v))

    builder = DiagramBuilder()
    plant, _ = AddMultibodyPlantSceneGraph(builder, 0.0)
    plant.mutable_gravity_field().set_gravity_vector(np.zeros(3))
    plant.set_contact_model(ContactModel.kPoint)
    prop = ProximityProperties()
    AddContactMaterial(
        dissipation=0.0, point_stiffness=2 * K, friction=CoulombFriction(0.0, 0.0), properties=prop
    )

    def moving(i, pos, hinge, axis, mass, inertia):
        body = plant.AddRigidBody(
            f"body{i}", SpatialInertia(mass, [0.0, 0.0, 0.0], UnitInertia(*([inertia / mass] * 3)))
        )
        frame = plant.AddFrame(FixedOffsetFrame(f"base{i}", plant.world_frame(), RigidTransform(pos)))
        joint = (RevoluteJoint if hinge else PrismaticJoint)(f"q{i}", frame, body.body_frame(), axis)
        plant.AddJoint(joint)
        return body

    def register(body, pos, shape, name):
        return plant.RegisterCollisionGeometry(body, RigidTransform(pos), shape, name, prop)

    if m.train:
        for i, mass in enumerate(m.mass):
            body = moving(i, [0.12 * i, 0, 0], False, [1.0, 0.0, 0.0], mass, 0.01)
            last = register(body, [0, 0, 0], Sphere(0.061), f"ball{i}")
        register(plant.world_body(), [-0.069, 0, 0], Box(0.02, 0.19, 0.19), "left")
        last_stop = register(plant.world_body(), [1.389, 0, 0], Box(0.02, 0.19, 0.19), "right")
    else:
        for i in range(m.count):
            cam = moving(2 * i, [0.38 * i, 0, 0], True, [0, 0, 1], 1.0, 0.007)
            last = register(cam, [0.024, 0, 0], Sphere(0.117), f"cam{i}")
            follower = moving(
                2 * i + 1, [0.38 * i, m.height[i], 0], False, [0, 1, 0], m.mass[2 * i + 1], 0.01
            )
            last_stop = register(follower, [0, 0.01, 0], Box(0.344, 0.02, 0.10), f"follower{i}")
    plant.Finalize()
    for i in range(m.n):
        assert plant.GetJointByName(f"q{i}").position_start() == i
    load = builder.AddSystem(Drive())
    builder.Connect(plant.get_state_output_port(), load.get_input_port())
    builder.Connect(load.get_output_port(), plant.get_applied_generalized_force_input_port())
    diagram = builder.Build()
    sim = Simulator(diagram)
    ctx = plant.GetMyMutableContextFromRoot(sim.get_mutable_context())
    plant.SetPositions(ctx, m.q0)
    plant.SetVelocities(ctx, m.v0)
    solver = ResetIntegratorFromFlags(sim, "runge_kutta2", dt)
    solver.set_fixed_step_mode(True)
    sim.Initialize()
    values = []
    mismatch = 0.0
    for i, t in enumerate(np.arange(round(DURATION / SAMPLE) + 1) * SAMPLE):
        if i:
            sim.AdvanceTo(t)
        q = plant.GetPositions(ctx)
        contacts = plant.get_contact_results_output_port().Eval(ctx)
        force = 0.0
        for j in range(contacts.num_point_pair_contacts()):
            info = contacts.point_pair_contact_info(j)
            pair = info.point_pair()
            if {pair.id_A, pair.id_B} == {last, last_stop}:
                force += np.linalg.norm(info.contact_force())
        mismatch = max(mismatch, abs(force - m.analytic_contact(q)[1]))
        values.append([t, m.observe(q, force)])
    if mismatch > 2e-8:
        raise RuntimeError(f"Drake physical spring law differs on its own poses: {mismatch}")
    return np.array(values), mismatch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    for case in ["M03", "M04", "M05"]:
        coarse, _ = run(case, 0.0005)
        fine, err = run(case, 0.00025)
        folder = args.out / "cases" / (case + "-sources")
        folder.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            folder / "drake.csv", fine, delimiter=",", header="time_s,response", comments="", fmt="%.17g"
        )
        (folder / "drake.json").write_text(
            json.dumps(
                dict(
                    version=version("drake"),
                    native_contact="Drake kPoint",
                    integrator="fixed-step RK2",
                    fine_step_s=0.00025,
                    coarse_step_s=0.0005,
                    max_force_law_error_N=err,
                    max_output_change_on_refinement=float(max(abs(fine[:, 1] - coarse[:, 1]))),
                ),
                indent=2,
            )
            + "\n"
        )
        print(case, len(fine), err, flush=True)
