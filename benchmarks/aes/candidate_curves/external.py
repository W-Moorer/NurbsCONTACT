"""Advance each mechanism with the selected external multibody engine and record its own loads."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np


def xyz(v):
    return np.array([v[0], 0.0, v[1]])


def vec(v):
    return " ".join(str(float(x)) for x in v)


def drive(b, t):
    return b["bias"] + (
        b["amplitude"] * math.sin(math.pi * t / b["pulse_s"]) ** 2 if t < b["pulse_s"] else 0.0
    )


def geom_frame(f):
    """The plane datum is the top face of a 360 x 70 x 20 mm finite block."""
    pos = xyz(f["centre"])
    if f["kind"] == "sphere":
        return pos, 0.0
    n = xyz(f["normal"])
    return pos - 0.01 * n, math.atan2(n[0], n[2])


def mujoco_trace(s, step):
    import mujoco as mj

    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", timestep=str(step), integrator="RK4", gravity="0 0 0")
    world = ET.SubElement(root, "worldbody")
    bodies = []
    for i, b in enumerate(s["bodies"]):
        body = ET.SubElement(world, "body", name=f"body{i}", pos=vec(xyz(b["anchor"])))
        inertia = b["inertia"]
        ET.SubElement(body, "inertial", pos="0 0 0", mass=str(b["mass"]), diaginertia=vec([inertia] * 3))
        axis = [0.0, 1.0, 0.0] if b["joint"] == "hinge" else xyz(b["axis"])
        ET.SubElement(
            body,
            "joint",
            type=b["joint"],
            axis=vec(axis),
            stiffness=str(b["spring"]),
            springref=str(b["rest"]),
            damping=str(b["damping"]),
        )
        bodies.append(body)
    for i, f in enumerate(s["features"]):
        b = world if f["body"] < 0 else bodies[f["body"]]
        pos, theta = geom_frame(f)
        prop = dict(name=f"feature{i}", pos=vec(pos), contype="0", conaffinity="0")
        if f["kind"] == "plane":
            ET.SubElement(
                b, "geom", **prop, type="box", size=".18 .035 .01", axisangle=vec([0, 1, 0, theta])
            )
        else:
            ET.SubElement(b, "geom", **prop, type="sphere", size=str(f["radius"]))
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mj.MjData(m)
    d.qpos[:] = [b["q0"] for b in s["bodies"]]
    d.qvel[:] = [b["v0"] for b in s["bodies"]]
    ids = [m.geom(f"feature{i}").id for i in range(len(s["features"]))]
    zero = np.zeros(3)
    total = np.zeros(len(s["pairs"]))

    def contact(model, data):
        data.qfrc_applied[:] = [drive(b, data.time) for b in s["bodies"]]
        for j, (a, b) in enumerate(s["pairs"]):
            ia, ib = ids[a], ids[b]
            witnesses = np.empty(6)
            distance = mj.mj_geomDistance(model, data, ia, ib, 0.5, witnesses)
            total[j] = s["k"] * max(0.0, -distance)
            if total[j] == 0:
                continue
            # Signed distance orients the difference of the two closest points.
            normal = (witnesses[3:] - witnesses[:3]) / distance
            if abs(np.linalg.norm(normal) - 1) > 1e-6:
                raise RuntimeError("invalid MuJoCo distance witness")
            for geom, sign in [(ia, -1), (ib, 1)]:
                bid = model.geom_bodyid[geom]
                if bid:
                    mj.mj_applyFT(
                        model, data, sign * total[j] * normal, zero, witnesses[3:], bid, data.qfrc_applied
                    )

    rows = []
    stride = round(s["output_dt"] / step)
    mj.set_mjcb_control(contact)
    try:
        for i in range(round(s["duration"] / step) + 1):
            if i % stride == 0:
                mj.mj_forward(m, d)
                rows.append([d.time, total[s["watch"]], *d.qpos])
            if i < round(s["duration"] / step):
                mj.mj_step(m, d)
    finally:
        mj.set_mjcb_control(None)
    return rows


def drake_trace(s, step):
    from pydrake.geometry import AddContactMaterial, Box, ProximityProperties, Sphere
    from pydrake.math import RigidTransform, RotationMatrix
    from pydrake.multibody.plant import AddMultibodyPlantSceneGraph, ContactModel, CoulombFriction
    from pydrake.multibody.tree import (
        FixedOffsetFrame,
        PrismaticJoint,
        RevoluteJoint,
        SpatialInertia,
        UnitInertia,
    )
    from pydrake.systems.framework import DiagramBuilder, LeafSystem
    from pydrake.systems.analysis import Simulator, ResetIntegratorFromFlags

    class ExternalDrive(LeafSystem):
        def __init__(self):
            super().__init__()
            n = len(s["bodies"])
            self.declare = self.DeclareVectorInputPort("state", 2 * n)
            self.DeclareVectorOutputPort("efforts", n, self.calc)

        def calc(self, context, output):
            state = self.declare.Eval(context)
            n = len(s["bodies"])
            output.SetFromVector(
                [
                    drive(b, context.get_time())
                    - b["spring"] * (state[i] - b["rest"])
                    - b["damping"] * state[i + n]
                    for i, b in enumerate(s["bodies"])
                ]
            )

    build = DiagramBuilder()
    p, _ = AddMultibodyPlantSceneGraph(build, 0.0)
    p.mutable_gravity_field().set_gravity_vector([0.0, 0.0, 0.0])
    p.set_contact_model(ContactModel.kPoint)
    bodies = []
    for i, b in enumerate(s["bodies"]):
        moment = b["inertia"] / b["mass"]
        body = p.AddRigidBody(
            f"body{i}", SpatialInertia(b["mass"], [0.0, 0.0, 0.0], UnitInertia(moment, moment, moment))
        )
        origin = p.AddFrame(
            FixedOffsetFrame(f"origin{i}", p.world_frame(), RigidTransform(xyz(b["anchor"])))
        )
        if b["joint"] == "hinge":
            j = p.AddJoint(RevoluteJoint(f"joint{i}", origin, body.body_frame(), [0.0, 1.0, 0.0]))
        else:
            j = p.AddJoint(PrismaticJoint(f"joint{i}", origin, body.body_frame(), xyz(b["axis"])))
        bodies.append((body, j))
    props = ProximityProperties()
    AddContactMaterial(
        dissipation=0.0, point_stiffness=2 * s["k"], friction=CoulombFriction(0.0, 0.0), properties=props
    )
    ids = []
    for i, f in enumerate(s["features"]):
        pos, theta = geom_frame(f)
        shape = Box(0.36, 0.07, 0.02) if f["kind"] == "plane" else Sphere(f["radius"])
        part = p.world_body() if f["body"] < 0 else bodies[f["body"]][0]
        ids.append(
            p.RegisterCollisionGeometry(
                part, RigidTransform(RotationMatrix.MakeYRotation(theta), pos), shape, f"feature{i}", props
            )
        )
    p.Finalize()
    for i, (_, joint) in enumerate(bodies):
        if joint.position_start() != i or joint.velocity_start() != i:
            raise RuntimeError("unexpected Drake coordinate order")
    source = build.AddSystem(ExternalDrive())
    build.Connect(p.get_state_output_port(), source.get_input_port(0))
    build.Connect(source.get_output_port(0), p.get_applied_generalized_force_input_port())
    diag = build.Build()
    sim = Simulator(diag)
    ctx = p.GetMyMutableContextFromRoot(sim.get_mutable_context())
    p.SetPositions(ctx, [b["q0"] for b in s["bodies"]])
    p.SetVelocities(ctx, [b["v0"] for b in s["bodies"]])
    it = ResetIntegratorFromFlags(sim, "runge_kutta2", step)
    it.set_fixed_step_mode(True)
    sim.Initialize()
    accepted = [frozenset((ids[a], ids[b])) for a, b in s["pairs"]]
    watched = accepted[s["watch"]]
    rows = []
    for index in range(round(s["duration"] / s["output_dt"]) + 1):
        t = index * s["output_dt"]
        if index:
            sim.AdvanceTo(t)
        result = p.get_contact_results_output_port().Eval(ctx)
        value = 0.0
        for i in range(result.num_point_pair_contacts()):
            info = result.point_pair_contact_info(i)
            pair = info.point_pair()
            key = frozenset((pair.id_A, pair.id_B))
            if key not in accepted:
                raise ValueError("unmodelled physical contact in Drake")
            if key == watched:
                value += np.linalg.norm(info.contact_force())
        rows.append([t, value, *p.GetPositions(ctx)])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["drake", "mujoco"])
    parser.add_argument("spec", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--ids", nargs="+")
    args = parser.parse_args()
    from importlib.metadata import version

    args.work.mkdir(exist_ok=True, parents=True)
    cases = json.loads(args.spec.read_text())
    engine = drake_trace if args.engine == "drake" else mujoco_trace
    for s in cases:
        if args.ids and s["id"] not in args.ids:
            continue
        for level, mul in [("base", 1), ("fine", 0.5)]:
            rows = engine(s, s["dt"] * mul)
            np.savetxt(args.work / f"{s['id']}-{args.engine}-{level}.csv", rows, delimiter=",", fmt="%.16g")
        digest = hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()
        (args.work / f"{s['id']}-{args.engine}.sha256").write_text(digest + "\n")
        print(
            s["id"],
            args.engine,
            version(args.engine),
            len(rows),
            float(np.max(np.array(rows)[:, 1])),
            flush=True,
        )
    (args.work / (args.engine + "-version.txt")).write_text(version(args.engine) + "\n")


if __name__ == "__main__":
    main()
