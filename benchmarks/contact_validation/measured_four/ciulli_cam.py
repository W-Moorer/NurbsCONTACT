"""Ciulli et al. Fig. 10: prescribed eccentric spherical cam with a spring-loaded normal DOF (SI)."""

import argparse
from pathlib import Path
import subprocess
import numpy as np
from open_impact import require_site, write_mesh
from slide import box

R = 0.020
E = 0.002
K = 20220.0
PRELOAD = 35.0
M = 0.5
KC = 1e7
DAMP = 0.5
BASE = R - E
REST = BASE - PRELOAD / K
Q0 = BASE - PRELOAD / (K + KC)
DT = 0.00025


def prepare(w):
    import cadquery as cq

    require_site("prepare")
    cq.exporters.export(
        cq.Workplane("XY").sphere(1000 * R).translate((0, 0, -1000 * E)),
        str(w / "cam.step"),
    )
    cq.exporters.export(
        cq.Workplane("XY").box(100, 100, 10).translate((0, 0, 5)), str(w / "plate.step")
    )


def mesh(w, n):
    points = [[0, 0, R], [0, 0, -R]]
    phi = np.arange(n) * 2 * np.pi / n
    for theta in np.arange(1, n // 2) * 2 * np.pi / n:
        points.extend(
            R
            * np.c_[
                np.sin(theta) * np.cos(phi),
                np.sin(theta) * np.sin(phi),
                np.full(n, np.cos(theta)),
            ]
        )
    write_mesh(w / "cam.obj", np.array(points))
    write_mesh(w / "plate.obj", box([0.10, 0.10, 0.01]) + [0, 0, 0.005])


def save(w, label, rpm, t, q, f):
    # Use the second turn after initialization. Angle zero is the cam nose in the paper.
    phi = t * rpm * 6.0 - 540.0
    grid = np.arange(-180, 181, dtype=float)
    if phi[-1] < 179.999 or np.min(f[t >= 60 / rpm]) < 0 or not np.isfinite(f).all():
        raise ValueError(f"Incomplete cam run: {label}")
    pos, force = [np.interp(grid, phi, a) for a in [q, f]]
    if not 0.0035 < np.ptp(pos) < 0.0045 or np.max(force) <= 0:
        raise ValueError(
            f"Check true cam stroke and load: {label}, {np.ptp(pos)}, {max(force)}"
        )
    np.savetxt(
        w / f"{label}-{rpm}.csv",
        np.c_[grid, pos, force],
        header="angle_deg,q_m,force_N",
        comments="",
        delimiter=",",
    )
    # One horizontal source-image pixel spans 360/594 degrees in either panel.
    # Integrate the native output over its footprint and retain its extrema.
    px = 360.0 / 594.0
    centers = -180.0 + px * np.arange(1, 594)
    values = []
    for x in centers:
        lo, hi = x - 0.5 * px, x + 0.5 * px
        i, j = np.searchsorted(phi, [lo, hi])
        angles = np.r_[lo, phi[i:j], hi]
        loads = np.r_[np.interp(lo, phi, f), f[i:j], np.interp(hi, phi, f)]
        avg = np.sum(np.diff(angles) * (loads[1:] + loads[:-1]) * 0.5) / px
        values.append([x, avg, np.interp(x, phi, f), min(loads), max(loads)])
    np.savetxt(
        w / f"{label}-{rpm}-pixels.csv",
        values,
        header="angle_deg,mean_N,center_N,min_N,max_N",
        comments="",
        delimiter=",",
        fmt="%.12g",
    )


def cad(w, rpm, exe, deflection, dt):
    speed = rpm * np.pi / 30
    ramp = 0.00001
    name = "cad" if deflection == 0 else "cad-mesh-" + str(deflection)
    scene = w / f"{name}-{rpm}.scene"
    # The working point is below the follower. The ray originates at the rotating sphere centre.
    scene.write_text(
        f"""nc-contact-v2
gravity 0 0 0 1 2 1
coordinate {M} {Q0} 0 {K} {DAMP} {REST} 0
body "plate.step" 0 0 0 0 0 0 1 0 0 0 0 -1 0 0 0 1 0 0 0 1
body "cam.step" 0 0 0 0 0 1 0 0 0 0 0 -1 0 0 0 0
probe 0 1 world 0 0 0 0 0 {-E} 0 0 -1 {KC} 1 0 0 .0005 .003
drives 1 1 spin {speed} 0 {ramp}
"""
    )
    prefix = w / (scene.stem + "-raw")
    subprocess.run(
        [exe, scene, str(deflection), str(dt), str(120 / rpm + dt), "2", prefix],
        check=True,
    )
    d = np.genfromtxt(str(prefix) + ".csv", names=True, delimiter=",")
    save(w, name, rpm, d["time_s"] - 0.5 * ramp, d["q0"], d["p0_normal_N"])


def mujoco(w, rpm, n, dt, native=False, critical=False):
    import mujoco as mj

    xml = f"""<mujoco><option timestep="{dt}" gravity="0 0 0" solver="PGS" iterations="100"/>
    <asset><mesh name="cam" file="{w}/cam.obj"/><mesh name="plate" file="{w}/plate.obj"/></asset>
    <default><geom condim="1" solref="{-KC/M} {-2*np.sqrt(KC/M) if critical else -300}" solimp=".99 .99 .001"/></default><worldbody>
    <body><joint type="hinge" axis="0 1 0"/><inertial pos="0 0 0" mass="1e5" diaginertia="100 100 100"/>
    <geom type="mesh" mesh="cam" pos="0 0 {-E}"/></body>
    <body><joint type="slide" axis="0 0 1" damping="{DAMP}"/><inertial pos="0 0 0"
    mass="{M}" diaginertia=".001 .001 .001"/><geom type="mesh" mesh="plate"/></body></worldbody></mujoco>"""
    m = mj.MjModel.from_xml_string(xml)
    if native:
        m.opt.solver = mj.mjtSolver.mjSOL_NEWTON
        m.opt.ccd_tolerance = 1e-10
    else:
        m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_NATIVECCD)
    d = mj.MjData(m)
    d.qpos[1] = Q0
    rows = []
    f = np.zeros(6)
    for i in range(round(120 / rpm / dt) + 1):
        t = i * dt
        d.qpos[0] = t * rpm * np.pi / 30
        d.qvel[0] = rpm * np.pi / 30
        q = d.qpos[1]
        d.qfrc_applied[1] = -K * (q - REST)
        mj.mj_step(m, d)
        if i % 2 == 0:
            normal = 0.0
            for j, c in enumerate(d.contact):
                if c.efc_address >= 0:
                    mj.mj_contactForce(m, d, j, f)
                    normal += f[0] * abs(c.frame[2])
            if abs(normal - d.qfrc_constraint[1]) > 1e-5 * max(1.0, normal):
                raise ValueError(
                    "MuJoCo contact forces disagree with follower reaction"
                )
            rows.append((t, q, normal))
    if any(a.number for a in d.warning):
        raise ValueError("MuJoCo warnings during cam cycle")
    save(
        w,
        f"mujoco-{'native-' if native else ''}{'critical-' if critical else ''}{n}",
        rpm,
        *np.array(rows).T,
    )


def drake(w, rpm, n, dt):
    from pydrake.geometry import Convex, ProximityProperties, AddContactMaterial
    from pydrake.math import RigidTransform
    from pydrake.multibody.plant import (
        AddMultibodyPlantSceneGraph,
        ContactModel,
        CoulombFriction,
    )
    from pydrake.multibody.tree import (
        SpatialInertia,
        UnitInertia,
        RevoluteJoint,
        PrismaticJoint,
    )
    from pydrake.systems.analysis import Simulator
    from pydrake.systems.framework import DiagramBuilder

    b = DiagramBuilder()
    p, _ = AddMultibodyPlantSceneGraph(b, time_step=dt)
    p.mutable_gravity_field().set_gravity_vector(np.zeros(3))
    p.set_contact_model(ContactModel.kPoint)
    for name, axis, cls, mass in [
        ("cam", [0, 1, 0], RevoluteJoint, 1e5),
        ("plate", [0, 0, 1], PrismaticJoint, M),
    ]:
        body = p.AddRigidBody(
            name, SpatialInertia(mass, np.zeros(3), UnitInertia(0.001, 0.001, 0.001))
        )
        p.AddJoint(cls(name + "guide", p.world_frame(), body.body_frame(), axis))
        props = ProximityProperties()
        AddContactMaterial(
            point_stiffness=2 * KC, friction=CoulombFriction(0, 0), properties=props
        )
        props.AddProperty("material", "relaxation_time", dt)
        p.RegisterCollisionGeometry(
            body,
            RigidTransform([0, 0, -E if name == "cam" else 0.0]),
            Convex(str(w / (name + ".obj"))),
            name,
            props,
        )
    p.Finalize()
    sys = b.Build()
    sim = Simulator(sys)
    ctx = p.GetMyMutableContextFromRoot(sim.get_mutable_context())
    p.SetPositions(ctx, [0.0, Q0])
    omega = rpm * np.pi / 30
    rows = []
    for i in range(round(120 / rpm / dt) + 1):
        t = i * dt
        q = p.GetPositions(ctx)[1]
        v = p.GetVelocities(ctx)[1]
        p.SetPositions(ctx, [omega * t, q])
        p.SetVelocities(ctx, [omega, v])
        p.get_applied_generalized_force_input_port().FixValue(
            ctx, [0.0, -K * (q - REST) - DAMP * v]
        )
        sim.AdvanceTo((i + 1) * dt)
        if i % 2 == 0:
            report = p.get_contact_results_output_port().Eval(ctx)
            normal = sum(
                abs(report.point_pair_contact_info(j).contact_force()[2])
                for j in range(report.num_point_pair_contacts())
            )
            rows.append((t, q, normal))
    save(w, f"drake-{n}", rpm, *np.array(rows).T)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("engine", choices=["prepare", "cad", "mujoco", "drake", "recurdyn"])
    p.add_argument("work", type=Path)
    p.add_argument("--exe", type=Path)
    p.add_argument(
        "--deflection",
        type=float,
        default=0.0,
        help="CAD tessellation tolerance in metres; 0 selects STEP",
    )
    p.add_argument("--segments", type=int, default=64)
    p.add_argument(
        "--native-ccd", action="store_true", help="MuJoCo Newton and native CCD control"
    )
    p.add_argument(
        "--critical", action="store_true", help="MuJoCo nominal critical normal damping"
    )
    p.add_argument("--dt", type=float, default=DT)
    p.add_argument("--rpm", nargs="+", type=int, default=[6, 60], choices=[6, 60])
    a = p.parse_args()
    require_site(a.engine)
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if a.engine == "prepare":
        prepare(work)
    elif a.engine == "recurdyn":
        from ciulli_recurdyn import run, local_recurdyn_slot

        with local_recurdyn_slot():
            for rpm in a.rpm:
                run(work, rpm, a.dt)
    else:
        if a.engine != "cad":
            mesh(work, a.segments)
        for rpm in a.rpm:
            if a.engine == "cad":
                cad(work, rpm, a.exe, a.deflection, a.dt)
            elif a.engine == "mujoco":
                mujoco(work, rpm, a.segments, a.dt, a.native_ccd, a.critical)
            else:
                drake(work, rpm, a.segments, a.dt)
