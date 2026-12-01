"""Run mesh-based impacts with native contact (--builtin) or a shared force law."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
from scipy.spatial import ConvexHull
from impact import ROOT, cases, save_trace

sys.path.insert(0, str(ROOT / "benchmarks/aes/robot_comparison"))
from execution_site import require_site


def write_mesh(path, vertices):
    hull = ConvexHull(vertices)
    center = np.mean(vertices, axis=0)
    with path.open("w") as f:
        for x, y, z in vertices:
            f.write(f"v {x:.14g} {y:.14g} {z:.14g}\n")
        for triangle in hull.simplices:
            i, j, k = triangle
            a, b, c = vertices[triangle]
            if np.dot(np.cross(b-a, c-a), a-center) < 0:
                j, k = k, j
            f.write(f"f {i+1} {j+1} {k+1}\n")


def meshes(folder, r):
    # Poles are vertices. Axial support is precisely r at either pole.
    phi = 2*np.pi*np.arange(24)/24
    verts = [[0., 0., r], [0., 0., -r]]
    for theta in np.pi*np.arange(1, 12)/12:
        verts.extend(r*np.column_stack((np.sin(theta)*np.cos(phi),
                                        np.sin(theta)*np.sin(phi), np.full(24, np.cos(theta)))))
    write_mesh(folder / "ball.obj", np.array(verts))
    write_mesh(folder / "plate.obj", np.array([[x,y,z] for x in [-.39,.39]
               for y in [-.03,.03] for z in [-.0278,0.]]))


def normal(x, gap, speed):
    if gap >= 0:
        return 0.
    return max(0., x["k"]*(-gap)**x["exponent"] - x["c"]*speed)


def stiffness(x):
    m = 1/(1/x["ball"]+1/x["beam"]) if x["beam"] else x["ball"]
    # Fixed 2 m/s reference for the steel series, independent of measured durations.
    depth = ((x["exponent"]+1)*m*2.**2/(2*x["k"]))**(1/(x["exponent"]+1))
    return m, x["k"]*depth**(x["exponent"]-1)


def run_mujoco(x, folder, builtin):
    import mujoco as mj
    joint = '<joint type="slide" axis="0 0 1"/>'
    def inertia(m):
        return f'<inertial pos="0 0 0" mass="{m}" diaginertia=".001 .001 .001"/>'
    plate = '<geom type="mesh" mesh="plate" name="plate"/>'
    if x["beam"]:
        plate = '<body>'+joint+inertia(x["beam"])+plate+'</body>'
    m_eff, k = stiffness(x)
    contact = (f'condim="1" solref="{-k/m_eff} {-max(x["c"]/m_eff,1e-8)}" solimp=".99 .99 .001"'
               if builtin else 'contype="0" conaffinity="0"')
    xml = f'''<mujoco><option timestep="{x["dt"]}" gravity="0 0 0" integrator="Euler"/>
    <default><geom {contact}/></default>
    <asset><mesh name="ball" file="{folder}/ball.obj"/><mesh name="plate" file="{folder}/plate.obj"/></asset>
    <worldbody>{plate}<body>{joint}{inertia(x["ball"])}
    <geom type="mesh" mesh="ball" name="ball"/></body></worldbody></mujoco>'''
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    d.qpos[-1] = x["radius"]+x["gap"]
    d.qvel[-1] = x["velocity"]
    a, b = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, n) for n in ("plate", "ball")]
    verts=[]
    for geom in (a,b):
        mesh=m.geom_dataid[geom]
        start=m.mesh_vertadr[mesh]
        verts.append(m.mesh_vert[start:start+m.mesh_vertnum[mesh]])
    rows = []
    for i in range(round(x["end"]/x["dt"])+1):
        mj.mj_forward(m, d)
        # A separating-axis support query on the two actual meshes is exact for
        # these guided vertical motions, since the pole stays inside the plate.
        # It also avoids treating a GJK/EPA degeneracy as a deep impact.
        za=verts[0]@d.geom_xmat[a].reshape(3,3)[2]+d.geom_xpos[a,2]
        zb=verts[1]@d.geom_xmat[b].reshape(3,3)[2]+d.geom_xpos[b,2]
        gap = np.min(zb)-np.max(za)
        v = d.qvel[-1] - (d.qvel[0] if x["beam"] else 0.)
        f = 0. if builtin else normal(x, gap, v)
        # The experiment closes an electrical circuit at the pole. Recover its
        # separation from the body states, including under numerical penetration.
        physical_gap = d.qpos[-1] - x["radius"] - (d.qpos[0] if x["beam"] else 0.)
        rows.append([d.time, physical_gap, v])
        d.qfrc_applied[-1] = f+x["ball"]*x["gravity"]
        if x["beam"]:
            d.qfrc_applied[0] = -f-x["spring"]*d.qpos[0]
        mj.mj_step(m, d)
    if sum(w.number for w in d.warning):
        raise RuntimeError("MuJoCo simulation warning")
    return np.array(rows)


def run_drake(x, folder, builtin):
    from pydrake.geometry import Convex, CollisionFilterDeclaration, GeometrySet, ProximityProperties, AddContactMaterial
    from pydrake.math import RigidTransform
    from pydrake.multibody.plant import AddMultibodyPlantSceneGraph, CoulombFriction, ContactModel, DiscreteContactApproximation
    from pydrake.multibody.tree import PrismaticJoint, SpatialInertia, UnitInertia
    from pydrake.systems.analysis import Simulator
    from pydrake.systems.framework import DiagramBuilder
    builder = DiagramBuilder()
    p, sg = AddMultibodyPlantSceneGraph(builder, time_step=x["dt"])
    p.mutable_gravity_field().set_gravity_vector([0.,0.,0.])
    p.set_contact_model(ContactModel.kPoint)
    p.set_discrete_contact_approximation(DiscreteContactApproximation.kSap)
    _, k = stiffness(x)
    ids = []
    for label, mass in [("plate", x["beam"]), ("ball", x["ball"])]:
        body = p.world_body()
        if mass:
            body = p.AddRigidBody(label, SpatialInertia(mass, [0.,0.,0.], UnitInertia.SolidSphere(.02)))
            p.AddJoint(PrismaticJoint(label+"_z", p.world_frame(), body.body_frame(), [0.,0.,1.]))
        props = ProximityProperties()
        AddContactMaterial(dissipation=0., point_stiffness=2*k, friction=CoulombFriction(0.,0.), properties=props)
        props.AddProperty("material", "relaxation_time", x["c"]/(2*k))
        ids.append(p.RegisterCollisionGeometry(body, RigidTransform(),
                   Convex(str(folder/(label+".obj"))), label, props))
    # Pair-specific distance remains queryable after exclusion from the solver.
    if not builtin:
        sg.collision_filter_manager().Apply(CollisionFilterDeclaration().ExcludeBetween(
            GeometrySet([ids[0]]), GeometrySet([ids[1]])))
    p.Finalize()
    diagram = builder.Build()
    sim = Simulator(diagram)
    ctx = p.GetMyMutableContextFromRoot(sim.get_mutable_context())
    sc = sg.GetMyContextFromRoot(sim.get_context())
    q = np.zeros(p.num_positions())
    v = q.copy()
    q[-1] = x["radius"]+x["gap"]
    v[-1] = x["velocity"]
    p.SetPositions(ctx, q)
    p.SetVelocities(ctx, v)
    port = p.get_applied_generalized_force_input_port()
    port.FixValue(ctx, np.zeros_like(q))
    sim.Initialize()
    rows = []
    for i in range(round(x["end"]/x["dt"])+1):
        q, v = p.GetPositions(ctx), p.GetVelocities(ctx)
        gap = sg.get_query_output_port().Eval(sc).ComputeSignedDistancePairClosestPoints(*ids).distance
        speed = v[-1] - (v[0] if x["beam"] else 0.)
        f = 0. if builtin else normal(x, gap, speed)
        loads = [-f-x["spring"]*q[0]] if x["beam"] else []
        port.FixValue(ctx, np.array(loads+[f+x["ball"]*x["gravity"]]))
        physical_gap = q[-1] - x["radius"] - (q[0] if x["beam"] else 0.)
        rows.append([i*x["dt"], physical_gap, speed])
        sim.AdvanceTo((i+1)*x["dt"])
    return np.array(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=["mujoco", "drake"])
    p.add_argument("family", choices=["beam", "panda"])
    p.add_argument("work", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--builtin", action="store_true", help="Use each engine's native mesh contact response")
    args = p.parse_args()
    require_site(args.engine)
    with TemporaryDirectory() as temp:
        path = Path(temp)
        experiments = cases(args.family)[:args.limit]
        meshes(path, experiments[0]["radius"])
        for x in experiments:
            arr = (run_mujoco if args.engine == "mujoco" else run_drake)(x, path, args.builtin)
            t, gap, v = arr.T
            if abs(gap[0]-x["gap"]) > 1e-7 or min(gap) >= 0 or max(v) <= 0:
                raise ValueError(f"{x['key']}: invalid impact, {gap[0]}, {min(gap)}, {max(v)}")
            label = args.engine+"-native" if args.builtin else args.engine
            save_trace(args.work / label, x["key"], t, gap, v)
