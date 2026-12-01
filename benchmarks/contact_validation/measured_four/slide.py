"""Replay the held-out GAUGE trials on the observed board-frame sample grid."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
from impact import VALIDATION, ROOT
from open_impact import write_mesh


def trial(record):
    key = record["key"]
    rows = (VALIDATION/"scenes"/(key+".scene")).read_text().splitlines()
    coord = np.array([list(map(float,row.split()[1:])) for row in rows if row.startswith("coordinate")])
    axes = np.array(list(map(float,[r for r in rows if r.startswith("body")][-1].split()[-12:]))).reshape(3,4)[:,1:]
    np.testing.assert_allclose(axes@axes.T,np.eye(3),atol=1e-8)
    measured = np.genfromtxt(VALIDATION/"curves"/(key+".csv"),names=True,delimiter=",")
    return key, coord[0,0], coord[:,1], coord[:,2], -9.81*axes[:,2], float(rows[-1].split()[-3]), measured


def box(size):
    return np.array([[x,y,z] for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)])*size


def mu(folder, mass, q, v, g, friction, times):
    import mujoco as mj
    dt=.0002
    grav=" ".join(map(str,g))
    joints="".join(f'<joint type="slide" axis="{row}"/>' for row in ("1 0 0","0 1 0","0 0 1"))
    model=mj.MjModel.from_xml_string(f'''<mujoco><option timestep="{dt}" gravity="{grav}" cone="elliptic"/>
      <default><geom friction="{friction} 0 0" condim="3" solref=".002 1"/></default>
      <asset><mesh name="a" file="{folder}/a.obj"/><mesh name="b" file="{folder}/b.obj"/></asset>
      <worldbody><geom type="mesh" mesh="a"/><body>{joints}
      <inertial pos="0 0 0" mass="{mass}" diaginertia=".0001 .0001 .0001"/><geom type="mesh" mesh="b"/>
      </body></worldbody></mujoco>''')
    d=mj.MjData(model)
    d.qpos[:]=q
    d.qvel[:]=v
    n=int(np.ceil(times[-1]/dt))
    rows=[d.qpos[0]]
    for _ in range(n):
        mj.mj_step(model,d)
        rows.append(d.qpos[0])
    if sum(w.number for w in d.warning):
        raise RuntimeError("MuJoCo warning")
    return np.interp(times,np.arange(n+1)*dt,rows)


def drake(folder,mass,q,v,g,friction,times):
    from pydrake.geometry import Convex, ProximityProperties, AddContactMaterial
    from pydrake.math import RigidTransform
    from pydrake.multibody.plant import AddMultibodyPlantSceneGraph, ContactModel, CoulombFriction
    from pydrake.multibody.tree import PrismaticJoint, SpatialInertia, UnitInertia
    from pydrake.systems.analysis import Simulator
    from pydrake.systems.framework import DiagramBuilder
    dt=.0002
    builder=DiagramBuilder()
    p,_=AddMultibodyPlantSceneGraph(builder,time_step=dt)
    p.set_contact_model(ContactModel.kPoint)
    p.mutable_gravity_field().set_gravity_vector(g)
    parent=p.world_body()
    for i,axis in enumerate(np.eye(3)):
        child=p.AddRigidBody(f"s{i}",SpatialInertia(mass if i==2 else 1e-10,
                              np.zeros(3),UnitInertia.SolidCube(.05)))
        p.AddJoint(PrismaticJoint(f"slide{i}",parent.body_frame(),child.body_frame(),axis))
        parent=child
    # Effective linear stiffness matches force and displacement at static support.
    load=abs(mass*g[2])
    k=load/(load/1e7)**(2/3)
    for b,name in [(p.world_body(),"a"),(parent,"b")]:
        props=ProximityProperties()
        AddContactMaterial(point_stiffness=2*k,friction=CoulombFriction(friction,friction),properties=props)
        props.AddProperty("material","relaxation_time",.001)
        p.RegisterCollisionGeometry(b,RigidTransform(),Convex(str(folder/(name+".obj"))),name,props)
    p.Finalize()
    diagram=builder.Build()
    sim=Simulator(diagram)
    ctx=p.GetMyMutableContextFromRoot(sim.get_mutable_context())
    p.SetPositions(ctx,q)
    p.SetVelocities(ctx,v)
    sim.Initialize()
    n=int(np.ceil(times[-1]/dt))
    rows=[q[0]]
    for i in range(1,n+1):
        sim.AdvanceTo(i*dt)
        rows.append(p.GetPositions(ctx)[0])
    return np.interp(times,np.arange(n+1)*dt,rows)


def commercial(key,folder,mass,q,v,g,friction,times):
    from commercial import INSTALLED, marker, native, tail
    from recurdyn_mesh import surface, solid_pair
    import trimesh
    origin=1000*q
    rows=["! GAUGE board coordinates\nPART / 1, GROUND\n, NAME = 'Ground'\n, TYPEENTITY = GENERAL",
          marker(1,"Ground.CM",1),
          f"PART / 3\n, NAME = 'Cube'\n, TYPEENTITY = GENERAL\n, MASS = {mass}\n, CM = 4\n"
          f", IP = {mass*2500/6}, {mass*2500/6}, {mass*2500/6}, 0, 0, 0\n"
          f", QG = 0, 0, 0\n, REULER = 0, 0, 0\n, VX = {1000*v[0]}\n",
          marker(4,"Cube.CM",3,*origin),"JOINT / 1\n, NAME = 'Axes'\n, I = 4\n, J = 1\n, Orientation"]
    for i,(name,sz,center,b) in enumerate([("Board",[500,150,10],np.zeros(3),1),("Block",[50]*3,origin,3)],1):
        mesh=trimesh.creation.box(extents=sz)
        rows.append(surface(i,10+i,b,name,mesh.vertices+center,mesh.faces))
    pair=solid_pair(1,"Slide",2,1,4,1,1,1e7/np.sqrt(1000),.1)
    rows += [pair.replace("KORDER = 1","KORDER = 1.5").replace("D_F_C = 0",f"D_F_C = {friction}")
             .replace("S_F_C = 0",f"S_F_C = {friction}"),
             tail("Slide",.0002).replace("IGRAV = 0, JGRAV = 0, KGRAV = 0",
                 f"IGRAV = {1000*g[0]}, JGRAV = {1000*g[1]}, KGRAV = {1000*g[2]}")]
    directory=folder/"decks"/key
    directory.mkdir(exist_ok=True,parents=True)
    y=native(INSTALLED/"Solver/RDSolverRun.exe",directory,"slide","\n".join(rows),times[-1],times[-1]/(len(times)-1))
    if abs(y["Bodies/Cube/Vel_TX"][0]*.001-v[0])>1e-7:
        raise ValueError("RecurDyn initial velocity mismatch")
    return q[0]+.001*(y["Bodies/Cube/Pos_TX"]-y["Bodies/Cube/Pos_TX"][0])


def run(args):
    trials=json.loads((VALIDATION/"summary.json").read_text())["trials"]
    selected=[r for r in trials if r["split"]=="held-out" and r["family"] in ("metal","wood","plastic")]
    if len(selected)!=44:
        raise ValueError("Wrong GAUGE subset")
    out=args.work/"slide-paired"/args.engine
    out.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        write_mesh(folder/"a.obj",box([.5,.15,.01]))
        write_mesh(folder/"b.obj",box([.05]*3))
        for r in selected[:args.limit]:
            key,m,q,v,g,f,obs=trial(r)
            ts=obs["time_s"]
            if args.engine=="cad":
                arr=np.genfromtxt(args.work/"cad"/(key+".csv"),names=True,delimiter=",")
                if ts[-1] > arr["time_s"][-1]+.00011:
                    raise ValueError("Insufficient CAD trajectory")
                predicted=np.interp(ts,arr["time_s"],arr["q0"])
            elif args.engine=="recurdyn":
                predicted=commercial(key,args.work,m,q,v,g,f,ts)
            else:
                predicted=(mu if args.engine=="mujoco" else drake)(folder,m,q,v,g,f,ts)
            if not np.all(np.isfinite(predicted)) or abs(predicted[0]-q[0])>1e-7:
                raise ValueError(key)
            np.savetxt(out/(key+".csv"),np.c_[ts,predicted],delimiter=",",header="time_s,x_m",
                       comments="",fmt="%.12g")


if __name__=="__main__":
    from execution_site import require_site, local_recurdyn_slot
    p=argparse.ArgumentParser()
    p.add_argument("engine",choices=["cad","mujoco","drake","recurdyn"])
    p.add_argument("work",type=Path)
    p.add_argument("--limit",type=int)
    a=p.parse_args()
    require_site(a.engine)
    if a.engine=="recurdyn":
        with local_recurdyn_slot():
            run(a)
    else:
        run(a)
