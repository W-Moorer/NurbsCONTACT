"""Four-shaft NASA 28/28 rig with independent native convex-tooth mesh contact."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from impact import ROOT
sys.path.insert(0,str(ROOT/"benchmarks/aes/robot_comparison"))
from execution_site import require_site

CASES=dict(a=(2000,33.7319),b=(4000,11.4832),c=(6000,33.7319),d=(6000,67.4638))
M=np.array([2.10,.00322,.00322,7.5])*.1129848290276167
K=np.array([341.,12700.])
D=.1*np.sqrt(K/(1/M[[0,2]]+1/M[[1,3]]))
RB=.041769336993933628
DIST=.0889
KT=67.5e6
MEFF=1/(RB**2*(1/M[1]+1/M[2]))
PITCH=2*np.pi/28


def state(torque):
    q=np.zeros(4)
    q[0]=torque/K[0]
    q[2]=-(.09e-3+torque/(RB*KT))/RB
    q[3]=q[2]-torque/K[1]
    return q


def load(q,v,torque):
    spring=K*(q[[0,2]]-q[[1,3]])+D*(v[[0,2]]-v[[1,3]])
    return np.array([torque-spring[0],spring[0],-spring[1],spring[1]-torque])


def angle(side,k):
    return (np.pi if side else 0.)-PITCH/4+k*PITCH


def bins(groups, q2, totals, t):
    # Record zero load at every disengaged sample, including internal gaps.
    # The acquisition window brackets all measured Fig. 7 angles.
    center=round(q2/PITCH)
    for n in range(center-2,center+3):
        roll=np.degrees(np.tan(np.radians(20))-q2+n*PITCH)
        if 8 <= roll <= 35:
            groups[n].append((t,roll,totals.get(n%28,0.)))


def mu(mesh,rpm,torque,dt,duration):
    import mujoco as mj
    groups=defaultdict(list)
    parts=[]
    spring=KT/MEFF
    damp=.2*np.sqrt(spring)
    for i in range(4):
        side=i>=2
        geoms=''
        if i in (1,2):
            key='b' if side else 'a'
            for k in range(28):
                geoms+=f'<geom name="{key}{k}" type="mesh" mesh="{key}" axisangle="0 0 1 {angle(side,k)}"/>'
        parts.append(f'<body pos="{DIST if side else 0} 0 0"><joint type="hinge" axis="0 0 {(-1 if side else 1)}"/>'
            f'<inertial pos="0 0 0" mass="1" diaginertia="{M[i]} {M[i]} {M[i]}"/>{geoms}</body>')
    xml=f'''<mujoco><compiler angle="radian"/><option timestep="{dt}" gravity="0 0 0" solver="PGS" iterations="100" />
    <default><geom condim="1" solref="{-spring} {-damp}" solimp=".99 .99 .001"/></default>
    <asset><mesh name="a" file="{mesh}/a.obj"/><mesh name="b" file="{mesh}/b.obj"/></asset>
    <worldbody>{''.join(parts)}</worldbody></mujoco>'''
    m=mj.MjModel.from_xml_string(xml)
    # Use libccd with the as-exported full tooth width.
    m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_NATIVECCD)
    m.opt.ccd_tolerance=1e-10
    d=mj.MjData(m)
    d.qpos[:]=state(torque)
    d.qvel[:]=rpm*2*np.pi/60
    wrench=np.zeros(6)
    for i in range(round(duration/dt)):
        t=i*dt
        q2=d.qpos[2]
        d.qfrc_applied[:]=load(d.qpos,d.qvel,torque)
        mj.mj_step(m,d)
        if t<duration/2:
            continue
        residual=M*d.qacc-d.qfrc_applied-d.qfrc_constraint
        if np.max(np.abs(residual))>1e-4:
            raise ValueError(f"Native tooth force violates shaft torque balance at {t}: {residual}")
        totals=defaultdict(float)
        for j,c in enumerate(d.contact):
            if c.efc_address<0:
                continue
            gid=max(c.geom)
            if not 28<=gid<56:
                raise ValueError("Unexpected contacting tooth")
            mj.mj_contactForce(m,d,j,wrench)
            transverse=np.linalg.norm(c.frame[:2])
            if transverse>.9:
                totals[gid-28]+=wrench[0]*transverse
        bins(groups,q2,totals,t)
    if any(w.number for w in d.warning) or abs(d.time-duration)>dt*.01:
        raise ValueError("MuJoCo run incomplete")
    return groups


def drake(mesh,rpm,torque,dt,duration):
    from pydrake.geometry import Convex, ProximityProperties, AddContactMaterial
    from pydrake.math import RigidTransform, RotationMatrix
    from pydrake.multibody.plant import AddMultibodyPlantSceneGraph, ContactModel, CoulombFriction
    from pydrake.multibody.tree import SpatialInertia, UnitInertia, RevoluteJoint, FixedOffsetFrame
    from pydrake.systems.framework import DiagramBuilder
    from pydrake.systems.analysis import Simulator
    b=DiagramBuilder()
    p,_=AddMultibodyPlantSceneGraph(b,time_step=dt)
    p.set_contact_model(ContactModel.kPoint)
    p.mutable_gravity_field().set_gravity_vector(np.zeros(3))
    tooth_ids={}
    for i in range(4):
        side=i>=2
        frame=p.AddFrame(FixedOffsetFrame(f"center{i}",p.world_frame(),RigidTransform([DIST if side else 0.,0.,0.])))
        body=p.AddRigidBody(f"shaft{i}",SpatialInertia(1.,np.zeros(3),UnitInertia(M[i],M[i],M[i])))
        p.AddJoint(RevoluteJoint(f"joint{i}",frame,body.body_frame(),[0.,0.,-1. if side else 1.]))
        if i not in (1,2):
            continue
        shape=Convex(str(mesh/("b.obj" if side else "a.obj")))
        props=ProximityProperties()
        AddContactMaterial(point_stiffness=2*KT,friction=CoulombFriction(0.,0.),properties=props)
        props.AddProperty("material","relaxation_time",.1*np.sqrt(MEFF/KT))
        for k in range(28):
            x=RigidTransform(RotationMatrix.MakeZRotation(angle(side,k)))
            gid=p.RegisterCollisionGeometry(body,x,shape,f"t{i}_{k}",props)
            if side:
                tooth_ids[gid]=k
    p.Finalize()
    diagram=b.Build()
    sim=Simulator(diagram)
    ctx=p.GetMyMutableContextFromRoot(sim.get_mutable_context())
    p.SetPositions(ctx,state(torque))
    p.SetVelocities(ctx,np.full(4,rpm*2*np.pi/60))
    port=p.get_applied_generalized_force_input_port()
    contact=p.get_contact_results_output_port()
    groups=defaultdict(list)
    for i in range(round(duration/dt)):
        q=p.GetPositions(ctx).copy()
        port.FixValue(ctx,load(q,p.GetVelocities(ctx),torque))
        sim.AdvanceTo((i+1)*dt)
        if i*dt<duration/2:
            continue
        report=contact.Eval(ctx)
        totals=defaultdict(float)
        for j in range(report.num_point_pair_contacts()):
            info=report.point_pair_contact_info(j)
            pair=info.point_pair()
            k=tooth_ids[pair.id_A] if pair.id_A in tooth_ids else tooth_ids[pair.id_B]
            force=info.contact_force()
            norm=np.linalg.norm(force)
            transverse=np.linalg.norm(force[:2])
            if transverse>.9*norm:
                totals[k]+=transverse
        bins(groups,q[2],totals,i*dt)
    return groups


def wave(groups, grid, dt, duration):
    curves=[]
    for rows in groups.values():
        t,x,y=np.array(rows).T
        if min(t)<duration/2+2*dt or max(t)>duration-2*dt or len(x)<4:
            continue
        if min(x)>min(grid) or max(x)<max(grid) or max(np.diff(t))>dt*1.05:
            raise ValueError("Incomplete tooth encoder coverage")
        order=np.argsort(x)
        curves.append(np.interp(grid,x[order],y[order],left=0,right=0))
    if len(curves)<12:
        raise ValueError(f"Only {len(curves)} complete instrumented engagements")
    return np.mean(curves,axis=0),len(curves)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("engine",choices=["mujoco","drake"])
    p.add_argument("mesh",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--dt",type=float,default=5e-6)
    p.add_argument("--duration",type=float,default=.48)
    p.add_argument("--cases",default="abcd")
    a=p.parse_args()
    require_site(a.engine)
    a.output.mkdir(parents=True,exist_ok=True)
    for key in a.cases:
        obs=np.genfromtxt(ROOT/f"results/gears/experimental/measurements/nasa-7{key}.csv",names=True,delimiter=",")
        groups=(mu if a.engine=="mujoco" else drake)(a.mesh.resolve(),*CASES[key],a.dt,a.duration)
        force,n=wave(groups,obs["roll_deg"],a.dt,a.duration)
        np.savetxt(a.output/f"nasa-{key}-{a.engine}.csv",np.c_[obs["roll_deg"],force],delimiter=",",comments="",
                   header="roll_deg,force_N",fmt="%.12g")
        print(a.engine,key,n,"complete tooth engagements",flush=True)
