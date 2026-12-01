"""Actual native contact solvers with an input OBJ for each collision body."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import require_site

if __name__ == "__main__":
    require_site("mujoco")
import argparse,json,time
from model import *


def mujoco(bias,tilt,dt):
    require_site("mujoco")
    import mujoco as mj
    wrist=Wrist(bias,tilt); st=time.perf_counter()
    assets=''.join(f'<mesh name="{n}" file="{(GEO/(n+".obj")).as_posix()}"/>' for n in ("peg","wall0","wall1","wall2","wall3"))
    walls=''.join(f'<geom name="wall{i}" type="mesh" mesh="wall{i}"/>' for i in range(4))
    # Direct stiffness and a unit impedance width approximate the nominal normal spring.
    # MuJoCo regularizes contacts in constraint coordinates, including effective mass.
    xml=f"""<mujoco><compiler angle="radian"/><option gravity="0 0 {-DRIVE/M}" timestep="{dt}" integrator="implicitfast" iterations="100" tolerance="1e-10"><flag multiccd="enable"/></option>
    <default><geom condim="3" friction="{MU} 0 0" solref="{-K/M} -1" solimp=".99 .99 .001 .5 2"/></default>
    <asset>{assets}</asset><worldbody>{walls}<body name="wrist"><freejoint/><inertial pos="0 0 0" mass="{M}" diaginertia="{I} {I} {I}"/><geom name="peg" type="mesh" mesh="peg"/></body></worldbody></mujoco>"""
    m=mj.MjModel.from_xml_string(xml);d=mj.MjData(m)
    bid=m.body("wrist").id;pid=m.geom("peg").id
    d.qpos[:]=np.r_[wrist.com,wrist.q]
    speed=np.zeros(6)
    def drive(m,d):
        mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_BODY,bid,speed,0)
        f,tau=wrist.load(d.xipos[bid],d.xmat[bid].reshape(3,3),speed[3:],speed[:3])
        d.qfrc_applied[:]=0.;mj.mj_applyFT(m,d,f,tau,d.xipos[bid],bid,d.qfrc_applied)
    old=mj.get_mjcb_control();mj.set_mjcb_control(drive);rows=[]
    initial=time.perf_counter()-st;st=time.perf_counter()
    try:
        stride=round(OUTPUT/dt);steps=round(DURATION/dt)
        for i in range(steps+1):
            if i%stride==0:
                mj.mj_forward(m,d);f=np.zeros(3);tau=np.zeros(3);n=0
                for j in range(d.ncon):
                    c=d.contact[j]
                    if pid not in c.geom:continue
                    local=np.zeros(6);mj.mj_contactForce(m,d,j,local)
                    frame=c.frame.reshape(3,3).T;sign=1. if c.geom[1]==pid else -1.
                    df=sign*frame@local[:3]
                    f+=df;tau+=np.cross(c.pos-d.xipos[bid],df)+sign*frame@local[3:];n+=1
                rows.append(obs(float(d.time),d.qpos[:3],d.qpos[3:],f,tau,n))
            if i<steps: mj.mj_step(m,d)
    finally:mj.set_mjcb_control(old)
    return np.array(rows),dict(engine="MuJoCo "+mj.__version__,model_initialization_s=initial,
        dynamics_and_observation_s=time.perf_counter()-st,contact="native mesh convex GJK / Newton constraint, multiccd enabled",steps=steps)


def drake(bias,tilt,dt):
    require_site("drake")
    from importlib.metadata import version
    from pydrake.common.value import AbstractValue
    from pydrake.geometry import AddContactMaterial,Convex,ProximityProperties
    from pydrake.math import RigidTransform
    from pydrake.multibody.math import SpatialForce
    from pydrake.multibody.plant import AddMultibodyPlantSceneGraph,ContactModel,CoulombFriction,ExternallyAppliedSpatialForce
    from pydrake.multibody.tree import SpatialInertia,UnitInertia
    from pydrake.systems.analysis import ResetIntegratorFromFlags,Simulator
    from pydrake.systems.framework import DiagramBuilder,LeafSystem
    wrist=Wrist(bias,tilt);st=time.perf_counter();builder=DiagramBuilder()
    plant,_=AddMultibodyPlantSceneGraph(builder,0.);plant.mutable_gravity_field().set_gravity_vector([0,0,-DRIVE/M]);plant.set_contact_model(ContactModel.kPoint)
    body=plant.AddRigidBody("wrist",SpatialInertia(M,[0.,0.,0.],UnitInertia(I/M,I/M,I/M)))
    for name in ("peg","wall0","wall1","wall2","wall3"):
        p=ProximityProperties();AddContactMaterial(0.,2*K,CoulombFriction(MU,MU),p)
        plant.RegisterCollisionGeometry(body if name=="peg" else plant.world_body(),RigidTransform(),Convex(str(GEO/(name+".obj"))),name,p)
    plant.Finalize()
    class Load(LeafSystem):
        def __init__(self):
            super().__init__();self.inp=self.DeclareVectorInputPort("x",13)
            self.DeclareAbstractOutputPort("w",lambda:AbstractValue.Make([ExternallyAppliedSpatialForce()]),self.calc)
        def calc(self,c,out):
            x=self.inp.Eval(c);f,m=wrist.load(x[4:7],rotation(x[:4]),x[10:13],x[7:10])
            w=ExternallyAppliedSpatialForce();w.body_index=body.index();w.p_BoBq_B=np.zeros(3);w.F_Bq_W=SpatialForce(tau=m,f=f);out.set_value([w])
    load=builder.AddSystem(Load());builder.Connect(plant.get_state_output_port(),load.get_input_port());builder.Connect(load.get_output_port(),plant.get_applied_spatial_force_input_port())
    dia=builder.Build();sim=Simulator(dia);ctx=plant.GetMyMutableContextFromRoot(sim.get_mutable_context());plant.SetPositions(ctx,np.r_[wrist.q,wrist.com])
    integ=ResetIntegratorFromFlags(sim,"runge_kutta2",dt);integ.set_fixed_step_mode(True);sim.Initialize();initial=time.perf_counter()-st;st=time.perf_counter();rows=[]
    for j in range(round(DURATION/OUTPUT)+1):
        if j:sim.AdvanceTo(j*OUTPUT)
        q=plant.GetPositions(ctx);contacts=plant.get_contact_results_output_port().Eval(ctx)
        f=np.zeros(3);m=np.zeros(3);n=contacts.num_point_pair_contacts()
        for i in range(n):
            info=contacts.point_pair_contact_info(i)
            df=info.contact_force()*(1. if info.bodyB_index()==body.index() else -1.)
            f+=df;m+=np.cross(info.contact_point()-q[4:7],df)
        rows.append(obs(j*OUTPUT,q[4:7],q[:4],f,m,n))
    return np.asarray(rows),dict(engine="Drake "+version("drake"),model_initialization_s=initial,dynamics_and_observation_s=time.perf_counter()-st,
        contact="native kPoint, four convex meshes for the holed board, RK2",steps=integ.get_num_steps_taken())


def save(path,arr,log):
    st=time.perf_counter();path.parent.mkdir(exist_ok=True,parents=True)
    np.savetxt(path,arr,fmt="%.16g",delimiter=",",comments="",header=",".join(COLUMNS))
    log["trace_export_s"]=time.perf_counter()-st
    path.with_suffix(".json").write_text(json.dumps(dict(**log,**summary(arr)),indent=2)+"\n")
    print(path.name,summary(arr),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("engine",choices=["mujoco","drake"]);p.add_argument("bias",type=float);p.add_argument("tilt",type=float);p.add_argument("dt",type=float);p.add_argument("out",type=Path)
    a=p.parse_args();arr,log=globals()[a.engine](a.bias,a.tilt,a.dt);save(a.out,arr,log)
