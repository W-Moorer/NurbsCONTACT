"""Independent MuJoCo and Drake integration of a freely moving faceted wrist pin."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import require_site
from time import perf_counter
import numpy as np
from model import *


def mujoco_run(dt,n,contact="matched"):
    require_site("mujoco")
    import mujoco as mj
    from scipy.spatial.transform import Rotation
    tick=perf_counter();pin,_,cells=meshes(n);assets={"pin.obj":obj(pin)}
    names=[];ground=[]
    for b,ring in enumerate(cells):
        for i,cell in enumerate(ring):
            name=f"r{b}_{i}";names.append(name);assets[name+".obj"]=obj(cell)
            ground.append(f'<geom name="{name}" type="mesh" mesh="{name}"/>')
    material=('margin=".000002" gap=".01"' if contact=="matched" else
              f'margin="0" solref="{-K/MASS} -1" solimp=".99 .99 .001 .5 2"')
    xml=f'''<mujoco><compiler angle="radian"/><option gravity="0 0 0" timestep="{dt}" integrator="RK4"/>
    <default><geom friction="0 0 0" condim="1" {material}/></default>
    <asset>{''.join(f'<mesh name="{Path(a).stem}" file="{a}"/>' for a in assets)}</asset>
    <worldbody>{''.join(ground)}<body name="wrist"><freejoint/><inertial pos="{vec(COM)}" mass="{MASS}" diaginertia="{vec(INERTIA)}"/>
    <geom type="mesh" mesh="pin" name="pin"/></body></worldbody></mujoco>'''
    endprep=perf_counter();m=mj.MjModel.from_xml_string(xml,assets);d=mj.MjData(m)
    id_to_b={m.geom(name).id:int(name[1]) for name in names};pin_id=m.geom("pin").id
    bid=m.body("wrist").id;last=np.zeros(2)
    def forces(model,data):
        A=data.xmat[bid].reshape(3,3);com=data.xipos[bid];F,p=loading(data.time,com,A)
        T=np.cross(p-com,F);deep=[None,None];last[:]=0
        if contact=="constraint":
            data.xfrc_applied[bid]=np.r_[F,T]
            return
        for c in data.contact:
            if c.dist>=0 or pin_id not in c.geom:continue
            i,j=c.geom
            b=id_to_b[j if i==pin_id else i]
            if deep[b] is None or c.dist<deep[b][0]:
                deep[b]=(float(c.dist),c.frame[:3].copy()*(-1 if i==pin_id else 1),c.pos.copy())
        for b,hit in enumerate(deep):
            if hit is None:continue
            dist,normal,pos=hit;f=-K*dist*normal;F+=f;T+=np.cross(pos-com,f);last[b]=f[0]
        data.xfrc_applied[bid]=np.r_[F,T]
    old=mj.get_mjcb_control()
    mj.set_mjcb_control(forces);setup=perf_counter();rows=[]
    try:
        steps=round(DURATION/dt);stride=round(OUTPUT/dt)
        for i in range(steps+1):
            if i%stride==0:
                mj.mj_forward(m,d)
                if abs(d.time-i*dt)>1e-10: raise ValueError("MuJoCo clock reset")
                if contact=="constraint":
                    last.fill(0.)
                    wrench=np.zeros(6)
                    for j,c in enumerate(d.contact):
                        if c.efc_address<0 or pin_id not in c.geom: continue
                        ia,ib=c.geom
                        mj.mj_contactForce(m,d,j,wrench)
                        f=c.frame.reshape(3,3).T@wrench[:3]
                        bearing=id_to_b[ia if ib==pin_id else ib]
                        last[bearing]+=f[0] if ib==pin_id else -f[0]
                rot=Rotation.from_matrix(d.xmat[bid].reshape(3,3))
                rows.append(record(d.time,d.xipos[bid],rot,last))
            if i<steps:mj.mj_step(m,d)
    finally:mj.set_mjcb_control(old)
    if any(w.number for w in d.warning): raise ValueError("MuJoCo reported integration warnings")
    return np.array(rows),{"preprocessing_s":endprep-tick,"model_initialization_s":setup-endprep,
        "integration_s":perf_counter()-setup,"engine_version":mj.__version__,"model_xml":xml,"contact_law":contact}


def vec(p):return " ".join(str(float(x)) for x in p)


def drake_run(dt,n):
    require_site("drake")
    from pydrake.common.value import AbstractValue
    from pydrake.geometry import AddContactMaterial, Convex, ProximityProperties
    from pydrake.math import RigidTransform,RotationMatrix
    from pydrake.common.eigen_geometry import Quaternion
    from pydrake.multibody.math import SpatialForce
    from pydrake.multibody.plant import AddMultibodyPlantSceneGraph,ContactModel,CoulombFriction,ExternallyAppliedSpatialForce
    from pydrake.multibody.tree import SpatialInertia,UnitInertia
    from pydrake.systems.analysis import Simulator,ResetIntegratorFromFlags
    from pydrake.systems.framework import DiagramBuilder,LeafSystem
    from importlib.metadata import version
    tick=perf_counter();pin,_,cells=meshes(n);folder=BUILD/f"mesh-{n}";folder.mkdir(parents=True,exist_ok=True)
    paths={}
    for key,shape in [("pin",pin)]+[(f"r{b}_{i}",cell) for b,row in enumerate(cells) for i,cell in enumerate(row)]:
        paths[key]=folder/(key+".obj");paths[key].write_bytes(obj(shape))
    init=perf_counter();builder=DiagramBuilder();plant,_=AddMultibodyPlantSceneGraph(builder,0.)
    plant.mutable_gravity_field().set_gravity_vector([0,0,0]);plant.set_contact_model(ContactModel.kPoint)
    body=plant.AddRigidBody("wrist",SpatialInertia(MASS,[0,0,0],UnitInertia(*(INERTIA/MASS))))
    props=ProximityProperties();AddContactMaterial(dissipation=0.,point_stiffness=2*K,friction=CoulombFriction(0.,0.),properties=props)
    for key,path in paths.items():
        plant.RegisterCollisionGeometry(body if key=="pin" else plant.world_body(),
            RigidTransform(-COM) if key=="pin" else RigidTransform(),Convex(str(path)),key,props)
    plant.Finalize()
    class Load(LeafSystem):
        def __init__(self):
            super().__init__();self.state=self.DeclareVectorInputPort("free state",13)
            self.DeclareAbstractOutputPort("tool load",lambda:AbstractValue.Make([ExternallyAppliedSpatialForce()]),self.calc,
                {self.state.ticket(),self.time_ticket()})
        def calc(self,c,out):
            s=self.state.Eval(c);rot=RotationMatrix(Quaternion(s[:4]/np.linalg.norm(s[:4])))
            F,_=loading(c.get_time(),s[4:7],rot.matrix());w=ExternallyAppliedSpatialForce()
            w.body_index=body.index();w.p_BoBq_B=PULL-COM;w.F_Bq_W=SpatialForce(tau=np.zeros(3),f=F)
            out.set_value([w])
    system=builder.AddSystem(Load());builder.Connect(plant.get_state_output_port(),system.get_input_port())
    builder.Connect(system.get_output_port(),plant.get_applied_spatial_force_input_port())
    diagram=builder.Build();s=Simulator(diagram)
    pc=plant.GetMyMutableContextFromRoot(s.get_mutable_context());plant.SetFreeBodyPose(pc,body,RigidTransform(COM))
    integ=ResetIntegratorFromFlags(s,"runge_kutta3",dt);integ.set_fixed_step_mode(True);s.Initialize()
    setup=perf_counter();rows=[]
    for t in np.linspace(0,DURATION,1+round(DURATION/OUTPUT)):
        s.AdvanceTo(t);pose=body.EvalPoseInWorld(pc);rot=pose.rotation()
        works=plant.get_contact_results_output_port().Eval(pc);reaction=np.zeros(2)
        for j in range(works.num_point_pair_contacts()):
            c=works.point_pair_contact_info(j);sign=1 if c.bodyB_index()==body.index() else -1
            reaction[int(c.contact_point()[2]>0)]+=sign*c.contact_force()[0]
        tip=pose.translation()+rot.matrix()@(TOOL-COM);q=rot.ToQuaternion().wxyz()
        rows.append([t,*((tip-TOOL)*1e3),*reaction,*pose.translation(),*q[1:],q[0]])
    return np.array(rows),{"preprocessing_s":init-tick,"model_initialization_s":setup-init,
        "integration_s":perf_counter()-setup,"engine_version":version("drake")}
