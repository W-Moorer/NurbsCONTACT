"""Same per-bearing normal law, with Drake's mesh detector and rigid-body integrator."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import require_site
from time import perf_counter
from importlib.metadata import version
from model import *


def run(dt,n):
    require_site("drake")
    from pydrake.common.value import AbstractValue
    from pydrake.common.eigen_geometry import Quaternion
    from pydrake.geometry import SceneGraph,GeometryFrame,GeometryInstance,Convex,ProximityProperties,FramePoseVector
    from pydrake.math import RigidTransform,RotationMatrix
    from pydrake.multibody.plant import MultibodyPlant,ExternallyAppliedSpatialForce
    from pydrake.multibody.math import SpatialForce
    from pydrake.multibody.tree import SpatialInertia,UnitInertia
    from pydrake.systems.analysis import Simulator,ResetIntegratorFromFlags
    from pydrake.systems.framework import LeafSystem,DiagramBuilder
    start=perf_counter();pin,_,cells=meshes(n);folder=BUILD/f"region-{n}";folder.mkdir(exist_ok=True)
    entries=[("pin",pin)]+[(f"r{i}_{j}",s) for i,r in enumerate(cells) for j,s in enumerate(r)]
    for name,shape in entries:(folder/(name+".obj")).write_bytes(obj(shape))
    initialized=perf_counter();b=DiagramBuilder();plant=b.AddSystem(MultibodyPlant(0.0))
    plant.mutable_gravity_field().set_gravity_vector([0.,0.,0.])
    body=plant.AddRigidBody("wrist",SpatialInertia(MASS,[0,0,0],UnitInertia(*(INERTIA/MASS))));plant.Finalize()
    sg=b.AddSystem(SceneGraph());sid=sg.RegisterSource("wrist contact");fid=sg.RegisterFrame(sid,GeometryFrame("pin frame"))
    ids={}
    for name,_ in entries:
        inst=GeometryInstance(RigidTransform(-COM) if name=="pin" else RigidTransform(),Convex(str(folder/(name+".obj"))),name)
        inst.set_proximity_properties(ProximityProperties())
        gid=sg.RegisterGeometry(sid,fid,inst) if name=="pin" else sg.RegisterAnchoredGeometry(sid,inst)
        if name=="pin":pin_id=gid
        else:ids[gid]=int(name[1])
    class PoseInput(LeafSystem):
        def __init__(self):
            super().__init__();self.s=self.DeclareVectorInputPort("state",13)
            self.DeclareAbstractOutputPort("body pose",lambda:AbstractValue.Make(FramePoseVector()),self.calc)
        def calc(self,c,out):
            s=self.s.Eval(c);x=FramePoseVector();x.set_value(fid,RigidTransform(Quaternion(s[:4]/np.linalg.norm(s[:4])),s[4:7]));out.set_value(x)
    def collision(query):
        best=[None,None]
        for h in query.ComputePointPairPenetration():
            if h.id_A!=pin_id and h.id_B!=pin_id:continue
            moving_a=h.id_A==pin_id;i=ids[h.id_B if moving_a else h.id_A]
            if best[i] is None or h.depth>best[i][0]:
                best[i]=(h.depth,np.array(h.nhat_BA_W)*(1 if moving_a else -1),(h.p_WCa+h.p_WCb)/2)
        return best
    class Loads(LeafSystem):
        def __init__(self):
            super().__init__();self.s=self.DeclareVectorInputPort("position and velocity",13)
            self.g=self.DeclareAbstractInputPort("bearing query",sg.get_query_output_port().Allocate())
            self.DeclareAbstractOutputPort("applied loads",lambda:AbstractValue.Make([ExternallyAppliedSpatialForce()]),self.calc)
        def calc(self,c,out):
            s=self.s.Eval(c);R=RotationMatrix(Quaternion(s[:4]/np.linalg.norm(s[:4]))).matrix()
            F,p=loading(c.get_time(),s[4:7],R);T=np.cross(p-s[4:7],F)
            for h in collision(self.g.Eval(c)):
                if h is not None:
                    f=K*h[0]*h[1];F+=f;T+=np.cross(h[2]-s[4:7],f)
            w=ExternallyAppliedSpatialForce();w.body_index=body.index();w.F_Bq_W=SpatialForce(tau=T,f=F);out.set_value([w])
    pose=b.AddSystem(PoseInput());load=b.AddSystem(Loads())
    b.Connect(plant.get_state_output_port(),pose.s);b.Connect(plant.get_state_output_port(),load.s)
    b.Connect(pose.get_output_port(),sg.get_source_pose_port(sid));b.Connect(sg.get_query_output_port(),load.g)
    b.Connect(load.get_output_port(),plant.get_applied_spatial_force_input_port())
    diagram=b.Build();sim=Simulator(diagram);pc=plant.GetMyMutableContextFromRoot(sim.get_mutable_context())
    plant.SetFreeBodyPose(pc,body,RigidTransform(COM));gc=sg.GetMyContextFromRoot(sim.get_context())
    integ=ResetIntegratorFromFlags(sim,"runge_kutta3",dt);integ.set_fixed_step_mode(True);sim.Initialize()
    begin=perf_counter();rows=[]
    for t in np.linspace(0,DURATION,round(DURATION/OUTPUT)+1):
        sim.AdvanceTo(t);X=body.EvalPoseInWorld(pc);R=X.rotation();p=X.translation();q=R.ToQuaternion().wxyz()
        rx=[K*h[0]*h[1][0] if h is not None else 0. for h in collision(sg.get_query_output_port().Eval(gc))]
        rows.append([t,*((p+R.matrix()@(TOOL-COM)-TOOL)*1000),*rx,*p,*q[1:],q[0]])
    return np.array(rows),{"preprocessing_s":initialized-start,"model_initialization_s":begin-initialized,
                               "integration_s":perf_counter()-begin,"engine_version":version("drake")}
