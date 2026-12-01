"""Drake's native mesh contact for MIT rect1 trajectories."""
import numpy as np
from push import DT, MASS, IZ, FLOOR_MU, TIP_MU, SUPPORT, tip, save


def drake(work,key,x,pads=False):
    from pydrake.geometry import Convex, CollisionFilterDeclaration, GeometrySet, ProximityProperties, AddContactMaterial
    from pydrake.math import RigidTransform
    from pydrake.multibody.plant import AddMultibodyPlantSceneGraph, ContactModel, CoulombFriction
    from pydrake.multibody.tree import SpatialInertia, UnitInertia, PrismaticJoint, RevoluteJoint
    from pydrake.systems.analysis import Simulator
    from pydrake.systems.framework import DiagramBuilder
    builder=DiagramBuilder()
    p,sg=AddMultibodyPlantSceneGraph(builder,time_step=DT)
    p.set_contact_model(ContactModel.kPoint)
    ids=[]
    movements=[]
    distal=[]
    for name,axes in [("floor",[]),("block",[0,1,2,3]),("tip",[0,1])]:
        parent=p.world_body()
        joints=[]
        for i,j in enumerate(axes):
            mass=(MASS if name=="block" else 1e6) if i==len(axes)-1 else 1e-10
            inertia=UnitInertia(.00058/MASS,.00058/MASS,IZ/MASS)
            part=p.AddRigidBody(name+str(i),SpatialInertia(mass,np.zeros(3),inertia))
            cls=RevoluteJoint if j==3 else PrismaticJoint
            joint=p.AddJoint(cls(name+"_j"+str(i),parent.body_frame(),part.body_frame(),np.eye(3)[min(j,2)]))
            parent=part
            joints.append(joint)
        if joints:
            movements.append(joints)
        fr=FLOOR_MU if name!="tip" else TIP_MU*FLOOR_MU/(2*FLOOR_MU-TIP_MU)
        props=ProximityProperties()
        AddContactMaterial(point_stiffness=2e6 if name!="tip" else 1/(1e-5-1/2e6),
                           friction=CoulombFriction(fr,fr),properties=props)
        props.AddProperty("material","relaxation_time",.0005)
        pose=RigidTransform([0,0,.0065]) if name=="tip" else RigidTransform()
        ids.append(p.RegisterCollisionGeometry(parent,pose,Convex(str(work/(name+".obj"))),name,props))
        if pads and name=="block":
            pad_ids=[p.RegisterCollisionGeometry(parent,RigidTransform([a,b,-.0065]),
                     Convex(str(work/"pad.obj")),f"pad{i}",props)
                     for i,(a,b) in enumerate((a,b) for a in (-SUPPORT,SUPPORT) for b in (-SUPPORT,SUPPORT))]
        distal.append(parent)
    sg.collision_filter_manager().Apply(CollisionFilterDeclaration().ExcludeBetween(GeometrySet([ids[0]]),GeometrySet([ids[2]])))
    if pads:
        sg.collision_filter_manager().Apply(CollisionFilterDeclaration()
             .ExcludeBetween(GeometrySet([ids[0]]),GeometrySet([ids[1]]))
             .ExcludeBetween(GeometrySet(pad_ids),GeometrySet([ids[2]])))
    p.Finalize()
    diagram=builder.Build()
    sim=Simulator(diagram)
    ctx=p.GetMyMutableContextFromRoot(sim.get_mutable_context())
    block,rod=[[j.position_start() for j in joints] for joints in movements]
    q=np.zeros(p.num_positions())
    q[block[2]]=.0065
    p.SetPositions(ctx,q)
    contact=p.get_contact_results_output_port()
    rows=[]
    for i in range(round(x["end"]/DT)+1):
        tm=i*DT
        q=p.GetPositions(ctx).copy()
        v=p.GetVelocities(ctx).copy()
        q[rod],v[rod]=tip(x,tm)
        p.SetPositions(ctx,q)
        p.SetVelocities(ctx,v)
        sim.AdvanceTo((i+1)*DT)
        force=np.zeros(3)
        report=contact.Eval(ctx)
        for j in range(report.num_point_pair_contacts()):
            info=report.point_pair_contact_info(j)
            if info.bodyB_index()==distal[2].index():
                force+=info.contact_force()
            elif info.bodyA_index()==distal[2].index():
                force-=info.contact_force()
        rows.append([tm,*q[block[:2]],q[block[3]],np.linalg.norm(force[:2])])
    a=np.array(rows)
    save(work/(key+"-drake.csv"),a[:,0],a[:,1:3],a[:,3],a[:,4])
