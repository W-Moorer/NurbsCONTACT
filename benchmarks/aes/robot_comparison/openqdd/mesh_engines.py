"""Run MuJoCo rigid flexes or Drake hydroelastic meshes on the same locked-carrier drive."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import require_site

if __name__ == "__main__":
    require_site("mujoco")

import argparse
import json
import math
from time import perf_counter
from xml.etree import ElementTree as ET

import numpy as np


def numbers(a):
    return " ".join(f"{float(v):.12g}" for v in np.ravel(a))


def drive(cfg,t):
    return cfg["motor_amplitude_Nm"]*math.sin(2*math.pi*t/cfg["period_s"])


def common(cfg):
    return round(cfg["duration_s"]/cfg["dt_s"]),np.array([b["center_m"] for b in cfg["bodies"]])


def mujoco(path,cfg,solver="Newton",integrator="implicitfast",collision="flex",timeconst=.0005,frame="pitch"):
    require_site("mujoco")
    import mujoco as mj
    start=perf_counter()
    steps,ctr=common(cfg)
    root=ET.Element("mujoco")
    ET.SubElement(root,"compiler",fusestatic="false")
    ET.SubElement(root,"size",memory="256M")
    ET.SubElement(root,"option",timestep=str(cfg["dt_s"]),gravity="0 0 0",integrator=integrator,
                  solver=solver,iterations="80",tolerance="1e-10")
    world=ET.SubElement(root,"worldbody")
    flexes=ET.SubElement(root,"deformable") if collision=="flex" else None
    assets=ET.SubElement(root,"asset") if collision=="convex-cells" else None
    geometry_audit={}
    body_for_gear=[]
    expected_vertices=[]
    center_distance=np.linalg.norm(ctr[2]-ctr[1])
    pitch_scale=center_distance/(cfg["bodies"][1]["teeth"]+cfg["bodies"][2]["teeth"])
    for i,b in enumerate(cfg["bodies"]):
        name=b["name"]
        bodyname="world" if i==0 else name
        body=world
        offset=np.zeros(3)
        if i:
            body=ET.SubElement(world,"body",name=name,pos=numbers(ctr[i]))
            I=b["inertia_kg_m2"]
            ET.SubElement(body,"inertial",mass=str(b["mass_kg"]),pos="0 0 0",diaginertia=numbers([I]*3))
            ET.SubElement(body,"joint",name=name,type="hinge",axis="0 0 1",damping=str(cfg["shaft_damping_Nms_per_rad"]))
            if frame=="pitch":
                offset[0]=pitch_scale*b["teeth"]
                bodyname=name+"ContactFrame"
                body=ET.SubElement(body,"body",name=bodyname,pos=numbers(offset))
                ET.SubElement(body,"inertial",mass="0",pos="0 0 0",diaginertia="0 0 0")
        body_for_gear.append(bodyname)
        contact=dict(contype=str(1 if i<2 else 2),conaffinity=str(2 if i<2 else 1),
                     condim="1",solref=f"{timeconst:.12g} 1")
        if collision=="convex-cells":
            from convex_cells import convex_cells
            cells,geometry_audit[name]=convex_cells(path/(name+".vtk"),cfg["axial_levels"]-1)
            for j,vertices in enumerate(cells):
                mesh=f"{name}_{j}"
                ET.SubElement(assets,"mesh",name=mesh,vertex=numbers((vertices-offset).ravel()))
                ET.SubElement(body,"geom",type="mesh",mesh=mesh,margin=".000004",**contact)
            continue
        with np.load(path/(name+".npz")) as triangles:
            v=triangles["vertices"];f=triangles["faces"]
            expected_vertices.append(v.copy())
            flex=ET.SubElement(flexes,"flex",name=name,dim="2",radius="0.000002",body=bodyname,
                               vertex=numbers(v-offset),element=" ".join(map(str,f.ravel())))
        ET.SubElement(flex,"contact",internal="false",selfcollide="none",**contact)
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
    if not np.all(m.flex_rigid) or m.nv!=4:raise RuntimeError("Expected five rigid triangle flexes and four independent hinges")
    d=mj.MjData(m);wrench=np.zeros(6); result=[]
    ids=[mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,name) for name in body_for_gear]
    gear_by_body={bid:i for i,bid in enumerate(ids)}
    # Verify assembled inertia and rigid placement at nonzero joint angles.
    d.qpos[:]=[.031,-.017,.023,-.011]
    mj.mj_forward(m,d)
    mass=np.empty((4,4))
    mj.mj_fullM(m,mass,d.qM)
    np.testing.assert_allclose(mass,np.diag([b["inertia_kg_m2"] for b in cfg["bodies"][1:]]),rtol=1e-9,atol=1e-13)
    if collision=="flex":
        for i,vertices in enumerate(expected_vertices):
            angle=d.qpos[i-1] if i else 0.
            c,s=np.cos(angle),np.sin(angle)
            rotation=np.array([[c,-s,0],[s,c,0],[0,0,1]])
            start_vertex=m.flex_vertadr[i]
            np.testing.assert_allclose(d.flexvert_xpos[start_vertex:start_vertex+len(vertices)],vertices@rotation.T+ctr[i],atol=2e-11,rtol=0)
    mj.mj_resetData(m,d)
    setup=perf_counter()-start
    integrate=extract=0.; peak_contacts=0
    for k in range(steps+1):
        tic=perf_counter();t=k*cfg["dt_s"]
        if abs(d.time-t)>3e-11:
            raise RuntimeError(f"MuJoCo clock reset: expected {t:.12g} s, got {d.time:.12g} s; "
                               f"last sample {result[-1] if result else None}; peak contacts {peak_contacts}")
        d.qfrc_applied[:]=[drive(cfg,t),0,0,0]
        mj.mj_forward(m,d)
        branch=np.zeros(3)
        for j,c in enumerate(d.contact):
            if c.efc_address<0:continue
            ia,ib=(c.flex if collision=="flex" else [gear_by_body[bid] for bid in m.geom_bodyid[c.geom]])
            p=ia if ia>=2 else ib
            if p<2 or (ia>=2 and ib>=2):
                raise RuntimeError("Invalid contact between material surfaces")
            mj.mj_contactForce(m,d,j,wrench)
            # Contact frame is from first to second; transpose maps to the world basis.
            force=c.frame.reshape(3,3).T@wrench[:3]
            branch[p-2]+=np.cross(ctr[p],force if p==ib else -force)[2]
        result.append([t,drive(cfg,t),sum(branch),*branch,*d.qpos.copy()])
        peak_contacts=max(peak_contacts,d.ncon)
        extract+=perf_counter()-tic
        if k<steps:
            tic=perf_counter()
            mj.mj_step(m,d)
            integrate+=perf_counter()-tic
    warnings=[int(w.number) for w in d.warning]
    if any(warnings):
        raise RuntimeError(f"MuJoCo reported warnings {warnings}")
    return np.array(result),{"engine":"MuJoCo","version":mj.__version__,"model_setup_s":setup,"integrate_s":integrate,
                             "sample_and_contact_eval_s":extract,"peak_contact_points":peak_contacts,
                             "solver":solver,"integrator":integrator,
                             "native_contact":collision,"geometry_audit":geometry_audit,
                             "contact_frame":frame,"translation_inverse_weights":m.body_invweight0[ids,0].tolist(),
                             "contact_time_constant_s":timeconst,"surface_contact_envelope_m":.000004}


def drake(path,cfg):
    require_site("drake")
    import importlib.metadata
    from pydrake.geometry import (Mesh,ProximityProperties,GeometrySet,CollisionFilterDeclaration,AddCompliantHydroelasticProperties,
                                  AddRigidHydroelasticProperties,AddContactMaterial)
    from pydrake.multibody.plant import (AddMultibodyPlantSceneGraph,ContactModel,CoulombFriction,
                                         DiscreteContactApproximation)
    from pydrake.multibody.tree import (RevoluteJoint,SpatialInertia,UnitInertia)
    from pydrake.systems.framework import DiagramBuilder
    from pydrake.systems.analysis import Simulator
    from pydrake.math import RigidTransform
    start=perf_counter(); steps,ctr=common(cfg);builder=DiagramBuilder()
    plant,sg=AddMultibodyPlantSceneGraph(builder,cfg["dt_s"])
    plant.mutable_gravity_field().set_gravity_vector([0,0,0])
    plant.set_contact_model(ContactModel.kHydroelastic)
    plant.set_discrete_contact_approximation(DiscreteContactApproximation.kSap)
    # Query the instantaneous output port at each recorded configuration.
    plant.SetUseSampledOutputPorts(False)
    geometry={};bodies=[];joints=[]
    for i,b in enumerate(cfg["bodies"]):
        n=b["name"];prop=ProximityProperties()
        AddContactMaterial(dissipation=0.,friction=CoulombFriction(0.,0.),properties=prop)
        prop.AddProperty("material","relaxation_time",.0005)
        if i==0:
            body=plant.world_body()
        else:
            I=b["inertia_kg_m2"]/b["mass_kg"]
            body=plant.AddRigidBody(n,SpatialInertia(b["mass_kg"],[0,0,0],UnitInertia(I,I,I)))
            parent=plant.AddFrame(__import__("pydrake.multibody.tree",fromlist=["FixedOffsetFrame"]).FixedOffsetFrame(
                                     n+"Axis",plant.world_frame(),RigidTransform(ctr[i])))
            joint=plant.AddJoint(RevoluteJoint(n,parent,body.body_frame(),[0.,0.,1.],cfg["shaft_damping_Nms_per_rad"]))
            joints.append(joint)
        bodies.append(body)
        if i<2:
            AddRigidHydroelasticProperties(properties=prop)
            surf=Mesh(str((path/(n+".obj")).resolve()))
        else:
            AddCompliantHydroelasticProperties(resolution_hint=.001,hydroelastic_modulus=1.0e8,properties=prop)
            surf=Mesh(str((path/(n+".vtk")).resolve()))
        gid=plant.RegisterCollisionGeometry(body,RigidTransform(),surf,n,prop)
        geometry[gid]=i
    # The actual fixture has exactly six mating pairs: ring/sun have no direct
    # contact, and separate planets cannot touch. The broad-phase convex bounds
    # for the internal ring also contain the sun.
    collision=sg.collision_filter_manager()
    collision.Apply(CollisionFilterDeclaration().ExcludeWithin(GeometrySet(list(geometry)[:2]))
                    .ExcludeWithin(GeometrySet(list(geometry)[2:])))
    plant.Finalize();diagram=builder.Build();sim=Simulator(diagram)
    ctx=plant.GetMyMutableContextFromRoot(sim.get_mutable_context())
    port=plant.get_applied_generalized_force_input_port()
    port.FixValue(ctx,np.zeros(4))
    sim.Initialize()
    setup=perf_counter()-start;integrate=extract=0.;result=[];maxcontacts=0
    for k in range(steps+1):
        tic=perf_counter();t=k*cfg["dt_s"]
        if abs(ctx.get_time()-t)>3e-11:raise RuntimeError("Drake time mismatch")
        port.FixValue(ctx,[drive(cfg,t),0.,0.,0.])
        contacts=plant.get_contact_results_output_port().Eval(ctx)
        if contacts.num_point_pair_contacts():raise RuntimeError("Expected hydroelastic surfaces")
        branch=np.zeros(3);nh=contacts.num_hydroelastic_contacts();maxcontacts=max(maxcontacts,nh)
        for j in range(nh):
            info=contacts.hydroelastic_contact_info(j)
            surface=info.contact_surface()
            m,n=geometry[surface.id_M()],geometry[surface.id_N()]
            p=m if m>=2 else n
            if p<2 or min(m,n)>=2:raise RuntimeError("Unexpected hydroelastic contact pair")
            # F_Ac_W is the force on body A (geometry M), expressed in world coordinates.
            f=info.F_Ac_W().translational()*(1 if m==p else -1)
            branch[p-2]+=np.cross(ctr[p],f)[2]
        result.append([t,drive(cfg,t),sum(branch),*branch,*plant.GetPositions(ctx)])
        extract+=perf_counter()-tic
        if k<steps:
            tic=perf_counter();sim.AdvanceTo((k+1)*cfg["dt_s"]);integrate+=perf_counter()-tic
    return np.array(result),{"engine":"Drake","version":importlib.metadata.version("drake"),"model_setup_s":setup,
                             "integrate_s":integrate,"sample_and_contact_eval_s":extract,"peak_hydroelastic_surfaces":maxcontacts,
                             "native_contact":"SAP hydroelastic, rigid OBJ sun/ring; compliant planet tetrahedra, 100 MPa, relaxation time 0.5 ms."}


HEADER="time_s,motor_Nm,carrier_Nm,branch1_Nm,branch2_Nm,branch3_Nm,sun_rad,planet1_rad,planet2_rad,planet3_rad"


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("engine",choices=["mujoco","drake"]);p.add_argument("deck",type=Path)
    p.add_argument("--step",type=float);p.add_argument("--duration",type=float);p.add_argument("--tag",default="")
    p.add_argument("--mj-solver",choices=("PGS","Newton","CG"),default="Newton")
    p.add_argument("--mj-integrator",choices=("Euler","implicitfast"),default="implicitfast")
    p.add_argument("--mj-collision",choices=("flex","convex-cells"),default="flex")
    p.add_argument("--mj-timeconst",type=float,default=.0005)
    p.add_argument("--mj-frame",choices=("axis","pitch"),default="pitch")
    a=p.parse_args();cfg=json.loads((a.deck/"fixture.json").read_text())
    if a.step:cfg["dt_s"]=a.step
    if a.duration:cfg["duration_s"]=a.duration
    data,info=(mujoco(a.deck,cfg,a.mj_solver,a.mj_integrator,a.mj_collision,a.mj_timeconst,a.mj_frame) if a.engine=="mujoco" else drake(a.deck,cfg))
    name=a.engine+a.tag
    np.savetxt(a.deck/(name+".csv"),data,delimiter=",",header=HEADER,comments="",fmt="%.16g")
    info.update(step_s=cfg["dt_s"],duration_s=cfg["duration_s"],carrier_range_Nm=[float(min(data[:,2])),float(max(data[:,2]))])
    (a.deck/(name+".json")).write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(info),flush=True)
