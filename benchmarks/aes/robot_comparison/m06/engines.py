"""Integrate the free M06 shaft coordinates with the native mesh contact of either open engine."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import require_site

if __name__ == "__main__":
    require_site("mujoco")
import argparse
import hashlib
import json
import os
import platform
import time
import xml.etree.ElementTree as ET
from importlib.metadata import version

import numpy as np


def drive_table(assembly, steps, dt):
    h=float(assembly["h"])
    t=np.arange(steps+1)*dt
    if t[-1]>(len(assembly["loads"])-1)*h+1e-12:raise ValueError("drive history exhausted")
    return np.column_stack([np.interp(t,np.arange(len(assembly["loads"]))*h,u) for u in assembly["loads"].T])


def numbers(v):
    return " ".join(format(float(x),".16g") for x in v)


def make_mujoco(geometry,folder,assembly,dt,timeconst=.00025):
    require_site("mujoco")
    import mujoco as mj
    root=ET.Element("mujoco",model="M06 four gears on three free shaft coordinates")
    ET.SubElement(root,"compiler",angle="radian")
    ET.SubElement(root,"option",timestep=str(dt),gravity="0 0 0",integrator="implicitfast",iterations="60",tolerance="1e-10")
    asset=ET.SubElement(root,"asset");world=ET.SubElement(root,"worldbody")
    bodies=[]
    for j,(inert,k,d,_) in enumerate(assembly["coord"]):
        row=assembly["bodies"][np.flatnonzero(assembly["mapping"]==j)[0]]
        body=ET.SubElement(world,"body",name=f"shaft{j}",pos=numbers(row[4:7]*.001))
        ET.SubElement(body,"inertial",pos="0 0 0",mass="1",diaginertia=numbers([inert]*3))
        ET.SubElement(body,"joint",type="hinge",axis=numbers(row[1:4]),stiffness=str(k),damping=str(d))
        bodies.append(body)
    for i,p in enumerate(geometry["parts"]):
        stage=int(p["stage"])
        j=p["shaft"]; zero=assembly["bodies"][np.flatnonzero(assembly["mapping"]==j)[0],6]
        offset=[0,0,(float(p["z_mm"])-zero)*.001]
        for k,file in enumerate(p["tooth_files"]):
            mesh=f"g{i}_{k}"
            ET.SubElement(asset,"mesh",name=mesh,file=str((folder/file).resolve()))
            # Fixed shafts have no axial displacement. A contact between different
            # axial slices can only occur on their artificial common cutting plane.
            mask=1 if stage==1 else 1<<(k+1)
            for tooth in range(int(p["teeth"])):
                angle=float(p["angle_zero_rad"])+tooth*p["pitch_angle"]
                ET.SubElement(bodies[j],"geom",name=f"{mesh}t{tooth}",type="mesh",mesh=mesh,
                    pos=numbers(offset),axisangle=numbers([0,0,1,angle]),contype=str(mask),
                    conaffinity=str(mask),condim="1",solref=f"{timeconst:.10g} 1",solimp="0.95 0.95 0.001",margin="0")
    model=mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
    return model,mj.MjData(model)


def mujoco_run(geometry,folder,assembly,steps,dt,stride,modulus,timeconst,mesh_ccd="native",mj_solver="Newton",mj_integrator="implicitfast"):
    require_site("mujoco")
    import mujoco as mj
    tic=time.perf_counter()
    model,data=make_mujoco(geometry,folder,assembly,dt,timeconst)
    model.opt.solver=getattr(mj.mjtSolver,"mjSOL_"+mj_solver.upper())
    model.opt.integrator=getattr(mj.mjtIntegrator,"mjINT_"+mj_integrator.upper())
    if mesh_ccd=="libccd":
        model.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_NATIVECCD)
    else:
        model.opt.ccd_tolerance=1e-10
        model.opt.ccd_iterations=100
    coord=assembly["coord"]
    nominal=np.array([assembly["bodies"][np.flatnonzero(assembly["mapping"]==i)[0],8] for i in range(3)])
    data.qpos[:]=coord[:,3];data.qvel[:]=nominal
    out_body=mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,"shaft2")
    drive=drive_table(assembly,steps,dt)
    output=[]
    residuals=[]
    wrench=np.empty(6)
    setup=time.perf_counter()-tic;start=time.perf_counter()
    for i in range(steps+1):
        capture=i%stride==0
        if capture:q=data.qpos.copy();v=data.qvel.copy()
        data.qfrc_applied[:]=drive[i]+(coord[:,2]+coord[:,1]*(i*dt))*nominal
        if i==steps:mj.mj_forward(model,data)
        else:mj.mj_step(model,data)
        if i<steps and abs(data.time-(i+1)*dt)>1e-9:
            raise ValueError(f"MuJoCo state reset after step {i}, at dt={dt} and solref={timeconst}")
        if capture:
            torque=data.qfrc_constraint[2]
            if i%(stride*100)==0:
                total=0.
                for j,c in enumerate(data.contact):
                    a,b=model.geom_bodyid[c.geom]
                    if c.efc_address<0 or out_body not in (a,b):continue
                    mj.mj_contactForce(model,data,j,wrench)
                    force=c.frame.reshape(3,3).T@wrench[:3]
                    total+=(1 if b==out_body else -1)*np.cross(c.pos-data.xpos[out_body],force)[2]
                residuals.append(abs(total-torque))
            output.append([i*dt,*q,*v,torque])
    elapsed=time.perf_counter()-start
    if sum(w.number for w in data.warning) or max(residuals)>1e-6:
        raise ValueError(f"MuJoCo warnings {[w.number for w in data.warning]} / torque residual {max(residuals)}")
    return output,setup,elapsed,{"mesh_geoms":model.ngeom,"wrench_vs_generalized_max_Nm":max(residuals),
        "contact":"each convex STEP tooth / helix segment; native frictionless normal constraint",
        "collision_detector":mesh_ccd,"ccd_tolerance_m":model.opt.ccd_tolerance,"ccd_iterations":model.opt.ccd_iterations,
        "solref":[timeconst,1.],"solimp":[.95,.95,.001],"integrator":mj_integrator,"solver":mj_solver,"last_clock_s":data.time}


def drake_run(geometry,folder,assembly,steps,dt,stride,modulus,timeconst,mesh_contact="hydroelastic",checkpoint=None,signature=None):
    require_site("drake")
    from pydrake.geometry import (Mesh,Convex,CollisionFilterDeclaration,GeometrySet,
        ProximityProperties,AddRigidHydroelasticProperties,AddCompliantHydroelasticProperties,AddContactMaterial)
    from pydrake.math import RigidTransform,RotationMatrix
    from pydrake.multibody.plant import AddMultibodyPlantSceneGraph,ContactModel,CoulombFriction,DiscreteContactApproximation
    from pydrake.multibody.tree import RevoluteJoint,SpatialInertia,UnitInertia,FixedOffsetFrame
    from pydrake.systems.analysis import Simulator
    from pydrake.systems.framework import DiagramBuilder
    tic=time.perf_counter()
    b=DiagramBuilder();p,scene=AddMultibodyPlantSceneGraph(b,time_step=dt)
    hydro=mesh_contact=="hydroelastic"
    p.set_contact_model(ContactModel.kHydroelastic if hydro else ContactModel.kPoint)
    p.set_discrete_contact_approximation(DiscreteContactApproximation.kSap)
    p.mutable_gravity_field().set_gravity_vector(np.zeros(3))
    coord=assembly["coord"];parts=[];nominal=[]
    for j,(inert,k,d,q0) in enumerate(coord):
        row=assembly["bodies"][np.flatnonzero(assembly["mapping"]==j)[0]]
        nominal.append(row[8])
        center=p.AddFrame(FixedOffsetFrame(f"center{j}",p.world_frame(),RigidTransform(row[4:7]*.001)))
        shaft=p.AddRigidBody(f"shaft{j}",SpatialInertia(1.,np.zeros(3),UnitInertia(inert,inert,inert)))
        p.AddJoint(RevoluteJoint(f"joint{j}",center,shaft.body_frame(),row[1:4],float(d)))
        parts.append(shaft)
    nominal=np.array(nominal); gids=[]; slabs={}
    for i,spec in enumerate(geometry["parts"]):
        j=spec["shaft"]; start_z=assembly["bodies"][np.flatnonzero(assembly["mapping"]==j)[0],6]
        pose=RigidTransform(RotationMatrix.MakeZRotation(float(spec["angle_zero_rad"])),[0.,0.,(float(spec["z_mm"])-start_z)*.001])
        if not hydro:
            for k,file in enumerate(spec["tooth_files"]):
                mesh=Convex(str((folder/file).resolve()))
                group=slabs.setdefault((int(spec["stage"]),k),[])
                for tooth in range(int(spec["teeth"])):
                    props=ProximityProperties()
                    # The combination of two equal Drake stiffnesses is half the value of either.
                    AddContactMaterial(dissipation=0.,point_stiffness=3.2e8,friction=CoulombFriction(0.,0.),properties=props)
                    rot=RigidTransform(RotationMatrix.MakeZRotation(tooth*spec["pitch_angle"]))
                    group.append(p.RegisterCollisionGeometry(parts[j],pose@rot,mesh,f"g{i}s{k}t{tooth}",props))
            continue
        props=ProximityProperties(); compliant=i in (0,2)
        if compliant:AddCompliantHydroelasticProperties(.001,modulus,props)
        else:AddRigidHydroelasticProperties(properties=props)
        AddContactMaterial(dissipation=0.5,friction=CoulombFriction(0.,0.),properties=props)
        mesh=Mesh(str((folder/(spec["name"]+(".vtk" if compliant else ".obj"))).resolve()))
        gids.append(p.RegisterCollisionGeometry(parts[j],pose,mesh,spec["name"],props))
    if not hydro:
        filt=CollisionFilterDeclaration()
        for key,left in slabs.items():
            for other,right in slabs.items():
                if key<other:filt.ExcludeBetween(GeometrySet(left),GeometrySet(right))
        scene.collision_filter_manager().Apply(filt)
    p.Finalize()
    diagram=b.Build();sim=Simulator(diagram)
    ctx=p.GetMyMutableContextFromRoot(sim.get_mutable_context())
    p.SetPositions(ctx,coord[:,3]);p.SetVelocities(ctx,nominal)
    port=p.get_applied_generalized_force_input_port()
    drive=drive_table(assembly,steps,dt)
    actual={frozenset([gids[i],gids[i+1]]) for i in (0,2)} if hydro else set()
    first=0;previous_elapsed=0.;output=[];mismatch=0.;balance=0.;counts=[0,0];restarts=0
    if checkpoint and checkpoint.is_file():
        with np.load(checkpoint,allow_pickle=False) as saved:
            if str(saved["signature"])!=signature:raise ValueError("checkpoint input mismatch")
            first=int(saved["step"]);output=saved["output"].tolist()
            p.SetPositions(ctx,saved["q"]);p.SetVelocities(ctx,saved["v"])
            sim.get_mutable_context().SetTime(first*dt)
            previous_elapsed=float(saved["elapsed"]);mismatch=float(saved["mismatch"]);balance=float(saved["balance"])
            counts=saved["counts"].tolist();restarts=int(saved["restarts"])+1
        print(f"Continuing from {first*dt:.4f} physical seconds",flush=True)
    sim.Initialize()
    setup=time.perf_counter()-tic;start=time.perf_counter()
    result_port=p.get_contact_results_output_port()
    force_port=p.get_generalized_contact_forces_output_port(parts[2].model_instance())
    # Drake's sampled results describe the impulse advancing this interval; the position
    # and velocity columns below are the pre-step state. A final interval evaluates the endpoint.
    for i in range(first,steps+1):
        t=i*dt;q=p.GetPositions(ctx).copy();v=p.GetVelocities(ctx).copy()
        if i>first and i%1000==0:
            print(f"Drake reached {t:.4f} simulated seconds",flush=True)
            if checkpoint:
                temp=checkpoint.with_suffix(".partial")
                with temp.open("wb") as f:
                    np.savez(f,step=i,q=q,v=v,output=output,elapsed=previous_elapsed+time.perf_counter()-start,
                             mismatch=mismatch,balance=balance,counts=counts,restarts=restarts,signature=signature)
                temp.replace(checkpoint)
        applied=drive[i]+coord[:,2]*nominal-coord[:,1]*(q-nominal*t)
        port.FixValue(ctx,applied)
        sim.AdvanceTo((i+1)*dt)
        if i%stride:continue
        torque=float(force_port.Eval(ctx)[2])
        output.append([t,*q,*v,torque])
        if i%(100*stride)==0:
            contacts=result_port.Eval(ctx);accum=0.
            for k in range(contacts.num_point_pair_contacts()):
                info=contacts.point_pair_contact_info(k)
                side=1 if info.bodyB_index()==parts[2].index() else -1 if info.bodyA_index()==parts[2].index() else 0
                counts[int(side!=0)]+=1
                if side:
                    arm=info.contact_point()-p.EvalBodyPoseInWorld(ctx,parts[2]).translation()
                    accum+=side*np.cross(arm,info.contact_force())[2]
            for k in range(contacts.num_hydroelastic_contacts()):
                info=contacts.hydroelastic_contact_info(k); surf=info.contact_surface()
                pair=frozenset([surf.id_M(),surf.id_N()])
                if pair not in actual:raise ValueError("unexpected colliding pair")
                side=(1 if surf.id_M()==gids[3] else -1 if surf.id_N()==gids[3] else 0)
                counts[int(side!=0)]+=1
                if side:
                    f=info.F_Ac_W()
                    arm=surf.centroid()-p.EvalBodyPoseInWorld(ctx,parts[2]).translation()
                    accum+=side*(f.rotational()+np.cross(arm,f.translational()))[2]
            mismatch=max(mismatch,abs(accum-torque))
            speed=p.GetVelocities(ctx)[2]
            balance=max(balance,abs(coord[2,0]*(speed-v[2])/dt-(torque+applied[2]-coord[2,2]*speed)))
    elapsed=previous_elapsed+time.perf_counter()-start
    if mismatch>1e-4 or not all(counts):raise ValueError(f"Drake contact channel audit {mismatch} / {counts}")
    return output,setup,elapsed,{"contact":"native mesh hydroelastic SAP with no fallback; pinions compliant, wheels rigid" if hydro else
        "native kPoint SAP, independent convex tooth meshes with corresponding axial intervals",
        "modulus_Pa":modulus if hydro else None,"point_pair_stiffness_N_m":None if hydro else 1.6e8,
        "dissipation_s_m":.5 if hydro else 0.,"integrator":"discrete SAP","wrench_vs_generalized_max_Nm":mismatch,
        "discrete_output_balance_residual_Nm":balance,"sampled_pair_counts":counts,"last_clock_s":sim.get_context().get_time(),
        "checkpoint_restarts":restarts}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine",choices=["mujoco","drake"])
    p.add_argument("geometry",type=Path);p.add_argument("assembly",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--dt",type=float,default=.0001);p.add_argument("--duration",type=float,default=5.)
    p.add_argument("--output-dt",type=float,default=.0001);p.add_argument("--modulus",type=float,default=2.1e11)
    p.add_argument("--timeconst",type=float,default=.00025,help="MuJoCo positive-format normal contact time constant, s")
    p.add_argument("--mesh-ccd",choices=["native","libccd"],default="native")
    p.add_argument("--mj-solver",choices=["Newton","PGS","CG"],default="Newton")
    p.add_argument("--mj-integrator",choices=["Euler","implicitfast"],default="implicitfast")
    p.add_argument("--drake-contact",choices=["hydroelastic","point"],default="hydroelastic")
    p.add_argument("--checkpoint",type=Path,help="Drake development run checkpoint; leave unset for timed runs")
    a=p.parse_args()
    begin=time.perf_counter()
    geom=json.loads((a.geometry/"geometry.json").read_text())
    with np.load(a.assembly) as deck: model=dict(deck)
    steps=round(a.duration/a.dt);stride=round(a.output_dt/a.dt)
    if not(steps>0 and stride>=1 and steps%stride==0 and abs(steps*a.dt-a.duration)<1e-9 and abs(stride*a.dt-a.output_dt)<1e-10):
        raise ValueError("incommensurate time grid")
    solve=mujoco_run if a.engine=="mujoco" else drake_run
    options={"mesh_ccd":a.mesh_ccd,"mj_solver":a.mj_solver,"mj_integrator":a.mj_integrator} if a.engine=="mujoco" else {"mesh_contact":a.drake_contact}
    if a.checkpoint:
        if a.engine!="drake":raise ValueError("only Drake supports this checkpoint")
        inputs=hashlib.sha256(a.assembly.read_bytes()+(a.geometry/"geometry.json").read_bytes()+Path(__file__).read_bytes()).hexdigest()
        options.update(checkpoint=a.checkpoint,signature=repr((inputs,steps,a.dt,stride,a.drake_contact,a.modulus)))
    trace,setup,elapsed,extra=solve(geom,a.geometry,model,steps,a.dt,stride,a.modulus,a.timeconst,**options)
    data=np.asarray(trace);a.output.parent.mkdir(parents=True,exist_ok=True)
    if len(data)!=steps//stride+1 or not np.all(np.isfinite(data)):raise ValueError("incomplete trace")
    export=time.perf_counter()
    np.savetxt(a.output.with_suffix(".csv"),data,delimiter=",",header="time_s,q0_rad,q1_rad,q2_rad,v0_rad_s,v1_rad_s,v2_rad_s,output_contact_torque_Nm",comments="",fmt="%.16g")
    stats=dict(engine=a.engine,version=version(a.engine),platform=platform.platform(),duration_s=a.duration,
        dt_s=a.dt,output_dt_s=a.output_dt,initialization_s=setup,solver_wall_s=elapsed,export_s=time.perf_counter()-export,
        in_process_s=time.perf_counter()-begin,samples=len(data),assembly_sha256=hashlib.sha256(a.assembly.read_bytes()).hexdigest(),
        geometry_options=[geom["profile_samples"],geom["helical_layers"]],preprocessing_s=geom["preprocessing_s"],
        threads={k:os.getenv(k) for k in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"]},
        native=extra,mean_torque_Nm=float(np.mean(data[:,-1])),peak_abs_torque_Nm=float(np.max(abs(data[:,-1]))))
    a.output.with_suffix(".json").write_text(json.dumps(stats,indent=2)+"\n")
    print(json.dumps(stats,ensure_ascii=True),flush=True)


if __name__=="__main__":main()
