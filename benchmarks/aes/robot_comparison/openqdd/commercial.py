"""Simulate the five OpenQDD gear solids with RecurDyn's native solid-contact solver."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import local_recurdyn_slot

import argparse
import hashlib
import json
import subprocess
import time

import numpy as np

from mesh_engines import HEADER,drive
from recurdyn_mesh import INSTALLED,marker,solid_pair,surface,tail,values
from commercial_shuttle import plot_channels


def deck(folder,cfg):
    parts=["! OpenQDD locked-carrier dynamometer","PART / 1, GROUND\n, NAME = 'Ground'\n, TYPEENTITY = GENERAL",marker(1,"GroundReference",1)]
    for i,b in enumerate(cfg["bodies"]):
        bid=1 if i==0 else i+1;n=b["name"];cm=np.array(b["center_m"])*1000
        base=10+(i*5)
        if i:
            inertia=b["inertia_kg_m2"]*1e6
            parts.extend([(f"PART / {bid}\n, NAME = '{n}'\n, TYPEENTITY = GENERAL\n, MASS = {b['mass_kg']}\n, CM = {base}\n"
                           f", IP = {inertia}, {inertia}, {inertia}, 0, 0, 0\n, QG = {values(cm)}\n, REULER = 0, 0, 0"),
                          marker(base,n+"CM",bid),marker(base+1,n+"Pin",bid),marker(base+2,n+"GroundPin",1,*cm),
                          f"JOINT / {i}\n, NAME = '{n}Pin'\n, I = {base+1}\n, J = {base+2}\n, Revolute",
                          (f"SPRINGDAMPER / {i}\n, NAME = '{n}Drag'\n, I = {base+1}\n, J = {base+2}\n, ROTATION\n"
                           f", KT = 0\n, CT = {1000*cfg['shaft_damping_Nms_per_rad']}\n, TORQUE = 0\n, ANGLE = 0")])
            if i==1:
                parts.append(f"AXIAL_FORCE / 1\n, NAME = 'Motor'\n, I = {base+1}\n, J = {base+2}\n, ROTATION\n"
                             f", FUNCTION = {1000*cfg['motor_amplitude_Nm']:.16g}*SIN({2*np.pi/cfg['period_s']:.16g}*TIME)\\")
        with np.load(folder/(n+".npz")) as msh:
            parts.append(surface(i+1,base+3,bid,n,msh["vertices"]*1000,msh["faces"]))
    k=0
    for i in [2,3,4]:
        for o in [1,0]:
            ma,mb=100+2*k,101+2*k
            n=f"M{i-1}{o}"
            parts.extend([marker(ma,n+"Action",i+1),marker(mb,n+"Base",o+1),
                          solid_pair(k+1,n,i+1,o+1,ma,mb,1,cfg["pair_stiffness_N_per_m"],.0001)])
            k+=1
    # Use the commercial solver's documented default error tolerance from the
    # project's archived native gear deck. Contact-point creation can change
    # the number of nonlinear equations within a main output interval.
    return "\n".join(parts+[tail("OpenQDD",cfg["dt_s"]).replace("ERROR = 1e-5","ERROR = 0.005")])


@local_recurdyn_slot()
def run(folder,cfg,tag):
    result=folder/("recurdyn"+tag);result.mkdir(exist_ok=True)
    start=time.perf_counter()
    (result/"model.rmd").write_text(deck(folder,cfg),encoding="utf-8")
    count=round(cfg["duration_s"]/cfg["dt_s"])
    (result/"model.rss").write_text(f"SIM/DYN, END={cfg['duration_s']:.12g}, STEP={count}\nSTOP\n")
    ready=time.perf_counter()
    with (result/"console.log").open("wb") as log:
        run=subprocess.run([str(INSTALLED/"Solver/RDSolverRun.exe"),"model.rmd","model.rss"],cwd=result,
                           input=b"\n",stdout=log,stderr=subprocess.STDOUT,timeout=1200,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    solved=time.perf_counter()
    if run.returncode or not (result/"model.msg").is_file() or "Analysis is accomplished successfully" not in (result/"model.msg").read_text(errors="replace"):
        raise RuntimeError("RecurDyn failed, see "+str(result/"console.log"))
    return extract(folder,cfg,tag,ready-start,solved-ready)

def extract(folder,cfg,tag,setup_s,solver_s):
    result=folder/("recurdyn"+tag)
    if "Analysis is accomplished successfully" not in (result/"model.msg").read_text(errors="replace"):
        raise ValueError("RecurDyn reported an incomplete run.")
    solved=time.perf_counter()
    count=round(cfg["duration_s"]/cfg["dt_s"])
    a=plot_channels(result/"model.rplt"); t=a["TIME"]
    np.testing.assert_allclose(t,np.arange(count+1)*cfg["dt_s"],atol=1e-12,rtol=0)
    ctr=np.array([b["center_m"] for b in cfg["bodies"]])
    torque=np.zeros((len(t),3));sun_force=np.zeros(len(t))
    balance=[]
    for i in [2,3,4]:
        net=np.zeros((len(t),3))
        for o in [1,0]:
            src="Contact/Solid Contact/"+f"M{i-1}{o}/"
            force=np.array([a[src+n+"_SolidContact"] for n in ("FX","FY","FZ")]).T
            torque[:,i-2]+=np.cross(ctr[i],force)[:,2]
            net+=force
            if o==1:
                sun_force-=a[src+"TZ_SolidContact"]*.001+np.cross(ctr[i]-ctr[1],force)[:,2]
        # Check the action-side force against the independently exported pin reaction.
        n=cfg["bodies"][i]["name"]
        joint="Joints/"+n+"Pin/"
        planar=(a[joint+"FX_Reaction_Force"]+1j*a[joint+"FY_Reaction_Force"])
        yaw=np.deg2rad(a["Bodies/"+n+"/Pos_YAW"])
        residual=net[:,0]+1j*net[:,1]+planar*np.exp(-1j*yaw)
        err=float(np.max(abs(residual)))
        if err>max(1e-6,1e-6*float(np.max(abs(planar)))):
            raise ValueError(f"Contact and pin forces disagree on {n}: {err} N")
        balance.append(err)
    ang=np.array([a["Joints/"+b["name"]+"Pin/Pos1_Relative"] for b in cfg["bodies"][1:]]).T*np.pi/180
    # Resolve the reporting convention from native joint balance rather than interpreting a contact magnitude as torque.
    motor=a["Force/Rotational Single(Axial) Force/Motor/TZ_Rotat_Axial"]*.001
    want=np.array([drive(cfg,tt) for tt in t])
    np.testing.assert_allclose(abs(motor),abs(want),atol=1e-9)
    omega=a["Bodies/Sun/Vel_RZ"];alpha=a["Bodies/Sun/Acc_RZ"]
    accelres=cfg["bodies"][1]["inertia_kg_m2"]*alpha +cfg["shaft_damping_Nms_per_rad"]*omega-want
    choices=[float(np.sqrt(np.mean((accelres-s*sun_force)**2))) for s in [1,-1]]
    if choices[0]>=choices[1]:
        raise ValueError("Action-side moment convention failed the sun balance check")
    full=np.c_[t,want,torque.sum(axis=1),torque,ang]
    np.savetxt(folder/("recurdyn"+tag+".csv"),full,header=HEADER,delimiter=",",comments="",fmt="%.16g")
    meta={"engine":"RecurDyn Solver 2023 10.1.11516.0","model_setup_s":setup_s,"solver_process_s":solver_s,
          "parse_s":time.perf_counter()-solved,"dt_s":cfg["dt_s"],"duration_s":cfg["duration_s"],
          "source_RPLT_SHA256":hashlib.sha256((result/"model.rplt").read_bytes()).hexdigest(),
          "carrier_range_Nm":[float(full[:,2].min()),float(full[:,2].max())],"wrench_sign_on_planet":1,"max_planar_pin_force_residual_N":balance,
          "sun_balance_RMS_Nm_both_signs":choices,"input_channel_global_sign":float(np.sign(motor@want))}
    (folder/("recurdyn"+tag+".json")).write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps(meta),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("deck",type=Path);p.add_argument("--duration",type=float)
    p.add_argument("--step",type=float);p.add_argument("--tag",default="");p.add_argument("--extract-existing",action="store_true");a=p.parse_args()
    cfg=json.loads((a.deck/"fixture.json").read_text())
    if a.duration:cfg["duration_s"]=a.duration
    if a.step:cfg["dt_s"]=a.step
    if a.extract_existing:
        old=json.loads((a.deck/("recurdyn"+a.tag+".json")).read_text())
        source=a.deck/("recurdyn"+a.tag)/"model.rplt"
        if hashlib.sha256(source.read_bytes()).hexdigest()!=old["source_RPLT_SHA256"]:
            raise ValueError("The native output differs from the recorded RecurDyn run")
        extract(a.deck,cfg,a.tag,old["model_setup_s"],old["solver_process_s"])
    else:
        run(a.deck,cfg,a.tag)
