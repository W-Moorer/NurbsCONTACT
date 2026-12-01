"""Conditioned GB2 row-support benchmark driven by independent rim probes and shaft torque.

The two equal linear unilateral row supports and one free radial coordinate are
a reduced model. The held-out gage ranges do not prescribe either row load.
"""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from impact import ROOT,OUT

K=1.7e9       # split the published 3.4 GN/m planet radial support between two rows
M=51.9        # kg, GRC planet, Guo et al.
R=.308        # carrier pitch radius, m
BALL=.02      # numerical load applicator on each row
C=2*.4*np.sqrt(2*K*M)  # damping on the sole radial mode
DT=.0001


def identify():
    import pandas as pd
    frame=pd.read_csv(OUT/"gb2-encoder-bridge.csv")
    meta={r["file"]:r for r in json.loads((OUT/"gb2-acquisition.json").read_text())}
    ref=sorted(s for s in meta if "_0kNm_" in s)[0]
    train=frame[frame.file==ref]
    def basis(rows):
        # Two opposite, independently measured rim displacements remove axial translation.
        return np.c_[np.ones(len(rows)),(rows.PlanetB_Rim_0_mm-rows.PlanetB_Rim_180_mm)*.001]
    def force(name):
        return meta[name]["LSS_torque_kNm"]*1000/(3*R)
    beta=np.linalg.lstsq(basis(train),force(ref)*train.bridge_range_asymmetry/K,rcond=None)[0]
    records={}
    for i,(name,rows) in enumerate(frame.groupby("file",sort=True)):
        gap=basis(rows)@beta
        records[f"gb2-{i}"]=dict(file=name,fit=bool(name==ref),weight=force(name),
            rpm=meta[name]["mean_speed_rpm"],height_m=gap.tolist(),
            encoder_deg=rows.encoder_deg.tolist())
    (OUT/"gb2-row-inputs.json").write_text(json.dumps(dict(training_file=ref,
        height_offset_m=beta[0],differential_motion_gain=beta[1],records=records),indent=2)+"\n")


def cycle(rec):
    # Each phase-bin mean represents one point of a periodic measured input.
    h=np.array(rec["height_m"])
    T=60/rec["rpm"]
    ts=np.arange(49)*T/24
    heights=np.r_[h,h,h[0]]
    return ts,heights


def export(work,key,e,rec,t,up,down):
    ts,h=cycle(rec)
    at=ts[24:48]
    if np.min(up)<=0 or np.min(down)<=0 or t[-1]<at[-1]:
        raise ValueError("Incomplete row support or insufficient angle coverage")
    u,d=[np.interp(at,t,values) for values in (up,down)]
    balance=(u+d-rec["weight"])/rec["weight"]
    if np.max(abs(balance))>.015:
        raise ValueError(f"Quasi-static row force balance {max(abs(balance))}")
    vals=np.c_[rec["encoder_deg"],u,d,(u-d)/(u+d),balance]
    np.savetxt(work/(key+"-"+e+".csv"),vals,header="encoder_deg,up_N,down_N,asymmetry,relative_balance",
               comments="",delimiter=",",fmt="%.12g")


def cad(exe,work,key,rec):
    for name,shape in [("pad",["box","70","70","10","-5"]),("roller",["sphere","20"])]:
        if not (work/(name+".step")).is_file():
            subprocess.run([exe,"make",*shape,work/(name+".step")],check=True)
    ts,h=cycle(rec)
    w=rec["weight"]
    q=BALL+.5*(h[0]-w/K)
    # The two roller load applicators share exactly one global displacement.
    lines=["nc-contact-v2","gravity 0 0 0 1 4 2",f"coordinate {M} {q} 0 0 {C} 0 {-w}",
           'body "pad.step" 0 -.06 0 0 0 0 1 0 0 0 0 -1 0 0 0 0',
           'body "pad.step" 0 .06 0 0 0 0 1 0 0 0 0 -1 0 0 0 0',
           'body "roller.step" 0 -.06 0 0 0 0 1 0 0 0 0 -1 0 0 0 1 0 0 0 1',
           'body "roller.step" 0 .06 0 0 0 0 1 0 0 0 0 -1 0 0 0 1 0 0 0 1',
           *[f"probe {i} {i+2} world 0 0 0 0 0 0 0 0 1 {K} 1 0 0 .0005 .01" for i in (0,1)],
           f"drives 1 0 table {len(h)}",*[f"{t} 0 0 {v}" for t,v in zip(ts,h)]]
    scene=work/(key+".scene")
    scene.write_text("\n".join(lines)+"\n")
    prefix=work/(key+"-raw")
    end=int(ts[-1]/DT)*DT
    subprocess.run([exe,scene,"0",str(DT),str(end),"10",prefix],check=True)
    a=np.genfromtxt(prefix.with_suffix(".csv"),delimiter=",",names=True)
    export(work,key,"cad",rec,a["time_s"],a["p0_normal_N"],a["p1_normal_N"])


def mu(work,key,rec):
    import mujoco as mj
    ts,h=cycle(rec)
    w=rec["weight"]
    # Constant impedance: mj approximates the contact acceleration using its
    # single-body reference inertia. Use the same stiffness for both pads.
    xml=f'''<mujoco><option timestep="{DT}" gravity="0 0 0" solver="PGS" iterations="100"/>
    <default><geom contype="0" conaffinity="0"/></default>
    <asset><mesh name="pad" file="{work}/pad.obj"/><mesh name="roller" file="{work}/roller.obj"/></asset>
    <worldbody><body mocap="true" pos="-.06 0 0"><geom name="up" type="mesh" mesh="pad"/></body>
    <geom pos=".06 0 0" name="down" type="mesh" mesh="pad"/>
    <body><inertial pos="0 0 0" mass="{M}" diaginertia="1 1 1"/><joint type="slide" axis="0 0 1" damping="{C}"/>
    <geom pos="-.06 0 0" type="mesh" mesh="roller" name="u"/>
    <geom pos=".06 0 0" type="mesh" mesh="roller" name="d"/></body></worldbody><contact>'''
    for a,b in [("u","up"),("d","down")]:
        # At constant impedance d, the differential elastic response of the
        # two redundant normals uses the regularization (1-d) term.
        xml+=f'<pair geom1="{a}" geom2="{b}" condim="1" solref="{-.01*K/M} -300" solimp=".99 .99 .001"/>'
    m=mj.MjModel.from_xml_string(xml+"</contact></mujoco>")
    m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_NATIVECCD)
    data=mj.MjData(m)
    data.qpos[0]=BALL+.5*(h[0]-w/K)
    data.qfrc_applied[0]=-w
    rows=[]
    wrench=np.empty(6)
    uid=mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,"u")
    for i in range(round(ts[-1]/DT)+1):
        t=i*DT
        data.mocap_pos[0,2]=np.interp(t,ts,h)
        mj.mj_step(m,data)
        if i%10==0:
            forces=[0.,0.]
            for j,c in enumerate(data.contact):
                if c.efc_address>=0:
                    mj.mj_contactForce(m,data,j,wrench)
                    forces[int(uid not in c.geom)]+=wrench[0]*abs(c.frame[2])
            rows.append([t,*forces])
    if any(warn.number for warn in data.warning):
        raise ValueError("MuJoCo row warning")
    export(work,key,"mujoco",rec,*np.array(rows).T)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("engine",choices=["identify","cad","mujoco","drake","recurdyn"])
    p.add_argument("work",type=Path)
    p.add_argument("--exe",type=Path)
    a=p.parse_args()
    if a.engine=="identify":
        identify()
    else:
        from open_impact import require_site, meshes, write_mesh
        from slide import box
        require_site(a.engine)
        work=a.work.resolve()
        work.mkdir(exist_ok=True,parents=True)
        records=json.loads((OUT/"gb2-row-inputs.json").read_text())["records"]
        if a.engine=="recurdyn":
            from gb2_other import commercial, local_recurdyn_slot
            with local_recurdyn_slot():
                for key,rec in records.items():
                    commercial(work,key,rec)
        else:
            meshes(work,BALL)
            (work/"roller.obj").write_bytes((work/"ball.obj").read_bytes())
            write_mesh(work/"pad.obj",box([.07,.07,.01])+[0,0,-.005])
            for key,rec in records.items():
                if a.engine=="cad":
                    cad(a.exe,work,key,rec)
                elif a.engine=="mujoco":
                    mu(work,key,rec)
                else:
                    from gb2_other import drake
                    drake(work,key,rec)
