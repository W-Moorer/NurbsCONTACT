"""Three measured MIT rect1 pushes. Only the initial object pose and tip path drive the solvers."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from impact import ROOT, OUT

IDS={"normal":"0.200_t=0.000_rep=0043","oblique":"0.600_t=-0.500_rep=0081",
     "grazing":"0.800_t=-0.700_rep=0061"}
MASS=.8374
IZ=.001131
FLOOR_MU=.26
TIP_MU=.25
DT=.0002
SUPPORT=.045/np.sqrt(3)
TIP_R=.00475


def prepare(raw):
    out=OUT/"push-inputs"
    out.mkdir(exist_ok=True,parents=True)
    meta={}
    for label,suffix in IDS.items():
        src,=raw.glob("*_s="+suffix+".json")
        j=json.loads(src.read_text())
        tip,obj,ft=[np.array(j[key]) for key in ("tip_pose","object_pose","ft_wrench")]
        t0=max(a[0,0] for a in (tip,obj,ft))
        end=min(a[-1,0] for a in (tip,obj,ft))-t0
        t=np.arange(0,end,.004)
        def sample(a):
            # Retain the last sample when sensor time stamps coincide.
            _,idx=np.unique(a[::-1,0],return_index=True)
            a=a[np.sort(len(a)-1-idx)]
            return np.column_stack([np.interp(t,a[:,0]-t0,x) for x in a[:,1:].T])
        obj[:,3]=np.unwrap(obj[:,3])
        xy=sample(tip)[:,:2]
        pose=sample(obj)
        forces=sample(ft)
        a=pose[0,2]
        rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        xy=(xy-pose[0,:2])@rot
        pos=(pose[:,:2]-pose[0,:2])@rot
        direction=np.linalg.svd(xy-xy.mean(axis=0),full_matrices=False)[2][0]
        if direction@(xy[-1]-xy[0])<0:
            direction=-direction
        center=xy.mean(axis=0)
        s=(xy-center)@direction
        knots=[0,len(t)-1]
        while len(knots)<22:
            chord=np.interp(t,t[knots],s[knots])
            miss=abs(chord-s)
            if max(miss)<.000035:
                break
            knots=sorted([*knots,int(np.argmax(miss))])
        base=center+s[0]*direction
        s=s-s[0]
        projected=base+np.interp(t,t[knots],s[knots])[:,None]*direction
        # Measured push force magnitude is invariant to in-plane rotation and sign.
        obs=np.c_[t,pos,pose[:,2]-a,np.linalg.norm(forces[:,:2],axis=1)]
        np.savetxt(out/(label+"-observed.csv"),obs,delimiter=",",comments="",
                   header="t,x_m,y_m,yaw_rad,force_N",fmt="%.12g")
        meta[label]=dict(source=src.name,sha256=hashlib.sha256(src.read_bytes()).hexdigest(),t0=t0,
             end=float(t[-1]),base=base.tolist(),dir=direction.tolist(),times=t[knots].tolist(),
             travel=s[knots].tolist(),max_drive_error_mm=1000*float(np.linalg.norm(xy-projected,axis=1).max()))
    (out/"drive.json").write_text(json.dumps(meta,indent=2)+"\n")


def save(path,t,xy,yaw,force):
    arr=np.column_stack([t,xy,yaw,force])
    if not np.isfinite(arr).all() or np.max(force)<.1:
        raise ValueError(f"{path}: no verified pusher load")
    np.savetxt(path,arr,delimiter=",",comments="",header="t,x_m,y_m,yaw_rad,force_N",fmt="%.12g")


def cad(exe,work,key,x):
    scene=work/(key+".scene")
    for shape,params in {"floor":["box",300,300,10,-5],"block":["box",90,90,13,0],"tip":["cylinder",4.75,20]}.items():
        if not (work/(shape+".step")).is_file():
            subprocess.run([exe,"make",*map(str,params),work/(shape+".step")],check=True)
    # Four Gauss points on the support, sharing the normal load; contact at the
    # instrumented side uses the moving block's face normal and the driven tip.
    z=.0065-MASS*9.81/(4*1e6)
    rows=["nc-contact-v2","gravity 0 0 -9.81 4 3 5",
          *[f"coordinate {m} {q} 0 0 0 0 0" for m,q in [(MASS,0),(MASS,0),(MASS,z),(IZ,0)]],
          'body "floor.step" 0 0 0 0 0 0 1 0 0 0 0 -1 0 0 0 0',
          f'body "block.step" {MASS} 0 0 0 0 0 1 0 0 0 0 3 0 0 0 3 0 1 0 0 1 0 1 0 2 0 0 1',
          'body "tip.step" 0 0 0 0.0065 0 0 1 0 0 0 0 -1 0 0 0 0']
    for a in (-SUPPORT,SUPPORT):
        for b in (-SUPPORT,SUPPORT):
            rows.append(f"probe 0 1 world 0 0 0 {a} {b} 0 0 0 1 1000000 1 150 {FLOOR_MU} .0003 .01")
    rows+= [f"probe 1 2 body-a 0 0 0 0 0 0 0 1 0 100000 1 30 {TIP_MU} .0003 .01",
            f"drives 1 2 table {len(x['times'])}"]
    for t,s in zip(x["times"],x["travel"]):
        px,py=np.array(x["base"])+s*np.array(x["dir"])
        rows.append(f"{t} {px} {py} 0")
    scene.write_text("\n".join(rows)+"\n")
    prefix=work/(key+"-cad-raw")
    subprocess.run([exe,scene,"0",str(DT),str(x["end"]),"1",prefix],check=True)
    data=np.genfromtxt(prefix.with_suffix(".csv"),names=True,delimiter=",")
    t=data["time_s"]
    force=np.hypot(data["p4_normal_N"],data["p4_friction_N"])
    save(work/(key+"-cad.csv"),t,np.c_[data["q0"],data["q1"]],data["q3"],force)


def tip(x,t):
    s=np.interp(t,x["times"],x["travel"])
    idx=np.clip(np.searchsorted(x["times"],t,side="right")-1,0,len(x["times"])-2)
    u=(x["travel"][idx+1]-x["travel"][idx])/(x["times"][idx+1]-x["times"][idx])
    direction=np.asarray(x["dir"])
    return np.array(x["base"])+direction*s, direction*u


def shapes():
    from slide import box
    phi=np.arange(64)*2*np.pi/64
    rod=np.array([[TIP_R*np.cos(a),TIP_R*np.sin(a),z] for z in (-.01,.01) for a in phi])
    pad=np.array([[0.,0.,0.],*[[a,b,.001] for a in (-.001,.001) for b in (-.001,.001)]])
    return dict(floor=box([.3,.3,.01])+[0,0,-.005],block=box([.09,.09,.013]),tip=rod,pad=pad)


def mu(work,key,x,pads=False):
    import mujoco as mj
    assets=''.join(f'<mesh name="{s}" file="{work}/{s}.obj"/>' for s in shapes())
    joints=''.join(f'<joint type="slide" axis="{a}"/>' for a in ("1 0 0","0 1 0","0 0 1"))
    rodj='<joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>'
    xml=f'''<mujoco><option timestep="{DT}" gravity="0 0 -9.81" cone="elliptic"/>
    <default><geom condim="3" friction=".25 0 0" solref=".002 1"/></default><asset>{assets}</asset>
    <worldbody><geom name="floor" type="mesh" mesh="floor"/>
    <body name="block">{joints}<joint type="hinge" axis="0 0 1"/><inertial pos="0 0 0" mass="{MASS}"
    diaginertia=".00058 .00058 {IZ}"/><geom name="block" type="mesh" mesh="block"/></body>
    <body pos="0 0 .0065">{rodj}<inertial pos="0 0 0" mass="1000000" diaginertia="1 1 1"/>
    <geom name="tip" type="mesh" mesh="tip"/></body></worldbody><contact>
    <pair geom1="floor" geom2="block" condim="3" friction="{FLOOR_MU} {FLOOR_MU} 0 0 0" solref=".002 1"/>
    <pair geom1="block" geom2="tip" condim="3" friction="{TIP_MU} {TIP_MU} 0 0 0" solref=".002 1"/>
    <exclude body1="world" body2="block"/></contact></mujoco>'''
    # The block-tip pair and floor-block pair are explicit; the tip is held
    # above the support by a holder, so it must not generate a floor contact.
    xml=xml.replace('<geom condim="3"','<geom contype="0" conaffinity="0" condim="3"')
    if pads:
        import xml.etree.ElementTree as ET
        tree=ET.fromstring(xml)
        block=tree.find(".//body[@name='block']")
        contact=tree.find("contact")
        contact.remove(contact.find("pair[@geom1='floor']"))
        for i,(px,py) in enumerate((a,b) for a in (-SUPPORT,SUPPORT) for b in (-SUPPORT,SUPPORT)):
            name=f"pad{i}"
            ET.SubElement(block,"geom",type="mesh",mesh="pad",name=name,pos=f"{px} {py} -.0065")
            ET.SubElement(contact,"pair",geom1="floor",geom2=name,condim="3",
                          friction=f"{FLOOR_MU} {FLOOR_MU} 0 0 0",solref=".002 1")
        xml=ET.tostring(tree,encoding="unicode")
    model=mj.MjModel.from_xml_string(xml)
    model.opt.solver=mj.mjtSolver.mjSOL_PGS
    d=mj.MjData(model)
    tip_id=mj.mj_name2id(model,mj.mjtObj.mjOBJ_GEOM,"tip")
    d.qpos[2]=.0065
    wrench=np.empty(6)
    rows=[]
    for i in range(round(x["end"]/DT)+1):
        tm=i*DT
        d.qpos[-2:],d.qvel[-2:]=tip(x,tm)
        xyz=d.qpos[:4].copy()
        mj.mj_step(model,d)
        force=np.zeros(3)
        for j,c in enumerate(d.contact):
            if tip_id in c.geom and c.efc_address>=0:
                mj.mj_contactForce(model,d,j,wrench)
                force+=c.frame.reshape(3,3).T@wrench[:3]
        rows.append([tm,xyz[0],xyz[1],xyz[3],np.linalg.norm(force[:2])])
    if any(w.number for w in d.warning):
        raise ValueError("MuJoCo warning")
    a=np.array(rows)
    save(work/(key+"-mujoco.csv"),a[:,0],a[:,1:3],a[:,3],a[:,4])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["prepare","cad","mujoco","drake"])
    p.add_argument("work",type=Path)
    p.add_argument("--exe",type=Path)
    p.add_argument("--pads",action="store_true")
    args=p.parse_args()
    if args.action=="prepare":
        prepare(args.work)
    else:
        from open_impact import require_site, write_mesh
        from push_drake import drake
        require_site(args.action)
        work=args.work.resolve()
        work.mkdir(exist_ok=True,parents=True)
        for s,vertices in shapes().items():
            write_mesh(work/(s+".obj"),vertices)
        for k,record in json.loads((OUT/"push-inputs/drive.json").read_text()).items():
            if args.action=="cad":
                cad(args.exe,work,k,record)
            else:
                (mu if args.action=="mujoco" else drake)(work,k,record,args.pads)
