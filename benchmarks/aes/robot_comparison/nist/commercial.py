"""RecurDyn standalone native triangle contact on the NIST measured aperture."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import local_recurdyn_slot
import argparse,json,sys,time
from model import *
sys.path.insert(0,str(ROOT/"benchmarks/aes/robot_comparison/openqdd"))
from recurdyn_mesh import surface,solid_pair,tail
sys.path.insert(0,str(ROOT/"benchmarks/aes/candidate_curves"))
from commercial_shuttle import native,marker,plot_channels,INSTALLED


def read_mesh(n):
    v=[];f=[]
    for line in (GEO/(n+".obj")).read_text().splitlines():
        a=line.split()
        if not a:continue
        if a[0]=="v":v.append(list(map(float,a[1:4])))
        if a[0]=="f":f.append([int(x.split('/')[0])-1 for x in a[1:4]])
    return np.array(v)*1000,np.array(f)


def deck(bias,tilt,dt):
    w=Wrist(bias,tilt);r=rotation(w.q);org=w.com*1000
    pieces=["PART / 1, GROUND\n, NAME = 'Ground'\n, TYPEENTITY = GENERAL",marker(1,"GroundOrigin",1),
        f"PART / 3\n, NAME = 'Wrist'\n, TYPEENTITY = GENERAL\n, MASS = {M}\n, CM = 4\n, IP = {I*1e6}, {I*1e6}, {I*1e6}, 0, 0, 0\n, QG = 0, 0, 0\n, REULER = 0, 0, 0",
        marker(4,"WristCM",3,*org)]
    for i in range(4):
        v,f=read_mesh("wall"+str(i));pieces.append(surface(1+i,11+i,1,"Wall"+str(i),v,f))
    v,f=read_mesh("peg");pieces.append(surface(5,15,3,"Peg",v@r.T+org,f))
    for i in range(4):
        m=40+2*i
        pieces.extend([marker(m,"PegAction"+str(i),3,*org),marker(m+1,"WallAction"+str(i),1),
            solid_pair(i+1,"Wall"+str(i),5,i+1,m,m+1,1,K,boundary_penetration_mm=.001).replace("D_F_C = 0","D_F_C = "+str(MU)).replace("S_F_C = 0","S_F_C = "+str(MU))])
    for i,loc in enumerate(LOCS):
        for j in range(len(SIDE)):
            s=4*i+j;mi=60+2*s;ac=w.anchor[i,j]*1000
            pieces.extend([marker(mi,"Site"+str(s),3,*(org+1000*r@loc)),marker(mi+1,"Anchor"+str(s),1,*ac),
                           f"SPRINGDAMPER / {s+1}\n, NAME = 'WristSpring{s}'\n, I = {mi}\n, J = {mi+1}\n, TRANSLATION\n, K = {SPRING/1000}\n, C = {DAMP/1000}\n, LENGTH = {SPAN*1000}\n, FORCE = 0\n"])
    final=tail("NistKET4",dt)
    import re
    final=re.sub(r"ACCGRAV /[^\n]+",f"ACCGRAV / IGRAV = 0, JGRAV = 0, KGRAV = {-1000*DRIVE/M}",final)
    return "!== NIST assembly task board, square insertion ==\n!\n"+"\n".join(pieces+[final])


@local_recurdyn_slot()
def run(bias,tilt,dt,work):
    st=time.perf_counter();text=deck(bias,tilt,dt);setup=time.perf_counter()-st
    work.mkdir(exist_ok=True,parents=True);st=time.perf_counter()
    data=native(INSTALLED/"Solver/RDSolverRun.exe",work,"peg",text,DURATION,OUTPUT)
    elapsed=time.perf_counter()-st
    (work/"channels.txt").write_text("\n".join(data.keys()))
    return data,dict(engine="RecurDyn 2023 standalone",deck_setup_s=setup,solver_and_native_output_s=elapsed)

def collect(data,bias,tilt):
    from scipy.spatial.transform import Rotation
    t=data["TIME"];w=Wrist(bias,tilt)
    def columns(names):return np.column_stack([data[k] for k in names])
    def body(ch):return columns(["Bodies/Wrist/"+ch+k for k in "XYZ"])
    x=body("Pos_T")*.001;v=body("Vel_T")*.001
    omega=body("Vel_R")
    euler=columns(["Bodies/Wrist/Pos_"+k for k in ("ROLL","PITCH","YAW")])
    rot=Rotation.from_euler("xyz",euler,degrees=True)*Rotation.from_matrix(rotation(w.q))
    force=np.zeros_like(x);torque=np.zeros_like(x);count=np.zeros(len(x))
    for i in range(4):
        mid=f"Contact/Solid Contact/Wall{i}/"
        f=columns([mid+"F"+j+"_SolidContact" for j in "XYZ"])
        force+=f;count+=(np.linalg.norm(f,axis=1)>1e-10)
        # RecurDyn's solid-contact torque is the action-side resultant about
        # IFLOAT, placed at the moving wrist CM; CTRM fixes its output axes.
        torque+=.001*columns([mid+"T"+j+"_SolidContact" for j in "XYZ"])
    assembled_f,assembled_t=map(np.asarray,zip(*[w.load(p,r,vi,oi) for p,r,vi,oi in zip(x,rot.as_matrix(),v,omega)]))
    spring_force=sum(columns([f"Force/Translational Spring Damper/WristSpring{i}/F{j}_TSDA" for j in "XYZ"]) for i in range(8))
    spring_error=float(np.max(abs(spring_force-assembled_f)))
    if spring_error>1e-4: raise ArithmeticError("inconsistent RecurDyn wrist attachment convention")
    dlinear=M*(v[-1]-v[0])-np.trapezoid(assembled_f+force+[0,0,-DRIVE],t,axis=0)
    dangular=I*(omega[-1]-omega[0])-np.trapezoid(assembled_t+torque,t,axis=0)
    rows=np.array([obs(tm,p,np.roll(q,1),f,m,n) for tm,p,q,f,m,n in zip(t,x,rot.as_quat(),force,torque,count)])
    return rows,dict(wrist_force_law_discrepancy_N=spring_error,linear_impulse_balance_Ns=dlinear.tolist(),
                     angular_impulse_balance_Nms=dangular.tolist(),component_origin="moving action IFLOAT at wrist CM; ground-aligned reporting axes")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("bias",type=float);p.add_argument("tilt",type=float);p.add_argument("dt",type=float);p.add_argument("work",type=Path)
    a=p.parse_args();d,m=run(a.bias,a.tilt,a.dt,a.work);r,c=collect(d,a.bias,a.tilt)
    from engines import save
    save(a.work/"trace.csv",r,{**m,**c})
