"""Native RecurDyn mesh engagement loads on the NASA four-inertia test rig."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
import trimesh
from commercial import marker, INSTALLED, local_recurdyn_slot, native, tail
from recurdyn_mesh import surface, solid_pair
from nasa_open import CASES, DIST, M, K, D, KT, MEFF, PITCH, ROOT, angle, bins, state, wave


def deck(folder,rpm,torque,dt):
    q=state(torque)
    rows=["! NASA tooth load\nPART / 1, GROUND\n, NAME = 'Ground'\n, TYPEENTITY = GENERAL",
          marker(1,"Ground.CM",1)]
    for i,label in enumerate(["Drive","Pinion","Gear","Load"]):
        body=2+i
        x=1000*DIST if i>1 else 0.
        w=rpm*2*np.pi/60*(1 if i<2 else -1)
        cm=10+2*i
        rows += [f"PART / {body}\n, NAME = '{label}'\n, TYPEENTITY = GENERAL\n, MASS = 1\n"
                 f", CM = {cm}\n, IP = {1e6*M[i]}, {1e6*M[i]}, {1e6*M[i]}, 0, 0, 0\n"
                 f", QG = 0, 0, 0\n, REULER = 0, 0, 0\n, WZ = {w}\n",
                 marker(cm,label+".CM",body,x=x),marker(cm+1,"Ground."+label,1,x=x),
                 f"JOINT / {i+1}\n, NAME = 'Axis{i}'\n, I = {cm}\n, J = {cm+1}\n, Revolute\n"]
    for i,(a,b,ref) in enumerate([(10,12,-torque/K[0]),(14,16,torque/K[1])]):
        rows.append(f"SPRINGDAMPER / {i+1}\n, NAME = 'Shaft{i}'\n, I = {a}\n, J = {b}\n, ROTATION\n"
                    f", KT = {K[i]*1000}\n, CT = {D[i]*1000}\n, TORQUE = 0\n, ANGLE = {ref}\n")
    for i,mid in enumerate((10,16)):
        rows.append(f"AXIAL_FORCE / {i+1}\n, NAME = 'Torque{i}'\n, I = {mid}\n, J = {mid+1}\n"
                    f", ROTATION\n, FUNCTION = {1000*torque}\\\n")
    for ix,(side,ids) in enumerate([(0,range(28)),(1,range(0,28,2)),(1,range(1,28,2))]):
        template=trimesh.load_mesh(folder/("b.obj" if side else "a.obj"),process=True)
        teeth=[]
        for k in ids:
            a=angle(side,k)+(q[1] if side==0 else -q[2])
            tr=trimesh.transformations.rotation_matrix(a,[0,0,1])
            tooth=template.copy()
            tooth.apply_transform(tr)
            tooth.apply_scale(1000.)
            tooth.apply_translation([DIST*1000*side,0,0])
            teeth.append(tooth)
        mesh=trimesh.util.concatenate(teeth)
        rows.append(surface(ix+1,30+ix,3+side,"Teeth"+str(ix),mesh.vertices,mesh.faces))
    for i in range(2):
        rows += [marker(40+i,"Gear.Contact"+str(i),4,x=1000*DIST),marker(42+i,"Pinion.Contact"+str(i),3),
                 solid_pair(i+1,"Zone"+str(i),i+2,1,40+i,42+i,1,KT,.15)
                 .replace("C = 0\n",f"C = {.2*np.sqrt(KT*MEFF)/1000}\n",1)
                 .replace("HPARAMETER = 1","HPARAMETER = 0")]
    return "\n".join(rows+[tail("NASA",dt)])


def collect(key,out,duration,dt,y):
    t=y["TIME"]
    if abs(t[-1]-duration)>1e-9:
        raise ValueError("Incomplete commercial gear trajectory")
    torque=CASES[key][1]
    # Native solver reports a capped list of contact points per surface. The
    # transverse resultant includes all facets on the active tooth of each parity.
    omega=y["Bodies/Gear/Vel_RZ"]
    q=state(torque)[2]-np.r_[0,np.cumsum(.5*(omega[1:]+omega[:-1])*np.diff(t))]
    groups=defaultdict(list)
    loads=[]
    for side in range(2):
        label=f"Contact/Solid Contact/Zone{side}/"
        loads.append(np.hypot(*[y[label+f"F{axis}_SolidContact"] for axis in "XY"]))
    for i in np.flatnonzero(t>=duration/2):
        totals={(side+2*round((q[i]/PITCH-side)/2))%28:loads[side][i] for side in range(2)}
        bins(groups,q[i],totals,t[i])
    obs=np.genfromtxt(ROOT/f"results/gears/experimental/measurements/nasa-7{key}.csv",names=True,delimiter=",")
    trace,n=wave(groups,obs["roll_deg"],dt,duration)
    np.savetxt(out/f"nasa-{key}-recurdyn.csv",np.c_[obs["roll_deg"],trace],delimiter=",",
               header="roll_deg,force_N",comments="",fmt="%.12g")
    print(key,n,"complete encoder intervals",flush=True)


def solve(key,folder,out,duration,dt,reuse):
    rpm,torque=CASES[key]
    path=out/"commercial-decks"/key
    path.mkdir(parents=True,exist_ok=True)
    if reuse:
        from commercial_shuttle import plot_channels
        if "Analysis is accomplished successfully" not in (path/"gear.msg").read_text(errors="replace"):
            raise ValueError("RecurDyn run incomplete")
        y=plot_channels(path/"gear.rplt")
    else:
        y=native(INSTALLED/"Solver/RDSolverRun.exe",path,"gear",deck(folder,rpm,torque,dt),duration,dt,timeout=3600)
    collect(key,out,duration,dt,y)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mesh",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--cases",default="abcd")
    p.add_argument("--duration",type=float,default=.48)
    p.add_argument("--dt",type=float,default=1e-5)
    p.add_argument("--reuse",action="store_true",help="Read a successful archived RPLT without running the solver")
    a=p.parse_args()
    if a.reuse:
        for key in a.cases:
            solve(key,a.mesh,a.output,a.duration,a.dt,True)
    else:
        with local_recurdyn_slot():
            for key in a.cases:
                solve(key,a.mesh,a.output,a.duration,a.dt,False)
