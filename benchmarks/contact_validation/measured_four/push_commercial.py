"""Drive the local RecurDyn pusher along the same recorded straight path."""
import argparse
import json
from pathlib import Path
import numpy as np
import trimesh
from commercial import marker, native, INSTALLED, local_recurdyn_slot, tail
from recurdyn_mesh import surface, solid_pair
from push import OUT, MASS, IZ, FLOOR_MU, TIP_MU, SUPPORT, DT, save


def run(work,key,x,pads=False):
    directory=work/"decks"/key
    directory.mkdir(exist_ok=True,parents=True)
    forward=np.asarray(x["dir"])
    left=np.array([-forward[1],forward[0]])
    transform=np.array([forward,left])
    base=1000*transform@x["base"]
    rows=["! MIT planar push\nPART / 1, GROUND\n, NAME = 'Ground'\n, TYPEENTITY = GENERAL",marker(1,"World",1),
          f"PART / 2\n, NAME = 'Block'\n, TYPEENTITY = GENERAL\n, MASS = {MASS}\n, CM = 2\n"
          f", IP = 580, 580, {IZ*1e6}, 0, 0, 0\n, QG = 0, 0, 0\n, REULER = 0, 0, 0\n",
          marker(2,"Block.CM",2,z=6.5),
          "PART / 4\n, NAME = 'VerticalSlide'\n, TYPEENTITY = GENERAL\n, MASS = 1e-8\n, CM = 20\n"
          ", IP = 1e-5, 1e-5, 1e-5, 0, 0, 0\n, QG = 0, 0, 0\n, REULER = 0, 0, 0\n",
          marker(20,"Slide.CM",4,z=6.5),marker(21,"Ground.Z",1,z=6.5),
          "JOINT / 3\n, NAME = 'Vertical'\n, I = 20\n, J = 21\n, Translational\n",
          "JOINT / 1\n, NAME = 'Upright'\n, I = 2\n, J = 20\n, Planar\n",
          "PART / 3\n, NAME = 'Tip'\n, TYPEENTITY = GENERAL\n, MASS = 1\n, CM = 3\n"
          ", IP = 10, 10, 10, 0, 0, 0\n, QG = 0, 0, 0\n, REULER = 0, 0, 0\n",
          marker(3,"Tip.CM",3,*base,z=6.5)]
    for i,body in enumerate([3,1],5):
        rows.append(marker(i,"Guide"+str(body),body,*base,z=6.5).replace(
            "REULER = 0, 0, 0","REULER = 1.5707963267949, 1.5707963267949, 0"))
    rows.append("JOINT / 2\n, NAME = 'TipAxis'\n, I = 5\n, J = 6\n, Translational\n")
    knots=np.asarray(x["times"])
    slopes=np.diff(x["travel"])*1000/np.diff(knots)
    # Smooth the changes of velocity over 10 microseconds for the prescribed-motion integrator.
    terms=[f"({slopes[0]:.12g})*TIME"]
    for tm,dv in zip(knots[1:-1],np.diff(slopes)):
        d=f"(TIME-{tm:.8g})"
        terms.append(f"({dv/2:.11g})*({d}+SQRT({d}*{d}+1E-10))")
    rows.append("MOTION / 1\n, NAME = 'Stroke'\n, JOINT = 2\n, TRANSLATION\n, DISPLACEMENT\n"
                +", FUNCTION = "+"+".join(terms)+"\\\n")
    for i,(name,body,mesh) in enumerate([("Floor",1,trimesh.creation.box(extents=[300,300,10])),
            ("Object",2,trimesh.creation.box(extents=[90,90,13])),
            ("Rod",3,trimesh.creation.cylinder(radius=4.75,height=20,sections=64))],1):
        verts=mesh.vertices.copy()
        if name=="Floor":
            verts[:,2]-=5.
        elif name=="Object":
            verts[:,:2]=verts[:,:2]@transform.T
            verts[:,2]+=6.5
        else:
            verts+=np.r_[base,6.5]
        rows.append(surface(i,10+i,body,name,verts,mesh.faces))
    for i,(label,first,second,m1,m2,k,mu) in enumerate([("Base",2,1,2,1,1e6,FLOOR_MU),
                                                    ("Push",3,2,3,2,1e5,TIP_MU)],1):
        if label=="Base" and pads:
            continue
        pair=solid_pair(i,label,first,second,m1,m2,1,k,.15)
        rows.append(pair.replace("NOMAXCP = 1","NOMAXCP = 4")
                    .replace("S_F_C = 0",f"S_F_C = {mu}").replace("D_F_C = 0",f"D_F_C = {mu}")
                    .replace("S_T_V = 0.01","S_T_V = 0.3").replace("D_T_V = 0.1","D_T_V = 0.6"))
    if pads:
        rows.append(marker(30,"Ground.PadBase",1,-150,-150,-10))
        for i,(a,b) in enumerate((a,b) for a in (-SUPPORT,SUPPORT) for b in (-SUPPORT,SUPPORT)):
            px,py=1000*transform@[a,b]
            rows+=[marker(31+i,"Block.Pad"+str(i),2,px,py,1.),
                 f"STOBOCONTACT / {i+3}\n, NAME = 'Pad{i}'\n, I = {31+i}\n, J = 30\n"
                 f", IRADIUS = 1\n, EPARAMETER = 1\n, HPARAMETER = 0\n, K = 1000\n, KORDER = 1\n, C = .15\n"
                 f", D_F_C = {FLOOR_MU}\n, S_F_C = {FLOOR_MU}\n, S_T_V = .3\n, D_T_V = .6\n, LENGTH = 300, 300, 10\n"]
    rows.append(tail("Pushing",DT).replace("KGRAV = 0","KGRAV = -9810"))
    y=native(INSTALLED/"Solver/RDSolverRun.exe",directory,"push","\n".join(rows),x["end"],.004,timeout=300)
    t=y["TIME"]
    delta=np.array([y["Bodies/Tip/Pos_T"+ax]-y["Bodies/Tip/Pos_T"+ax][0] for ax in "XY"]).T
    expected=np.interp(t,knots,x["travel"])*1000
    if np.max(np.linalg.norm(delta-np.c_[expected,np.zeros_like(t)],axis=1))>.03:
        raise ValueError(f"Guide direction or stroke amplitude mismatch: {delta[-1]} vs {expected[-1]} mm")
    xy=np.array([y["Bodies/Block/Pos_T"+ax] for ax in "XY"]).T*.001@transform
    # With no roll or pitch, unwrap yaw from the independently output angular velocity.
    w=y["Bodies/Block/Vel_RZ"]
    yaw=np.r_[0,np.cumsum(.5*(w[:-1]+w[1:])*np.diff(t))]
    flat=y["Bodies/Block/Pos_YAW"]
    if np.ptp(flat)>0:
        # Some RPLT channels are degrees even when angular rates use radians/s.
        if min(np.max(abs(yaw-(flat-flat[0])*scale)) for scale in [1.,np.pi/180])>.012:
            raise ValueError("Commercial yaw and angular rate disagree")
    force=np.hypot(*[y[f"Contact/Solid Contact/Push/F{axis}_SolidContact"] for axis in "XY"])
    save(work/(key+"-recurdyn.csv"),t,xy-xy[0],yaw,force)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("work",type=Path)
    p.add_argument("--cases",nargs="+")
    p.add_argument("--pads",action="store_true")
    a=p.parse_args()
    records=json.loads((OUT/"push-inputs/drive.json").read_text())
    with local_recurdyn_slot():
        for key in a.cases or records:
            run(a.work,key,records[key],a.pads)
