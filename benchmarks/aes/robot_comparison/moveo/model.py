"""Moveo wrist pin-fit test. SI except at the RecurDyn MMKS boundary."""
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3];BUILD=ROOT/"build/robot-comparison/moveo";OUT=ROOT/"results/aes/robot-comparison/moveo"
DURATION=.040; OUTPUT=.0001; LOAD=6.; PERIOD=.040
MASS=.45;INERTIA=np.array([.00063,.00215,.00222]);COM=np.array([.052,0,.004])
K=2e5;R=.00395;BORE=.004;OUTER=.011;CHAMFER=.0005;HALF=.040
GEOM=json.loads((OUT/"geometry.json").read_text(encoding="utf8"))
SPAN=GEOM["span_m"];WIDTH=.007;TOOL=np.array(GEOM["tool_benchmark_m"])
PULL=TOOL+np.array([0,0,.024]);ANCHOR=PULL+np.array([.75,0,0])
NAMES=["time_s","tool_x_displacement_mm","tool_y_displacement_mm","tool_z_displacement_mm",
       "lower_contact_x_N","upper_contact_x_N","com_x_m","com_y_m","com_z_m","quat_x","quat_y","quat_z","quat_w"]
GATES={"max_tool_x_error_um":15,"max_tool_x_refinement_um":3,"required_side_changes":"positive and negative radial reactions on each bearing"}


def loading(t,com,A):
    p=com+A@(PULL-COM);v=ANCHOR-p
    return LOAD*math.sin(2*math.pi*t/PERIOD)*v/np.linalg.norm(v),p


def record(t,com,rot,rx):
    tip=com+rot.apply(TOOL-COM)
    return [t,*((tip-TOOL)*1e3),*rx,*com,*rot.as_quat()]


def section(vertices,levels,hollow):
    """Closed polygonal ring or axial pin, with the source's end chamfers."""
    n=len(vertices);xyz=np.concatenate([np.column_stack((vertices*r,np.full(n,z))) for r,z in levels])
    faces=[]
    for a in range(len(levels) if hollow else len(levels)-1):
        b=(a+1)%len(levels)
        for j in range(n):
            k=(j+1)%n;faces.extend([(a*n+j,a*n+k,b*n+k),(a*n+j,b*n+k,b*n+j)])
    if not hollow:
        for j in range(1,n-1):faces.extend([(0,j+1,j),((len(levels)-1)*n,(len(levels)-1)*n+j,(len(levels)-1)*n+j+1)])
    return xyz,np.array(faces,dtype=int)


def meshes(n):
    theta=(np.arange(n)+.5)*2*np.pi/n;circle=np.column_stack([np.cos(theta),np.sin(theta)])
    pin=section(circle,[(R-CHAMFER,-HALF),(R,-HALF+CHAMFER),(R,HALF-CHAMFER),(R-CHAMFER,HALF)],False)
    rings=[];cells=[]
    for z0 in [-SPAN/2,SPAN/2]:
        bot,top=z0-WIDTH/2,z0+WIDTH/2
        levels=[(OUTER,bot),(OUTER,top),(BORE+CHAMFER,top),(BORE,top-CHAMFER),
                (BORE,bot+CHAMFER),(BORE+CHAMFER,bot)]
        rings.append(section(circle,levels,True))
        pieces=[]
        for j in range(n):
            q=np.array([circle[j],circle[(j+1)%n]])
            pts=np.concatenate([np.column_stack([q*r,np.full(2,z)]) for r,z in levels])
            # Convex hull of this closed wedge preserves the conical entrance.
            tri=[]
            for a in range(len(levels)):
                b=(a+1)%len(levels);tri.extend([[2*a,2*b,2*b+1],[2*a,2*b+1,2*a+1]])
            for side in [0,1]:
                for a in range(1,len(levels)-1):tri.append([side,2*a+side,2*(a+1)+side])
            tri=np.array(tri);v=pts[tri]
            sign=np.einsum("ij,ij->i",np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),v.mean(axis=1)-pts.mean(axis=0))<0
            tri[sign]=tri[sign][:,[0,2,1]]
            pieces.append((pts,tri))
        cells.append(pieces)
    return pin,rings,cells


def obj(mesh):
    v,f=mesh
    return ("".join("v %.13g %.13g %.13g\n"%tuple(p) for p in v)+
            "".join("f %d %d %d\n"%tuple(p+1) for p in f)).encode("ascii")


def exact_wrenches(com,A):
    """Directional support of the tilted pin cross section in each finite bore.

    At fixed world z a tilted cylinder intersects a plane in an ellipse.
    Maximise its support over polar angle. The maximum over axial position
    is attained at an endpoint of each cylindrical surface land.
    """
    axis=A[:,2]; origin=com-A@COM;force=np.zeros(3);moment=np.zeros(3);rx=[]
    for center in (-SPAN/2,SPAN/2):
        best=(-np.inf,None,None)
        for z in (center-WIDTH/2+CHAMFER, center+WIDTH/2-CHAMFER):
            for trim in range(2):
                core=origin+(z-origin[2])/axis[2]*axis
                a=axis[:2]/axis[2];v=core[:2].copy()
                if np.linalg.norm(v)<1e-14:v=a if np.linalg.norm(a)>1e-14 else np.array([1.,0.])
                n=v/np.linalg.norm(v)
                for _ in range(4):
                    d=n@a;v=core[:2]+R*(n+a*d)/np.sqrt(1+d*d);n=v/np.linalg.norm(v)
                u=(np.r_[v,z]-origin)@axis
                if trim==0:z+=(np.clip(u,-HALF+CHAMFER,HALF-CHAMFER)-u)*axis[2]
            depth=np.linalg.norm(v)-BORE
            if depth>best[0]:best=(depth,np.r_[n,0.],np.r_[BORE*n,z])
        depth,n,p=best
        f=-K*max(0.,depth)*n
        force+=f;moment+=np.cross(p-com,f);rx.append(f[0])
    return force,moment,rx


def reference(dt):
    from execution_site import require_site
    require_site("reference")
    from scipy.integrate import solve_ivp
    from scipy.spatial.transform import Rotation
    from reference_land import wrench
    initial=np.r_[COM,[0.,0.,0.,1.],np.zeros(6)]
    def rhs(t,s):
        rot=Rotation.from_quat(s[3:7]);A=rot.as_matrix();w=s[10:13]
        f,m,_=wrench(s[:3],A);load,point=loading(t,s[:3],A)
        m+=np.cross(point-s[:3],load)
        q=s[3:6]
        return np.r_[s[7:10],.5*np.r_[s[6]*w+np.cross(q,w),-q@w],(load+f)/MASS,
                     (A.T@m-np.cross(w,INERTIA*w))/INERTIA]
    ts=np.linspace(0,DURATION,1+round(DURATION/OUTPUT))
    sol=solve_ivp(rhs,(0,DURATION),initial,t_eval=ts,method="DOP853",max_step=dt,rtol=2e-9,atol=1e-12)
    if not sol.success:raise RuntimeError(sol.message)
    rows=[]
    for t,s in zip(ts,sol.y.T):
        rot=Rotation.from_quat(s[3:7]);rx=wrench(s[:3],rot.as_matrix())[2]
        rows.append(record(t,s[:3],rot,rx))
    return np.array(rows)
