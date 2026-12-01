"""Six-DOF geometry, compliant wrist, common observables, and operating cases in SI."""
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[name]="1"
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[4]
WORK=ROOT/"build/robot-comparison/nist"
OUT=ROOT/"results/aes/robot-comparison/nist"
GEO=OUT/"geometry"
M=.25
I=.00014
DRIVE=.50
K=60000.
MU=.12
SPRING=1050.
DAMP=3.
SPAN=.18
DURATION=.14
OUTPUT=.0005
TARGET=.007
LOCS=np.array([[0.,0.,0.],[0.,0.,-.020]])
SIDE=np.array([[SPAN,0,0],[-SPAN,0,0],[0,SPAN,0],[0,-SPAN,0]])
COLUMNS="time_s,depth_m,axial_reaction_N,wrist_Mx_Nm,wrist_My_Nm,bending_Nm,tip_x_m,tip_y_m,axis_tilt_rad,wrist_x_m,wrist_y_m,wrist_z_m,qw,qx,qy,qz,fx_N,fy_N,fz_N,mz_Nm,ncontacts".split(",")


def rotation(q):
    w,x,y,z=q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])


def start(bias_mm,tilt_deg):
    a=np.deg2rad(tilt_deg)
    q=np.array([np.cos(a/2),0.,np.sin(a/2),0.])
    r=rotation(q)
    tip=np.array([bias_mm/1000,0.,.00025+.0016*abs(np.sin(a))])
    center=tip-r@np.array([0.,0.,-.055])
    return q,center


class Wrist:
    def __init__(self,bias_mm,tilt_deg):
        self.q,self.com=start(bias_mm,tilt_deg)
        self.anchor=self.com+(LOCS@rotation(self.q).T)[:,None,:]+SIDE[None,:,:]

    def load(self,x,r,v,omega):
        arms=LOCS@r.T
        points=x+arms
        speeds=v+np.cross(omega,arms)
        delta=self.anchor-points[:,None,:]
        length=np.linalg.norm(delta,axis=2)
        unit=delta/length[:,:,None]
        closing=(unit*speeds[:,None,:]).sum(axis=2)
        force=((SPRING*(length-SPAN)-DAMP*closing)[:,:,None]*unit).sum(axis=1)
        return force.sum(axis=0),np.cross(arms,force).sum(axis=0)


def obs(t,x,q,f,m,count):
    r=rotation(q);tip=x+r@np.array([0.,0.,-.055])
    return [t,-tip[2],f[2],m[0],m[1],np.hypot(m[0],m[1]),tip[0],tip[1],
            np.arctan2(np.hypot(r[0,2],r[1,2]),r[2,2]),*x,*q,*f,m[2],count]


def summary(a):
    assert a.shape[1]==len(COLUMNS) and np.isfinite(a).all() and a[0,0]==0
    np.testing.assert_allclose(a[:,0],np.arange(round(DURATION/OUTPUT)+1)*OUTPUT,atol=1e-10,rtol=0)
    depth=a[:,1]; reached=np.flatnonzero(depth>=TARGET)
    quiet=a[-1,1]-a[-1-round(.020/OUTPUT),1]
    state="inserted" if len(reached) else ("stalled" if abs(quiet)<.00020 and np.mean(a[-40:,2])>.15 else "incomplete")
    # The active bore is far from the 10 mm local model edge; the tip's planar radial
    # distance and extremal component envelope are audited per trajectory.
    closest=np.max(abs(a[:,6:8]))
    assert closest+max(abs(.055*np.sin(a[:,8])))+.0029<.010, "peg left the certified local CAD neighborhood"
    return dict(outcome=state,first_target_time_s=a[reached[0],0] if len(reached) else None,
        final_depth_mm=1000*depth[-1],max_depth_mm=1000*max(depth),
        last_20ms_depth_change_mm=1000*quiet,peak_axial_N=max(a[:,2]),min_axial_N=min(a[:,2]),
        peak_bending_Nm=max(a[:,5]),axial_impulse_Ns=np.trapezoid(a[:,2],a[:,0]),
        max_tip_lateral_distance_m=closest,output_intervals=len(a)-1)
