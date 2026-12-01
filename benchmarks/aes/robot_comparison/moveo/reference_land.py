"""Direct parametric minimization over both physical profiles, independent of the HHT section query."""
import math
import numpy as np
from numba import njit
from model import BORE,CHAMFER,HALF,K,R,SPAN,WIDTH,COM


@njit(cache=True)
def gap_at_angle(phi,origin,rot,center):
    # On each of the three pin segments, world xyz is affine in axial u.
    # On each bore segment radius is affine in world z. Their radial
    # difference is convex along u, so its maximum occurs at an endpoint.
    cp,sp=math.cos(phi),math.sin(phi)
    vx,vy,vz=(rot[0,0]*cp+rot[0,1]*sp,rot[1,0]*cp+rot[1,1]*sp,rot[2,0]*cp+rot[2,1]*sp)
    best=-1.;bx=0.;by=0.;bz=0.
    for seg in range(3):
        if seg==0: lo,hi,s,c=-HALF,-HALF+CHAMFER,1.,R+HALF-CHAMFER
        elif seg==1:lo,hi,s,c=-HALF+CHAMFER,HALF-CHAMFER,0.,R
        else:lo,hi,s,c=HALF-CHAMFER,HALF,-1.,R+HALF-CHAMFER
        ox,oy,oz=origin[0]+c*vx,origin[1]+c*vy,origin[2]+c*vz
        dx,dy,du=rot[0,2]+s*vx,rot[1,2]+s*vy,rot[2,2]+s*vz
        for which in range(6):
            if which==0:u=lo
            elif which==1:u=hi
            else:
                dz=(-WIDTH/2,-WIDTH/2+CHAMFER,WIDTH/2-CHAMFER,WIDTH/2)[which-2]
                u=(center+dz-oz)/du
            if u<lo-1.e-14 or u>hi+1.e-14:continue
            x,y,z=ox+u*dx,oy+u*dy,oz+u*du
            if abs(z-center)>WIDTH/2+1e-14:continue
            radial=math.sqrt(x*x+y*y)
            bore=BORE+max(0.,abs(z-center)-WIDTH/2+CHAMFER)
            depth=radial-bore
            if depth>best:best,bx,by,bz=depth,x/radial,y/radial,z
    return best,bx,by,bz


@njit(cache=True)
def wrench(com,rot):
    origin=com-rot@COM;f=np.zeros(3);m=np.zeros(3);rx=np.zeros(2)
    for i in range(2):
        center=(i-.5)*SPAN;step=2*math.pi/24
        peak=-1.;arg=0.
        for j in range(24):
            phi=j*step;val=gap_at_angle(phi,origin,rot,center)[0]
            if val>peak:peak,arg=val,phi
        a,b=arg-step,arg+step;gr=(math.sqrt(5)-1)/2
        x=b-gr*(b-a);y=a+gr*(b-a)
        vx=gap_at_angle(x,origin,rot,center)[0];vy=gap_at_angle(y,origin,rot,center)[0]
        for _ in range(31):
            if vx<vy:
                a=x;x=y;vx=vy;y=a+gr*(b-a);vy=gap_at_angle(y,origin,rot,center)[0]
            else:
                b=y;y=x;vy=vx;x=b-gr*(b-a);vx=gap_at_angle(x,origin,rot,center)[0]
        depth,nx,ny,z=gap_at_angle((a+b)/2,origin,rot,center)
        magnitude=-K*max(0.,depth);ff=np.array([magnitude*nx,magnitude*ny,0.])
        r=BORE+max(0.,abs(z-center)-WIDTH/2+CHAMFER)
        f+=ff;m+=np.cross(np.array([r*nx,r*ny,z])-com,ff);rx[i]=ff[0]
    return f,m,rx
