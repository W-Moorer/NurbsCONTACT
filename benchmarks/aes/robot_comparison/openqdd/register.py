"""Index the four free gears within one tooth pitch before the dynamometer run."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import require_site

if __name__ == "__main__":
    require_site("prepare")

import json

import numpy as np
import trimesh
from tooth_mesh import WORK,radial_profile


def minimum_radial_distance(matrix,angles,radii,station):
    target=np.array(station)
    x=matrix[...,0]+target[0]
    y=matrix[...,1]+target[1]
    return np.hypot(x,y),np.arctan2(y,x)


def rotate_points(poly,angles):
    p=poly[:,0]+1j*poly[:,1]
    z=np.exp(1j*angles[:,None])*p
    return np.stack([z.real,z.imag],axis=2)


def main():
    parts=json.loads((WORK/"parts_progress.json").read_text())
    rows=[next(d for d in parts if d["id"]==f"part{i:03d}") for i in [9,4,10,11,12]]
    teeth=[64,8,28,28,28];zlevels=[48.02,50.75,53.5,56.25,58.98]
    centers=[];profiles=[]
    for i,(row,n) in enumerate(zip(rows,teeth,strict=True)):
        m=trimesh.load(WORK/"parts"/(row["id"]+".ply"),process=False)
        ctr=np.array(row["cylinders"][0][2])[[0,2]]*[1,-1] if i>=2 else np.zeros(2)
        centers.append(ctr)
        na=n*48
        angles=np.arange(na)*(2*np.pi/na)
        layers=[]
        cache=WORK/(row["id"]+"-radial48.npz")
        if cache.exists():
            rr=np.load(cache)["radius"]
        else:
            rr=[]
            for z in zlevels:
                seg=trimesh.intersections.mesh_plane(m,[0,1,0],[0,z,0])[:,:,[0,2]]*[1,-1]-ctr
                rr.append(radial_profile(seg,angles,i==0))
            np.savez_compressed(cache,radius=rr)
        for radius in rr:
            layers.append((angles,radius,np.c_[radius*np.cos(angles),radius*np.sin(angles)]))
        profiles.append(layers)
        print("registered section samples",row["id"],flush=True)
    ps=np.linspace(-np.pi/28,np.pi/28,81)
    ss=np.linspace(-np.pi/8,np.pi/8,181)
    def lookup(angle,r):
        a=angle*(len(r)/(2*np.pi));i=np.floor(a).astype(np.int32);f=a-i
        return (1-f)*r[i%len(r)]+f*r[(i+1)%len(r)]
    scores=[];zero=[]
    for p in range(2,5):
        ring=np.full(len(ps),np.inf)
        lower=np.full((len(ss),len(ps)),np.inf)
        for a,b,c in zip(profiles[0],profiles[1],profiles[p],strict=True):
            ang,r,poly=c
            rr,tt=minimum_radial_distance(rotate_points(poly,ps),ang,r,centers[p])
            ring=np.minimum(ring,np.min(lookup(tt,a[1])-rr,axis=1))
            # Only samples in reach of the sun can define its minimum clearance.
            keep=np.min(rr,axis=0)<max(b[1])+1.5
            rr,tt=rr[:,keep],tt[:,keep]
            for j,sun in enumerate(ss):
                g=rr-lookup(tt-sun,b[1])
                lower[j]=np.minimum(lower[j],np.min(g,axis=1))
        score=np.minimum(lower,ring[None,:])
        scores.append(score)
        zero.append([float(ring[len(ps)//2]),float(lower[len(ss)//2,len(ps)//2])])
        print("tested pair",p,flush=True)
    per=np.array([np.max(s,axis=1) for s in scores])
    j=int(np.argmax(np.min(per,axis=0)))
    indices=[int(np.argmax(s[j])) for s in scores]
    phase=[0.,float(ss[j]),*[float(ps[i]) for i in indices]]
    result={"phase_rad":phase,"source_min_radial_clearance_mm_ring_sun_by_planet":zero,
            "registered_min_radial_clearance_mm_by_planet":per[:,j].tolist(),
            "axial_validation_y_mm":zlevels,"angular_samples_per_tooth":48,
            "method":"Maximize worst of six radial clearance estimates at five transverse sections by indexing the four free gear rotations within one tooth pitch."}
    (WORK/"registration.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
