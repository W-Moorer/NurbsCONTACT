"""Sample the actual assembled STEP flank tessellation into solid helical tooth-band meshes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import require_site

if __name__ == "__main__":
    require_site("prepare")

import argparse
import itertools
import json
from time import perf_counter

import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[4]
WORK=ROOT/"build/robot-comparison/openqdd"


def radial_profile(segments,angles,inner):
    # Trace a transverse half-line from the bearing axis to the actual CAD
    # tessellation, retaining the inner ring wall or the outer rotating flank.
    d=np.c_[np.cos(angles),np.sin(angles)]
    x=segments[:,0];v=segments[:,1]-x
    numerator=x[:,0]*v[:,1]-x[:,1]*v[:,0]
    radius=[]
    for ray in d:
        det=ray[0]*v[:,1]-ray[1]*v[:,0]
        good=np.abs(det)>1e-14
        travel=numerator[good]/det[good]
        along=(x[good,0]*ray[1]-x[good,1]*ray[0])/det[good]
        hit=travel[(along>=-1e-9)&(along<=1+1e-9)&(travel>=0)]
        if not len(hit):
            raise ValueError("An angular ray missed the source tooth section")
        radius.append(min(hit) if inner else max(hit))
    return np.array(radius)


def write_vtk(path,v,tet):
    with path.open("w",encoding="ascii") as stream:
        stream.write("# vtk DataFile Version 3.0\nOpenQDD working teeth\nASCII\nDATASET UNSTRUCTURED_GRID\n")
        stream.write(f"POINTS {len(v)} double\n")
        np.savetxt(stream,v,fmt="%.14g")
        stream.write(f"CELLS {len(tet)} {5*len(tet)}\n")
        np.savetxt(stream,np.c_[np.full(len(tet),4),tet],fmt="%d")
        stream.write(f"CELL_TYPES {len(tet)}\n"+"10\n"*len(tet))


def body_mesh(source,center,inner,teeth,sub,levels,directions=None):
    # Z-up engine frame. Source X is preserved, and source +Z maps to -Y.
    source=source.copy()
    source.vertices=np.column_stack([source.vertices[:,0]-center[0],-source.vertices[:,2]+center[2],source.vertices[:,1]-center[1]])
    n=sub*teeth
    a=2*np.pi*(np.arange(n)+.171)/n
    radii=[]
    for z in levels:
        seg=trimesh.intersections.mesh_plane(source,[0,0,1],[0,0,z])
        radii.append(radial_profile(seg[:,:,:2],a,inner))
    radii=np.array(radii)
    # The rear surface lies in the gear material; only the wet flanks participate in contact.
    back = float(radii.max()+2.) if inner else max(float(radii.min()-1.5),1.)
    layers=np.stack([radii,(radii+back)/2,np.full_like(radii,back)],axis=2)
    points=np.stack([layers*np.cos(a)[None,:,None],layers*np.sin(a)[None,:,None],
                     np.broadcast_to(levels[:,None,None],layers.shape)],axis=3).reshape(-1,3)
    def node(ax,t,rad):
        return 3*(ax*n+t%n)+rad
    tet=[]
    keep=np.ones(n,dtype=bool)
    if directions is not None:
        delta=np.angle(np.exp(1j*(a[:,None]-np.asarray(directions)[None,:])))
        # Two tooth pitches to either side of the line of centres, retained through the full face width.
        keep=np.min(abs(delta),axis=1)<2*(2*np.pi/teeth)
    for ax in range(len(levels)-1):
        for ang in range(n):
            if not keep[ang]:
                continue
            for r in range(2):
                # All six tetrahedra share the same 000 -> 111 diagonal.
                for order in itertools.permutations(range(3)):
                    start=np.array([ax,ang,r])
                    idx=[node(*start)]
                    for k in order:
                        start[k]+=1;idx.append(node(*start))
                    tet.append(idx)
    tet=np.array(tet,dtype=int)
    used,tet=np.unique(tet,return_inverse=True)
    tet=tet.reshape(-1,4)
    points=points[used]
    det=np.linalg.det(points[tet[:,1:]]-points[tet[:,:1]])
    if np.min(abs(det))<1e-14:
        raise RuntimeError("Degenerate tetrahedron")
    aidx=np.flatnonzero(det<0)
    tet[aidx,0],tet[aidx,1]=tet[aidx,1].copy(),tet[aidx,0].copy()
    all_faces=tet[:,[[1,2,3],[0,3,2],[0,1,3],[0,2,1]]].reshape(-1,3)
    _,inds,counts=np.unique(np.sort(all_faces,axis=1),axis=0,return_counts=True,return_index=True)
    m=trimesh.Trimesh(points,all_faces[inds[counts==1]],process=False)
    m.remove_unreferenced_vertices()
    if not m.is_watertight or not m.is_volume:
        raise RuntimeError("Working solid mesh must be closed and consistently oriented")
    return m,points,tet


def main():
    parse=argparse.ArgumentParser()
    parse.add_argument("--level",choices=("coarse","fine"),default="coarse")
    arg=parse.parse_args()
    start=perf_counter()
    registration=json.loads((WORK/"registration.json").read_text())
    src=json.loads((WORK/"parts_progress.json").read_text())
    chosen=[next(p for p in src if p["id"]==f"part{i:03d}") for i in [9,4,10,11,12]]
    target=WORK/arg.level
    target.mkdir(parents=True,exist_ok=True)
    rows=[]
    sub,bands = (16,5) if arg.level=="coarse" else (28,9)
    for i,(p,name,count) in enumerate(zip(chosen,["Ring","Sun","Planet1","Planet2","Planet3"],[64,8,28,28,28],strict=True)):
        center=np.array(p["cylinders"][0][2])
        center[1]=53.5
        if i in (0,1):
            center[[0,2]]=0
        levels=np.linspace(-5.499,5.499,bands)
        m=trimesh.load(WORK/"parts"/(p["id"]+".ply"),process=False)
        bearings=[np.arctan2(-q["cylinders"][0][2][2],q["cylinders"][0][2][0]) for q in chosen[2:]]
        directions=bearings if i==0 else None if i==1 else (bearings[i-2],bearings[i-2]+np.pi)
        surf,v,tets=body_mesh(m,center,i==0,count,sub,levels,directions)
        phi=registration["phase_rad"][i]
        rot=np.eye(3)
        rot[:2,:2]=[[np.cos(phi),-np.sin(phi)],[np.sin(phi),np.cos(phi)]]
        surf.vertices=surf.vertices@rot.T
        v=v@rot.T
        # Export metres for the simulation engines.
        surf.apply_scale(.001)
        surf.export(target/(name+".obj"))
        write_vtk(target/(name+".vtk"),v*.001,tets)
        np.savez_compressed(target/(name+".npz"),vertices=surf.vertices,faces=surf.faces)
        ctr_zup=np.array([center[0],-center[2],0.])*.001
        rows.append({"name":name,"step_part":p["id"],"native_center_m":(center*.001).tolist(),"center_m":ctr_zup.tolist(),
                     "phase_rad":phi,"teeth":count,"triangles":len(surf.faces),"tetrahedra":len(tets),"mass_kg":.19 if i==1 else .008,
                     "inertia_kg_m2":5e-5 if i==1 else 2e-6})
        print(name,len(surf.faces),flush=True)
    obj={"level":arg.level,"angular_samples_per_tooth":sub,"axial_levels":bands,
         "tooth_band_source_y_mm":[48.001,58.999],"mesh_elapsed_s":perf_counter()-start,"bodies":rows,
         "motor_amplitude_Nm":.12,"period_s":.04,"dt_s":.0001,"duration_s":.04,
         "shaft_damping_Nms_per_rad":.0002,"pair_stiffness_N_per_m":4e5,"maximum_penetration_m":.002}
    (target/"fixture.json").write_text(json.dumps(obj,indent=2)+"\n")
    with (target/"native.txt").open("w",encoding="utf-8") as dat:
        dat.write("5 "+' '.join(map(str,[obj[k] for k in ["motor_amplitude_Nm","period_s","dt_s","duration_s","pair_stiffness_N_per_m","shaft_damping_Nms_per_rad","maximum_penetration_m"]]))+"\n")
        for b in rows:
            dat.write('"'+(WORK/"parts"/(b["step_part"]+".step")).as_posix()+'" '+' '.join(map(str,b["native_center_m"]+[b["inertia_kg_m2"],b["phase_rad"]]))+"\n")


if __name__=="__main__":
    main()
