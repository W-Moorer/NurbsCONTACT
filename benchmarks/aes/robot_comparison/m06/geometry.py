"""Build working-tooth convex meshes and a conforming volume mesh from the actual M06 STEP faces."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import require_site

if __name__ == "__main__":
    require_site("prepare")
import argparse
import csv
import hashlib
import json
from time import perf_counter

import cadquery as cq
import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "results/gears/models"


def rotate(points, angle):
    c, s = np.cos(angle), np.sin(angle)
    return points @ np.array([[c,s,0],[-s,c,0],[0,0,1]])


def profile(faces, subdivisions, layers):
    rows=[]
    probes=[]
    # Each tooth in the source STEP has two root transitions, two involute faces, a tip and a root.
    for i,(face,n) in enumerate(zip(faces,[1,subdivisions,3,subdivisions,1,3],strict=True)):
        u0,u1,v0,v1=face.uvBounds()
        if i==3:u0,u1=u1,u0
        surf=face._geomAdaptor()
        uv=lambda u,v: np.array(surf.Value(u0+(u1-u0)*u,v0+(v1-v0)*v).Coord())*1e-3
        rows.append(np.array([[uv(u/n,v/layers) for u in range(n)] for v in range(layers+1)]))
        if i in (1,2,3):
            probes.append(np.array([[uv((u+.5)/n,(v+.5)/layers) for u in range(n)] for v in range(layers)]))
    return np.concatenate(rows,axis=1),np.concatenate(probes,axis=1)


def oriented_hull(verts):
    hull=ConvexHull(verts)
    faces=hull.simplices.copy()
    t=verts[faces]
    flip=(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])*hull.equations[:,:3]).sum(1)<0
    faces[flip]=faces[flip,::-1]
    return faces,hull.equations


def obj(path,verts,faces):
    with path.open("w",encoding="ascii",newline="\n") as f:
        np.savetxt(f,verts,fmt="v %.14g %.14g %.14g")
        np.savetxt(f,faces+1,fmt="f %d %d %d")


def volume(path, source, size):
    """Tetrahedralize the original STEP solid for Drake's compliant pressure field."""
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal",0)
        gmsh.option.setNumber("General.NumThreads",1)
        gmsh.option.setString("Geometry.OCCTargetUnit","M")
        gmsh.model.add(path.stem)
        gmsh.model.occ.importShapes(str(source))
        gmsh.model.occ.synchronize()
        if len(gmsh.model.getEntities(3))!=1: raise ValueError("STEP does not yield one solid")
        gmsh.option.setNumber("Mesh.MeshSizeMin",size/3)
        gmsh.option.setNumber("Mesh.MeshSizeMax",size)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature",18)
        gmsh.model.mesh.generate(3)
        tags,coords,_=gmsh.model.mesh.getNodes()
        order=np.argsort(tags)
        pts=coords.reshape(-1,3)[order]
        sorted_tags=tags[order]
        _,nodes=gmsh.model.mesh.getElementsByType(4)
        tets=np.searchsorted(sorted_tags,nodes).reshape(-1,4)
        p=pts[tets]
        vol=np.einsum("ij,ij->i",np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),p[:,3]-p[:,0])
        if len(tets)==0 or np.min(vol)<=0 or np.max(abs(pts))>.2:raise ValueError("invalid SI volume mesh")
        with path.with_suffix(".vtk").open("w",encoding="ascii",newline="\n") as f:
            f.write("# vtk DataFile Version 3.0\nM06 original STEP\nASCII\nDATASET UNSTRUCTURED_GRID\n")
            f.write(f"POINTS {len(pts)} double\n")
            np.savetxt(f,pts,fmt="%.14g")
            f.write(f"CELLS {len(tets)} {5*len(tets)}\n")
            np.savetxt(f,tets,fmt="4 %d %d %d %d")
            f.write(f"CELL_TYPES {len(tets)}\n"+"10\n"*len(tets))
        boundary=np.concatenate([tets[:,face] for face in ([1,2,3],[0,3,2],[0,1,3],[0,2,1])])
        _,idx,counts=np.unique(np.sort(boundary,axis=1),return_index=True,return_counts=True,axis=0)
        faces=boundary[idx[counts==1]]
        used,inv=np.unique(faces.ravel(),return_inverse=True)
        obj(path.with_suffix(".obj"),pts[used],inv.reshape(-1,3))
        return len(tets),len(faces)
    finally:
        gmsh.finalize()


def prepare(out,nprofile,nhelix,include_volume=True):
    start=perf_counter()
    out.mkdir(parents=True,exist_ok=True)
    parts=[]
    rows=list(csv.DictReader((SOURCE/"reducer.csv").open()))
    for row in rows:
        tic=perf_counter()
        path=SOURCE/row["step"]
        name=path.stem
        z=int(row["teeth"])
        solid=cq.importers.importStep(str(path)).val()
        faces=solid.Faces()
        if len(faces)!=6*z+3:raise ValueError("unexpected STEP face layout")
        layers=nhelix if abs(float(row["helix_deg"]))>0 else 2
        base,probes=profile(faces[:6],nprofile,layers)
        first,last=base[layers//2,[0,-1],:2]
        plus=np.sign(first[0]*last[1]-first[1]*last[0])
        angle=plus*2*np.pi/z
        cad_discrepancy=0.
        for tooth in range(z):
            f=faces[6*tooth+2]
            u0,u1,v0,v1=f.uvBounds()
            tip=np.array(f._geomAdaptor().Value((u0+u1)/2,(v0+v1)/2).Coord())*.001
            first=faces[2]
            a,b,c,d=first.uvBounds()
            ref=np.array(first._geomAdaptor().Value((a+b)/2,(c+d)/2).Coord())*.001
            cad_discrepancy=max(cad_discrepancy,float(np.linalg.norm(tip-rotate(ref,tooth*angle))))
        if cad_discrepancy>1e-8: raise ValueError("tooth indexing or rotational symmetry mismatch")
        ring=np.concatenate([rotate(base,tooth*angle) for tooth in range(z)],axis=1)
        volume_start=perf_counter()
        nt,nf=volume(out/name,path,.030/nprofile) if include_volume else (None,None)
        volume_s=perf_counter()-volume_start if include_volume else 0.
        # Omit only the root land from the convex representation. The partner tip
        # cannot reach it on these fixed shaft axes (checked below).
        toothpoints=base[:,:-2]
        windows=[(0,layers)] if not float(row["helix_deg"]) else [(j,j+1) for j in range(layers)]
        names=[]
        gaps=[]
        for j,(i,k) in enumerate(windows):
            pts=toothpoints[[i,k]].reshape(-1,3)
            tri,planes=oriented_hull(pts)
            file=f"{name}-tooth-{j}.obj"
            obj(out/file,pts,tri)
            names.append(file)
            p=probes[i:k].reshape(-1,3)
            distance=np.max(p@planes[:,:3].T+planes[:,3],axis=1)
            gaps.extend(distance.tolist())
        radial=np.linalg.norm(ring[:,:,:2],axis=2)
        parts.append({**row,"name":name,"shaft":int(row["shaft"]),"tooth_files":names,"pitch_angle":angle,
                      "root_m":float(radial.min()),"tip_m":float(radial.max()),"tetrahedra":nt,"surface_triangles":nf,
                      "tooth_symmetry_error_m":cad_discrepancy,"sampled_supporting_plane_residual_m":[min(gaps),max(gaps)],
                      "volume_preparation_s":volume_s,
                      "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"preprocessing_s":perf_counter()-tic})
    margins=[]
    for a,b in [(parts[0],parts[1]),(parts[2],parts[3])]:
        d=abs(float(a["center_x_mm"])-float(b["center_x_mm"]))*1e-3
        margins.extend([d-a["tip_m"]-b["root_m"],d-b["tip_m"]-a["root_m"]])
    if min(margins)<=0:raise ValueError("partner tip can enter excluded root land")
    meta=dict(parts=parts,root_exclusion_margin_m=margins,profile_samples=nprofile,helical_layers=nhelix,
              generated_volume_meshes=include_volume,
              preprocessing_s=perf_counter()-start)
    (out/"geometry.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")
    return meta


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--profile",type=int,default=8)
    parser.add_argument("--helix",type=int,default=6)
    parser.add_argument("--tooth-only",action="store_true",help="prepare only the convex meshes used by MuJoCo and Drake point contact")
    a=parser.parse_args()
    print(prepare(a.out,a.profile,a.helix,not a.tooth_only)["preprocessing_s"])
