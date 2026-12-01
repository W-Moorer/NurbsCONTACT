"""Materialize and audit NIST ATB1 site 9; source lengths in mm, solver files in m."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import require_site

if __name__ == "__main__":
    require_site("prepare")
import argparse,zipfile,hashlib,io,json,time
import numpy as np
from scipy.spatial import ConvexHull
import trimesh

ROOT=Path(__file__).resolve().parents[4]
WORK=ROOT/"build/robot-comparison/nist"
OUT=ROOT/"results/aes/robot-comparison/nist"
DB="https://www.nist.gov/el/intelligent-systems-division-73500/robotic-grasping-and-manipulation-assembly/assembly"
ZIP="https://www.nist.gov/document/taskboard1stlzip"
SHA="09f24f40e8f8f30b06e1d96df101a0a6c0852e03697a3ca5a28ed2a00af26e15"
PEG="KET4_Square_4mm.STL"
PLATE="GMC_Laser_Plate_Virtual.STL"


def sha(blob): return hashlib.sha256(blob).hexdigest()


def write_solid(mesh,path):
    import cadquery as cq
    # Merge coplanar triangles, then construct one trimmed planar face per facet.
    m=mesh.copy();m.fix_normals()
    h=ConvexHull(m.vertices)
    groups={}
    for eq,idx in zip(h.equations,h.simplices):
        key=tuple(np.round(eq,6)); groups.setdefault(key,set()).update(idx)
    faces=[]
    for plane,points in groups.items():
        verts=m.vertices[list(points)];n=np.array(plane[:3]);n/=np.linalg.norm(n)
        local=verts-verts.mean(0);u=local[0]/np.linalg.norm(local[0]);v=np.cross(n,u)
        xy=local@np.column_stack((u,v)); hull=ConvexHull(xy)
        ring=verts[hull.vertices]
        wire=cq.Wire.makePolygon([cq.Vector(*s) for s in ring],close=True)
        faces.append(cq.Face.makeFromWires(wire))
    model=cq.Solid.makeSolid(cq.Shell.makeShell(faces))
    assert model.isValid() and abs(model.Volume()-m.volume)<max(1e-4,1e-6*m.volume)
    cq.exporters.export(model,str(path))
    return len(faces)


def make():
    import requests
    WORK.mkdir(exist_ok=True,parents=True);OUT.mkdir(exist_ok=True,parents=True)
    src=WORK/"stl.zip"
    if not src.is_file():
        rr=requests.get(ZIP,timeout=120);rr.raise_for_status();src.write_bytes(rr.content)
    assert sha(src.read_bytes())==SHA
    start=time.perf_counter()
    with zipfile.ZipFile(src) as z:
        raw={k:z.read(k) for k in (PEG,PLATE)}
    get=lambda name:trimesh.load(io.BytesIO(raw[name]),file_type="stl",process=True,force="mesh")
    peg,board=get(PEG),get(PLATE)
    target=board.vertices[(abs(board.vertices[:,0]-191.45)<3.5)&(abs(board.vertices[:,1]-197.18)<3.5)]
    assert len(target)==8
    lo=target.min(0);hi=target.max(0);half=(hi-lo)[:2]/2; thick=hi[2]-lo[2]
    np.testing.assert_allclose(half*2,[4.11,4.11],atol=2e-5)
    np.testing.assert_allclose(peg.extents,[4,4,50],atol=1e-6)
    # Peg reference coordinates are relative to the wrist/COM, 5 mm behind its back.
    peg.vertices=(peg.vertices-[2,2,-5])*[1,-1,-1]
    meshes={"peg":peg}
    h=10.;a,b=half
    for i,(x0,x1,y0,y1) in enumerate([(-h,-a,-h,h),(a,h,-h,h),(-a,a,-h,-b),(-a,a,b,h)]):
        m=trimesh.creation.box([x1-x0,y1-y0,thick])
        m.apply_translation([(x0+x1)/2,(y0+y1)/2,-thick/2]);meshes[f"wall{i}"]=m
    extract_s=time.perf_counter()-start
    output_mesh=OUT/"geometry";output_mesh.mkdir(exist_ok=True)
    rows=[];st=time.perf_counter()
    for name,m in meshes.items():
        m.fix_normals()
        m_si=m.copy();m_si.apply_scale(.001)
        (output_mesh/f"{name}.obj").write_text(trimesh.exchange.obj.export_obj(m_si,digits=14,include_normals=False),encoding="ascii")
        rows.append(dict(name=name,vertices=len(m.vertices),triangles=len(m.faces),mesh_sha256=sha((output_mesh/f"{name}.obj").read_bytes())))
    mesh_s=time.perf_counter()-st;st=time.perf_counter()
    for row in rows:
        nm=row["name"];row["cad_planar_faces"]=write_solid(meshes[nm],output_mesh/f"{nm}.step")
    step_s=time.perf_counter()-st
    manifest=dict(source_url=ZIP,project_url=DB,source_sha256=SHA,source_parts={nm:sha(x) for nm,x in raw.items()},
        sources_cad_url="https://www.nist.gov/document/task-board-1-cad-zip",source_solidworks_members=["KET4_Square_4mm.SLDPRT","GMC_Laser_Plate_Virtual.SLDPRT"],
        hole_center_board_xy_mm=((lo+hi)/2)[:2].tolist(),hole_bounds_mm=[lo.tolist(),hi.tolist()],hole_width_xy_mm=(2*half).tolist(),
        per_side_nominal_clearance_mm=(half-2).tolist(),board_dimensions_mm=board.extents.tolist(),chamfer_mm=.4,
        machined_manufacturing_tolerance="not specified by the supplied mesh; nominal geometry measured from official NIST files",
        half_local_domain_mm=h,peg_length_mm=50.,peg_width_mm=4.,wrist_to_tip_mm=55.,geometry=rows,
        local_scope="A 20 x 20 mm box around the real hole. Four disjoint convex portions tile the same local solid; interior bore and top/bottom stay open. The square crown retains the official triangles.",
        native_scope="Planar STEP B-reps reconstructed from official mesh facet planes; commercial SolidWorks part readers are not required.")
    (OUT/"geometry.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return dict(source_read_and_extract_s=extract_s,mesh_export_s=mesh_s,cad_face_merge_and_step_export_s=step_s)


if __name__=="__main__":print(json.dumps(make(),indent=2))
