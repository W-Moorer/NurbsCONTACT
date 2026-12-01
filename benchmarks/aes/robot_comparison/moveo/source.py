"""Read the original Moveo assembly transforms and the authored CAD display meshes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import require_site

if __name__ == "__main__":
    require_site("prepare")
import hashlib
import io
import json
import re
import struct
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path, PureWindowsPath
import numpy as np
import olefile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
BUILD=ROOT/"build/robot-comparison/moveo"
OUT=ROOT/"results/aes/robot-comparison/moveo"
REV="0866a92501277636f76000a195d8a16d44b5b476"
URL=f"https://codeload.github.com/BCN3D/BCN3D-Moveo/zip/{REV}"
ARCHIVE_SHA="dc47ca9af32bf733faed299e9e672ef25954604f241d611537ddc9ec5fcff160"


def decompress(stream):
    offset=16;chunks=[]
    while True:
        size,n=struct.unpack_from("<2I",stream,offset);offset+=8
        if not size:break
        raw=zlib.decompress(stream[offset:offset+n]);offset+=n
        if len(raw)!=size:raise ValueError("incomplete CAD stream")
        chunks.append(raw)
    return b"".join(chunks)


def tesselation(data):
    with olefile.OleFileIO(io.BytesIO(data)) as f:
        raw=decompress(f.openstream("Contents/DisplayLists__ZLB").read())
    points=[];faces=[];sizes=[]
    for match in re.finditer(re.escape(struct.pack("<I",4)),raw):
        i=match.start()-8
        if i<0 or i>len(raw)-48:continue
        ntri,nstrip,_,capacity,grow,n=struct.unpack_from("<6I",raw,i)
        if not (ntri>0 and 0<nstrip<100000 and nstrip==n and capacity>=n and 0<grow<100000):continue
        j=i+24+4*n
        if j>=len(raw)-20:continue
        item,_,_,npts=struct.unpack_from("<4I",raw,j)
        if item!=12 or npts>1000000 or npts<ntri:continue
        counts=np.frombuffer(raw,dtype="<u4",count=n,offset=i+24).astype(np.int64)
        if sum(counts)!=npts or np.min(counts)<3:continue
        start=j+16;end=start+12*npts
        if end+16+12*npts>len(raw):continue
        norm_header=struct.unpack_from("<4I",raw,end)
        if norm_header[0]!=12 or norm_header[-1]!=npts:continue
        v=np.frombuffer(raw,dtype="<f4",offset=start,count=3*npts).reshape((-1,3)).astype(float)
        vn=np.frombuffer(raw,dtype="<f4",offset=end+16,count=3*npts).reshape((-1,3))
        if not np.isfinite(v).all() or np.max(abs(v))>3:continue
        begin=0;tri=[]
        for cnt in counts:
            k=np.arange(begin,begin+cnt-2)
            tri.append(np.column_stack([k,k+1,k+2]))
            begin+=cnt
        tri=np.concatenate(tri)
        normal=np.cross(v[tri[:,1]]-v[tri[:,0]],v[tri[:,2]]-v[tri[:,0]])
        rev=np.einsum("ij,ij->i",normal,vn[tri].mean(axis=1))<0
        tri[rev]=tri[rev][:,[0,2,1]]
        tri=tri[np.linalg.norm(normal,axis=1)>1e-18]
        faces.extend(tri+len(points));points.extend(v);sizes.append((ntri,len(tri)))
    return np.array(points),np.array(faces,dtype=int).reshape((-1,3)),sizes


def instances(raw):
    with olefile.OleFileIO(io.BytesIO(raw)) as o:
        xml=ET.fromstring(decompress(o.openstream("swXmlContents/COMPINSTANCETREE__ZLB").read()))
    tag=lambda x:x.tag.rsplit("}",1)[-1]
    models={e.attrib["id"]:e for e in xml.iter() if tag(e)=="swModel"}
    files={e.attrib["id"]:PureWindowsPath(e.attrib["swPath"]).name for e in xml.iter() if tag(e)=="swFile"}
    root=next(e.get("swModelRef") for e in xml.iter() if tag(e)=="swConfiguration")
    def walk(idx,chain,base):
        model=models[idx];refs=[r for r in model if tag(r)=="swReference"]
        if not refs:
            yield chain,files[model.get("swFileRef")],base
        for ref in refs:
            if ref.get("swSuppressed")=="YES" or not ref.get("swTransform"):continue
            m=np.fromstring(ref.get("swTransform"),sep=" ").reshape(4,4).T
            yield from walk(ref.get("swModelRef"),chain+"/"+ref.get("swName")+"#"+ref.get("swReferenceNumber"),base@m)
    return list(walk(root,"",np.eye(4)))


def run():
    BUILD.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    archive=BUILD/"moveo.zip"
    if not archive.exists():urllib.request.urlretrieve(URL,archive)
    if hashlib.file_digest(archive.open("rb"),"sha256").hexdigest()!=ARCHIVE_SHA:
        raise ValueError("Moveo source archive is different from the audited revision")
    meshdir=BUILD/"author-meshes";meshdir.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as f:
        files={Path(a).name.lower():a for a in f.namelist() if "/CAD files/" in a}
        read=lambda name:f.read(files[name.lower()])
        wrist=instances(read("4M.SLDASM"));robot=instances(read("BCN3D Moveo assembly.SLDASM"))
        allnames={name for _,name,_ in wrist+robot}
        part_shapes={};mixed={}
        for name in sorted(allnames):
            if name.lower() not in files:continue
            path=meshdir/(Path(name).stem+".npz")
            if not path.exists():
                v,t,sizes=tesselation(read(name))
                if len(t):np.savez_compressed(path,v=v,f=t)
            if path.exists():
                with np.load(path) as nd:
                    v=nd["v"];part_shapes[name]=[v.min(axis=0).tolist(),v.max(axis=0).tolist()]
            else:mixed[name]="No authored triangle strip found"
        def pack(items):
            return [{"path":p,"name":name,"matrix":m.tolist()} for p,name,m in items if name in part_shapes]
        (BUILD/"assembly.json").write_text(json.dumps({"robot":pack(robot),"wrist":pack(wrist),"missing":mixed}))
        def find_ends(name):
            axis=end=None
            for p,part,m in wrist:
                if part==name:
                    v=np.load(meshdir/(Path(part).stem+".npz"))["v"]@m[:3,:3].T+m[:3,3]
                    yield p,v
        bearings=dict(find_ends("8mm Bearing.SLDPRT"))
        shaft=next(find_ends("Barra llisa 8mm x 80mm.SLDPRT"))[1]
        xyz=(shaft.max(0)+shaft.min(0))/2
        centers=np.array([(v.max(0)+v.min(0))/2 for p,v in bearings.items()
                          if p.endswith(("#2","#3"))])
        axis=centers[0]-centers[1];span=np.linalg.norm(axis);axis/=span
        if axis[2]<0:axis=-axis
        midpoint=centers.mean(0)
        # Define the tool point by the two authored fingertip extremities.
        tips=[]
        for jaw in ("Gripper Left B.SLDPRT","Gripper Right B.SLDPRT"):
            _,v=next(find_ends(jaw));v-=midpoint
            radial=v-np.outer(v@axis,axis);rr=np.linalg.norm(radial,axis=1)
            tips.append(v[rr>=max(rr)-.0001].mean(axis=0))
        tool=np.mean(tips,axis=0)
        x=tool-axis*(tool@axis);x/=np.linalg.norm(x)
        # A deliberate 4 degree transverse offset makes the test torque eccentric.
        x=np.cos(np.deg2rad(4))*x+np.sin(np.deg2rad(4))*np.cross(axis,x)
        basis=np.column_stack([x,np.cross(axis,x),axis])
        geom={"upstream_commit":REV,"archive_sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),
          "manual":"User Manual BCN3D Moveo pp. 23–24, steps 3 and 5","bom":"rows 14 and 15, 80 mm chrome rod and 608ZZ 8 × 22 × 7 mm",
          "bearing_centers_author_m":centers.tolist(),"span_m":span,"pin_center_author_m":xyz.tolist(),
          "basis_columns_in_author":basis.tolist(),"origin_author_m":midpoint.tolist(),
          "tool_benchmark_m":(basis.T@tool).tolist(),"fingertips_author_m":(midpoint+tips).tolist(),
          "wrist_part_instances":len(wrist),"root_part_instances":len(robot),"rendered_wrist_instances":len(pack(wrist)),
          "rendered_robot_instances":len(pack(robot)),"missing_render_meshes":mixed,
          "original_pin_m":[.004,.080],"original_bearing_m":[.004,.011,.007]}
        if not (.070<span<.075 and np.linalg.norm(xyz-midpoint)<1e-5):raise ValueError(geom)
        evidence={}
        for name,axisindex in [("8mm Bearing",0),("Barra llisa 8mm x 80mm",1)]:
            v=np.load(meshdir/(name+".npz"))["v"];coords=np.delete(v,axisindex,axis=1)
            radius=np.linalg.norm(coords,axis=1);on_land=abs(radius-.004)<1e-8
            ends=v[on_land,axisindex];raw=read(name+".SLDPRT")
            evidence[name]={"original_git_blob_sha1":hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest(),
                "axis_in_part":axisindex,"four_mm_radius_land_limits_m":[float(ends.min()),float(ends.max())],
                "full_part_axial_limits_m":[float(v[:,axisindex].min()),float(v[:,axisindex].max())]}
        geom["working_face_evidence"]=evidence
        (OUT/"geometry.json").write_text(json.dumps(geom,indent=2,ensure_ascii=False),encoding="utf8")
        (OUT/"BCN3D-LICENSE.txt").write_bytes(f.read(next(n for n in f.namelist() if n.endswith("/LICENSE"))))
        print(json.dumps(geom,ensure_ascii=True))


if __name__=="__main__":run()
