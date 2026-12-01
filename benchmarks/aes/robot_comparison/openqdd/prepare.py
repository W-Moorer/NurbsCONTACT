"""Fetch the pinned OpenQDD STEP and recover the original placed assembly components."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import require_site

if __name__ == "__main__":
    require_site("prepare")

import hashlib
import json
from time import perf_counter
from urllib.request import urlopen
import zipfile

import numpy as np
import trimesh
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ShapeTool


ROOT=Path(__file__).resolve().parents[4]
WORK=ROOT/"build/robot-comparison/openqdd"
RESULT=ROOT/"results/aes/robot-comparison/openqdd"
SHA="276814f67ca6acf711460575916eab09e7a21519"
ASSET="OpenQDD V1 STEP.zip"


def fetch():
    WORK.mkdir(parents=True,exist_ok=True)
    dest=WORK/ASSET
    if not dest.exists():
        with urlopen(f"https://raw.githubusercontent.com/aaedmusa/OpenQDD-V1/{SHA}/{ASSET.replace(' ','%20')}",timeout=90) as src:
            dest.write_bytes(src.read())
    path=WORK/"source/OpenQDD V1 STEP/OpenQDD V1.stp"
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(dest) as archive:
            path.write_bytes(archive.read("OpenQDD V1 STEP/OpenQDD V1.stp"))
    return path


def components(path):
    rd=STEPCAFControl_Reader()
    doc=TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
    if rd.ReadFile(str(path))!=IFSelect_RetDone or not rd.Transfer(doc):
        raise ValueError("OpenQDD STEP reader failed")
    tool=XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    roots=TDF_LabelSequence()
    tool.GetFreeShapes(roots)
    def visit(instance,parent):
        definition=TDF_Label()
        if not XCAFDoc_ShapeTool.GetReferredShape_s(instance,definition):
            definition=instance
        sub=TDF_LabelSequence()
        if XCAFDoc_ShapeTool.GetComponents_s(definition,sub) and sub.Length():
            location=parent.Multiplied(XCAFDoc_ShapeTool.GetLocation_s(instance))
            for i in range(1,sub.Length()+1):
                yield from visit(sub.Value(i),location)
        else:
            attr=TDataStd_Name()
            label=attr.Get().ToExtString() if definition.FindAttribute(TDataStd_Name.GetID_s(),attr) else "unnamed"
            yield label,XCAFDoc_ShapeTool.GetShape_s(instance).Moved(parent)
    for i in range(1,roots.Length()+1):
        yield from visit(roots.Value(i),TopLoc_Location())


def faces(shape):
    x=TopExp_Explorer(shape,TopAbs_FACE)
    while x.More():
        yield TopoDS.Face_s(x.Current())
        x.Next()


def mesh(shape,deflection):
    BRepMesh_IncrementalMesh(shape,deflection,False,.17,True)
    v=[];f=[]
    for face in faces(shape):
        loc=TopLoc_Location()
        tr=BRep_Tool.Triangulation_s(face,loc)
        if tr is None:
            continue
        base=len(v)
        v.extend([tr.Node(i).Transformed(loc.Transformation()).Coord() for i in range(1,tr.NbNodes()+1)])
        ff=np.array([tr.Triangle(i).Get() for i in range(1,tr.NbTriangles()+1)])+base-1
        f.extend(ff[:,[0,2,1]] if face.Orientation()==TopAbs_REVERSED else ff)
    m=trimesh.Trimesh(vertices=v,faces=f,process=True,validate=False)
    m.update_faces(m.nondegenerate_faces(height=1e-7))
    m.remove_unreferenced_vertices()
    return m


def main():
    start=perf_counter()
    path=fetch()
    work=WORK/"parts"
    work.mkdir(exist_ok=True)
    manifest=[]
    placed=list(enumerate(components(path)))
    def isgear(name):
        return "helical" in name.lower() or "gearbox(64" in name.lower()
    placed.sort(key=lambda item:not isgear(item[1][0]))
    for i,(name,s) in placed:
        key=f"part{i:03d}"
        gear=isgear(name)
        m=mesh(s,.04 if gear else .20)
        if not len(m.faces):
            continue
        m.export(work/(key+".ply"))
        row={"id":key,"name":name,"triangles":len(m.faces),"bbox_mm":m.bounds.tolist()}
        if gear:
            w=STEPControl_Writer();w.Transfer(s,STEPControl_AsIs);w.Write(str(work/(key+".step")))
            cs=[]
            for face in faces(s):
                bf=BRepAdaptor_Surface(face)
                if "Cylinder" in str(bf.GetType()):
                    cyl=bf.Cylinder()
                    gp=GProp_GProps();BRepGProp.SurfaceProperties_s(face,gp)
                    cs.append([gp.Mass(),cyl.Radius(),list(cyl.Axis().Location().Coord()),list(cyl.Axis().Direction().Coord())])
            row["cylinders"]=sorted(cs,key=lambda a:-a[0])[:12]
        manifest.append(row)
        (WORK/"parts_progress.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
        print(key,name,len(m.faces),flush=True)
    result={"source":"https://github.com/aaedmusa/OpenQDD-V1","commit":SHA,"step_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "zip_sha256":hashlib.sha256((WORK/ASSET).read_bytes()).hexdigest(),"elapsed_s":perf_counter()-start,"parts":manifest}
    (WORK/"assembly.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
