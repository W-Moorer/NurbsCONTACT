"""Export oriented edges of actual STEP common solids for pressure-moment metrology."""

import argparse
from collections import Counter
import json
from pathlib import Path

import OCP
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepGProp import BRepGProp
from OCP.Geom import Geom_TrimmedCurve
from OCP.GeomConvert import GeomConvert, GeomConvert_BSplineCurveToBezierCurve
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopTools import TopTools_IndexedMapOfShape, TopTools_ListOfShape
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

from cpu_backend_run import digest


def explore(shape, kind):
    it = TopExp_Explorer(shape, kind)
    while it.More():
        yield it.Current()
        it.Next()


def solid(path, pose):
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.TransferRoots():
        raise ValueError(f"STEP import failed for {path.name}")
    transform = gp_Trsf()
    if pose[6]:
        transform.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(*pose[3:6])), pose[6])
    transform.SetTranslationPart(gp_Vec(*(1000 * x for x in pose[:3])))
    return reader.OneShape().Moved(TopLoc_Location(transform))


def controls(edge):
    adaptor = BRepAdaptor_Curve(edge)
    curve = BRep_Tool.Curve_s(edge, 0., 0.)
    trimmed = Geom_TrimmedCurve(curve, adaptor.FirstParameter(), adaptor.LastParameter())
    pieces = GeomConvert_BSplineCurveToBezierCurve(GeomConvert.CurveToBSplineCurve_s(trimmed))
    arcs = []
    for i in range(1, pieces.NbArcs() + 1):
        arc = pieces.Arc(i)
        arcs.append([[*arc.Pole(j).Coord(), arc.Weight(j)] for j in range(1, arc.NbPoles() + 1)])
    return arcs


def annular_end_face(path):
    """Export the upper planar face of the archived 10/8 mm annulus for metrology."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane

    body = solid(path, [0] * 7)
    planar = []
    for shape in explore(body, TopAbs_FACE):
        face = TopoDS.Face_s(shape)
        surface = BRepAdaptor_Surface(face)
        if surface.GetType() == GeomAbs_Plane:
            planar.append((surface.Plane().Location().Z(), face))
    if len(planar) != 2:
        raise ValueError("Expected the two planar end faces of the inspection ring")
    _, face = max(planar, key=lambda pair: pair[0])
    edges = []
    row = []
    for i, shape in enumerate(explore(face, TopAbs_EDGE), 1):
        edge = TopoDS.Edge_s(shape)
        row.append(i if edge.Orientation() == TopAbs_FORWARD else -i)
        edges.append(dict(id=i, spans=controls(edge)))
    if len(edges) != 2:
        raise ValueError("Expected inner and outer circular edges")
    return dict(occt_binding=OCP.__version__, step_sha256=digest(path),
                region=dict(center_mm=[-1, -2, 0], face_edges=[row], edges=edges))


def extract(a, b, *, moment_origin=None, filler=None):
    op = BRepAlgoAPI_Common() if filler is None else BRepAlgoAPI_Common(filler)
    args, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
    args.Append(a)
    tools.Append(b)
    op.SetArguments(args)
    op.SetTools(tools)
    op.SetNonDestructive(True)
    op.Build()
    if not op.IsDone():
        raise ValueError("Incomplete STEP intersection")
    owners = []
    for body in (a, b):
        faces = TopTools_IndexedMapOfShape()
        for f in explore(body, TopAbs_FACE):
            faces.Add(f)
            for subface in op.Modified(f):
                faces.Add(subface)
        owners.append(faces)
    return extract_skins(op.Shape(), lambda face: tuple(owner.Contains(face) for owner in owners), moment_origin)


def native_common_chains(a, b, origin, filler):
    """Retrieve owners from the kernel's reverse map, without scanning all input faces."""
    from OCP.BOPAlgo import BOPAlgo_BOP, BOPAlgo_COMMON

    op = BOPAlgo_BOP()
    op.AddArgument(a)
    op.AddTool(b)
    op.SetOperation(BOPAlgo_COMMON)
    op.SetNonDestructive(True)
    op.SetToFillHistory(False)
    op.PerformWithFiller(filler)
    if op.HasErrors():
        raise ValueError("Native Boolean common failed")
    origins = op.Origins()
    ds = filler.DS()

    def owners(face):
        sources = list(origins.Find(face)) if origins.IsBound(face) else [face]
        ranks = {ds.Rank(idx) for source in sources if 0 <= (idx := ds.Index(source)) < ds.NbSourceShapes()}
        return 0 in ranks, 1 in ranks

    return extract_skins(op.Shape(), owners, origin)


def extract_skins(common_shape, owners, moment_origin):
    result = []
    for region in explore(common_shape, TopAbs_SOLID):
        fields = dict(center_mm=moment_origin)
        if moment_origin is None:
            mass = GProp_GProps()
            BRepGProp.VolumeProperties_s(region, mass, 1e-10, True)
            if mass.Mass() <= 0:
                raise ValueError("Nonpositive overlap volume")
            fields.update(center_mm=mass.CentreOfMass().Coord(), volume_mm3=mass.Mass())
        edges = TopTools_IndexedMapOfShape()
        signed = Counter()
        face_edges = []
        for face in explore(region, TopAbs_FACE):
            on_a, on_b = owners(face)
            if not (on_a or on_b):
                raise ValueError("Missing origin for boolean face")
            if on_a and on_b:
                continue
            row = []
            for shape in explore(face, TopAbs_EDGE):
                edge = TopoDS.Edge_s(shape)
                if BRep_Tool.Degenerated_s(edge):
                    continue
                if edge.Orientation() not in (TopAbs_FORWARD, TopAbs_REVERSED):
                    raise ValueError("Unexpected edge orientation")
                sign = 1 if edge.Orientation() == TopAbs_FORWARD else -1
                if on_b:
                    sign *= -1
                idx = edges.Add(edge)
                signed[idx] += sign
                row.append(sign * idx)
            face_edges.append(row)
        result.append(dict(**fields, face_edges=face_edges, edges=[
            dict(id=i, coefficient=signed[i], spans=controls(TopoDS.Edge_s(edges.FindKey(i)))
                 if moment_origin is None or signed[i] else []) for i in range(1, edges.Extent()+1)]))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("poses", type=Path)
    p.add_argument("solids", type=Path)
    p.add_argument("stage", type=int)
    p.add_argument("step", type=int)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    case = next(s for s in json.loads(a.poses.read_text())["stages"] if s["stage"] == a.stage)
    pose = case["poses"][case["steps"].index(a.step)]
    paths = [a.solids/(name+".step") for name in case["parts"]]
    result = dict(occt_binding=OCP.__version__, stage=a.stage, step=a.step, pose=pose,
                  poses_sha256=digest(a.poses), solids={path.name:digest(path) for path in paths},
                  regions=extract(solid(paths[0], pose[:7]), solid(paths[1], pose[7:])))
    a.out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False)+"\n", encoding="utf-8")
