"""Oriented intersection curves for the aggregate signed pressure moments of two solids."""

from collections import Counter
from fractions import Fraction

from OCP.BOPAlgo import BOPAlgo_PaveFiller, BOPAlgo_SectionAttribute
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
from OCP.GeomAbs import GeomAbs_Plane
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_REVERSED
from OCP.TopExp import TopExp
from OCP.TopTools import (
    TopTools_IndexedDataMapOfShapeListOfShape,
    TopTools_IndexedMapOfShape,
    TopTools_ListOfShape,
)
from OCP.TopoDS import TopoDS, TopoDS_Shape
from OCP.gp import gp_Pnt, gp_Vec

from export_pressure_contours import controls, explore


def normal(edge, face, t, point):
    pc = BRep_Tool.CurveOnSurface_s(edge, face, 0.0, 0.0)
    if pc is None:
        raise ValueError("Missing face parameterization of a section edge")
    uv = pc.Value(t)
    on = gp_Pnt()
    u, v = gp_Vec(), gp_Vec()
    BRepAdaptor_Surface(face).D1(uv.X(), uv.Y(), on, u, v)
    if on.Distance(point) > max(1e-7, 4 * BRep_Tool.Tolerance_s(edge)):
        raise ValueError("Face parameterization and spatial edge disagree")
    n = u.Crossed(v)
    if face.Orientation() == TopAbs_REVERSED:
        n.Reverse()
    elif face.Orientation() != TopAbs_FORWARD:
        raise ValueError("Face has no boundary orientation")
    return n


def pave(a, b):
    shapes = TopTools_ListOfShape()
    shapes.Append(a)
    shapes.Append(b)
    pf = BOPAlgo_PaveFiller()
    pf.SetArguments(shapes)
    pf.SetNonDestructive(True)
    pf.SetSectionAttribute(BOPAlgo_SectionAttribute(True, True, True))
    pf.Perform()
    if pf.HasErrors():
        raise ValueError("STEP face and edge intersection failed")
    return pf


def oriented_plane(face):
    surf = BRepAdaptor_Surface(face)
    if surf.GetType() != GeomAbs_Plane:
        return None
    plane = surf.Plane()
    sign = 1 if plane.Position().Direct() else -1
    if face.Orientation() == TopAbs_REVERSED:
        sign = -sign
    elif face.Orientation() != TopAbs_FORWARD:
        return None
    coeff = [Fraction(x) * sign for x in plane.Coefficients()]
    scale = next(abs(x) for x in coeff[:3] if x)
    return tuple(x / scale for x in coeff)


def cap_parents(solids, ds):
    split = {}
    for idx in range(ds.NbSourceShapes()):
        if ds.Shape(idx).ShapeType() != TopAbs_EDGE or not ds.HasPaveBlocks(idx):
            continue
        for block in ds.PaveBlocks(idx):
            if ds.IsCommonBlock(block):
                split.setdefault(ds.RealPaveBlock(block).Edge(), []).append(
                    (idx, list(ds.CommonBlock(block).Faces()))
                )
    maps = []
    for body in solids:
        adjacent = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndAncestors_s(body, TopAbs_EDGE, TopAbs_FACE, adjacent)
        faces = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(body, TopAbs_FACE, faces)
        maps.append((adjacent, faces))
    return split, maps


def cap_coefficient(edge, ds, owners):
    split, maps = owners
    parents = split.get(ds.Index(edge), [])
    if len(parents) != 1 or len(parents[0][1]) != 1:
        raise ValueError("Section is not a single original rim on an opposite face")
    parent_id, face_ids = parents[0]
    rank = ds.Rank(parent_id)
    other_rank = ds.Rank(face_ids[0])
    if (rank, other_rank) not in ((0, 1), (1, 0)):
        raise ValueError("Section rim ownership is ambiguous")
    fmap = maps[other_rank][1]
    other = TopoDS.Face_s(fmap.FindKey(fmap.FindIndex(ds.Shape(face_ids[0]))))
    plane = oriented_plane(other)
    if plane is None:
        raise ValueError("Common rim is not on a planar cap")
    source = TopoDS.Edge_s(ds.Shape(parent_id))
    faces = [TopoDS.Face_s(f) for f in maps[rank][0].FindFromKey(source)]
    side = [f for f in faces if oriented_plane(f) != plane]
    if len(faces) != 2 or len(side) != 1:
        raise ValueError("Rim does not bound a common, equally oriented planar cap")
    coedges = [e for e in explore(side[0], TopAbs_EDGE) if e.IsSame(source)]
    if len(coedges) != 1 or coedges[0].Orientation() not in (TopAbs_FORWARD, TopAbs_REVERSED):
        raise ValueError("Side coedge has no unique orientation")
    parent_curve, subcurve = BRepAdaptor_Curve(source), BRepAdaptor_Curve(edge)
    lo, hi = subcurve.FirstParameter(), subcurve.LastParameter()
    if lo < parent_curve.FirstParameter() - 1e-12 or hi > parent_curve.LastParameter() + 1e-12:
        raise ValueError("Unexpected parameter map for a split rim")
    # Pave blocks trim an original edge in its original parameter direction.
    mid = (lo + hi) / 2
    p, v = gp_Pnt(), gp_Vec()
    q, w = gp_Pnt(), gp_Vec()
    parent_curve.D1(mid, p, v)
    subcurve.D1(mid, q, w)
    if p.Distance(q) > max(1e-7, 4 * BRep_Tool.Tolerance_s(edge)) or v.Dot(w) <= 0:
        raise ValueError("Split rim parameter direction is unresolved")
    return (1 if rank == 0 else -1) * (1 if coedges[0].Orientation() == TopAbs_FORWARD else -1)


def section_chain(a, b, origin, filler=None):
    """Handle regular crossings and one-sided rims of equally oriented common planar caps."""
    if filler is None:
        filler = pave(a, b)
    op = BRepAlgoAPI_Section(a, b, filler, False)
    op.SetNonDestructive(True)
    op.Approximation(True)
    op.ComputePCurveOn1(True)
    op.ComputePCurveOn2(True)
    op.Build()
    if not op.IsDone():
        raise ValueError("STEP section failed")
    vertices = TopTools_IndexedMapOfShape()
    imbalance = Counter()
    row, edges = [], []
    owners = None
    for shape in explore(op.Shape(), TopAbs_EDGE):
        f1, f2 = TopoDS_Shape(), TopoDS_Shape()
        edge = TopoDS.Edge_s(shape.Oriented(TopAbs_FORWARD))
        if op.HasAncestorFaceOn1(shape, f1) and op.HasAncestorFaceOn2(shape, f2):
            coefficient = 2 * crossing_sign(edge, TopoDS.Face_s(f1), TopoDS.Face_s(f2))
        else:
            ds = filler.DS()
            if owners is None:
                owners = cap_parents((a, b), ds)
            coefficient = cap_coefficient(edge, ds, owners)
        start = vertices.Add(TopExp.FirstVertex_s(edge))
        end = vertices.Add(TopExp.LastVertex_s(edge))
        imbalance[start] -= coefficient
        imbalance[end] += coefficient
        i = len(edges) + 1
        row.extend([i if coefficient > 0 else -i] * abs(coefficient))
        edges.append(dict(id=i, spans=controls(edge)))
    if not row or any(imbalance.values()):
        raise ValueError("No closed oriented section chain")
    return dict(center_mm=origin, face_edges=[row], edges=edges)


def crossing_sign(edge, f1, f2):
    curve = BRepAdaptor_Curve(edge)
    left, right = curve.FirstParameter(), curve.LastParameter()
    signs = set()
    for fraction in (0.25, 0.5, 0.75):
        t = left + fraction * (right - left)
        point, tangent = gp_Pnt(), gp_Vec()
        curve.D1(t, point, tangent)
        n1, n2 = normal(edge, f1, t, point), normal(edge, f2, t, point)
        volume = tangent.Dot(n1.Crossed(n2))
        scale = tangent.Magnitude() * n1.Magnitude() * n2.Magnitude()
        if scale == 0 or abs(volume) <= 1e-10 * scale:
            raise ValueError("Unresolved tangency or singular section")
        signs.add(1 if volume > 0 else -1)
    if len(signs) != 1:
        raise ValueError("Section orientation changes within an edge")
    return signs.pop()
