"""Export the midpoint flux and the common planar caps of a regular solid overlap."""

from OCP.BOPAlgo import BOPAlgo_BOP, BOPAlgo_COMMON
from OCP.BRep import BRep_Tool
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools_WireExplorer
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_WIRE
from OCP.TopExp import TopExp
from OCP.TopTools import TopTools_IndexedMapOfShape
from OCP.TopoDS import TopoDS

from export_pressure_contours import controls, explore, extract_skins
from pressure_section_chain import oriented_plane, pave
from pressure_section_comparison import moments


def cap_face(face):
    plane = oriented_plane(face)
    if plane is None:
        raise ValueError("The shared face is curved")
    k = max(range(3), key=lambda j: abs(plane[j]))
    arcs, loops = [], []
    max_bridge = 0.0
    for sh in explore(face, TopAbs_WIRE):
        walk = BRepTools_WireExplorer(TopoDS.Wire_s(sh), face)
        loop = []
        count = 0
        while walk.More():
            edge = walk.Current()
            if not BRep_Tool.Degenerated_s(edge):
                count += 1
                pieces = controls(edge)
                if edge.Orientation() == TopAbs_REVERSED:
                    pieces = [p[::-1] for p in pieces[::-1]]
                elif edge.Orientation() != TopAbs_FORWARD:
                    raise ValueError("Unexpected coedge orientation")
                start = [*BRep_Tool.Pnt_s(TopExp.FirstVertex_s(edge, True)).Coord(), 1.0]
                end = [*BRep_Tool.Pnt_s(TopExp.LastVertex_s(edge, True)).Coord(), 1.0]
                last = start
                for piece in pieces:
                    if last[:3] != piece[0][:3]:
                        loop.append([[*last[:3], 1.0], [*piece[0][:3], 1.0]])
                        max_bridge = max(
                            max_bridge, sum((x - y) ** 2 for x, y in zip(last[:3], piece[0][:3])) ** 0.5
                        )
                    loop.append(piece)
                    last = piece[-1]
                if last[:3] != end[:3]:
                    loop.append([[*last[:3], 1.0], end])
                    max_bridge = max(max_bridge, sum((x - y) ** 2 for x, y in zip(last[:3], end[:3])) ** 0.5)
            walk.Next()
        if count != sum(not BRep_Tool.Degenerated_s(TopoDS.Edge_s(e)) for e in explore(sh, TopAbs_EDGE)):
            raise ValueError("Incomplete traversal of a cap wire")
        if not loop or any(p[-1][:3] != q[0][:3] for p, q in zip(loop, loop[1:] + loop[:1])):
            raise ValueError("Open wire after endpoint reconciliation")
        if plane[k] < 0:
            loop = [p[::-1] for p in loop[::-1]]
        loops.append(len(loop))
        arcs.extend(loop)
    area = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, area, 1e-11)
    return dict(
        plane=[str(v) for v in plane],
        spans=arcs,
        loops=loops,
        bridge_max_mm=max_bridge,
        native_area_mm2=area.Mass(),
        centroid_mm=area.CentreOfMass().Coord(),
    )


def prepare(a, b):
    pf = pave(a, b)
    op = BOPAlgo_BOP()
    op.AddArgument(a)
    op.AddTool(b)
    op.SetOperation(BOPAlgo_COMMON)
    op.SetNonDestructive(True)
    op.SetToFillHistory(False)
    op.PerformWithFiller(pf)
    if op.HasErrors():
        raise ValueError("Boolean common failed")
    ds, origins = pf.DS(), op.Origins()

    def owners(sh):
        src = list(origins.Find(sh)) if origins.IsBound(sh) else [sh]
        ranks = {ds.Rank(idx) for s in src if 0 <= (idx := ds.Index(s)) < ds.NbSourceShapes()}
        return 0 in ranks, 1 in ranks

    # Opposite-facing touching patches have no positive-volume boundary to walk.
    # The split-face images of both source solids still identify their shared area.
    images = op.Images()
    mapped = TopTools_IndexedMapOfShape()
    parents = {}
    for rank, body in enumerate((a, b)):
        for f in explore(body, TopAbs_FACE):
            for part in images.Find(f) if images.IsBound(f) else [f]:
                key = mapped.Add(part)
                group = parents.setdefault(key, {})
                if rank in group and not group[rank].IsSame(f):
                    raise ValueError("A split face has multiple parents in one solid")
                group[rank] = TopoDS.Face_s(f)
    caps = []
    for key, src in parents.items():
        if len(src) != 2:
            continue
        fixed, moving = (oriented_plane(src[i]) for i in (0, 1))
        if fixed is None or moving is None:
            raise ValueError("Unresolved shared curved face")
        opposite = tuple(-x for x in fixed) == moving
        if fixed != moving and not opposite:
            raise ValueError("The kernel matched nonidentical planes")
        cap = cap_face(TopoDS.Face_s(mapped.FindKey(key)))
        k = max(range(3), key=lambda j: abs(moving[j]))
        cap.update(opposite=opposite, moving_sign=1 if moving[k] > 0 else -1)
        caps.append(cap)
    # The moving body is the second argument; the signed skin uses the opposite convention.
    signed = moments(extract_skins(op.Shape(), owners, [0] * 3))
    midpoint = [-x / 2 for x in signed]
    return caps, midpoint
