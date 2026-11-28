"""Measure both one-sided overlap-volume slopes at coincident gear end caps."""

import argparse
import json
from pathlib import Path

from OCP.BOPAlgo import BOPAlgo_BOP, BOPAlgo_COMMON
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Trsf, gp_Vec

from export_pressure_contours import explore, solid
from pressure_section_chain import oriented_plane, pave
from pressure_section_comparison import cases


def common_volume(a, b, inspect_caps):
    pf = pave(a, b)
    op = BOPAlgo_BOP()
    op.AddArgument(a)
    op.AddTool(b)
    op.SetOperation(BOPAlgo_COMMON)
    op.SetNonDestructive(True)
    op.PerformWithFiller(pf)
    if op.HasErrors():
        raise ValueError("Boolean overlap failed")
    shape = op.Shape()
    volume = 0.0
    for item in explore(shape, TopAbs_SOLID):
        mass = GProp_GProps()
        BRepGProp.VolumeProperties_s(item, mass, 1e-11, True)
        volume += mass.Mass()
    caps = []
    if inspect_caps:
        ds, origins = pf.DS(), op.Origins()
        for sh in explore(shape, TopAbs_FACE):
            sources = list(origins.Find(sh)) if origins.IsBound(sh) else [sh]
            if {ds.Rank(ds.Index(s)) for s in sources} != {0, 1}:
                continue
            face = TopoDS.Face_s(sh)
            plane = oriented_plane(face)
            if plane is None or plane[:2] != (0, 0):
                raise ValueError("Expected horizontal coincident end caps on this gear")
            area = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, area, 1e-11)
            caps.append(dict(z=float(-plane[3] / plane[2]), normal_z=float(plane[2]), area_mm2=area.Mass()))
    return volume, caps


def measure(case):
    name, paths, poses, *_ = case
    a, b = [solid(p, q) for p, q in zip(paths, poses)]
    nominal, caps = common_volume(a, b, True)
    if not caps:
        raise ValueError("Expected coincident cap area")
    gap = sum(c["area_mm2"] for c in caps)
    rows = []
    for step_mm in (0.1, 0.01):
        vols = []
        for direction in (-1, 1):
            transform = gp_Trsf()
            transform.SetTranslation(gp_Vec(0, 0, direction * step_mm))
            value, _ = common_volume(a, b.Moved(TopLoc_Location(transform)), False)
            vols.append(value)
        left, right = (nominal - vols[0]) / step_mm, (vols[1] - nominal) / step_mm
        rows.append(
            dict(
                step_mm=step_mm,
                minus_volume_mm3=vols[0],
                plus_volume_mm3=vols[1],
                left_slope_mm2=left,
                right_slope_mm2=right,
                departure_from_predicted_jump_mm2=abs((left - right) - gap),
            )
        )
    return dict(case=name, volume_mm3=nominal, caps=caps, predicted_slope_jump_mm2=gap, differences=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", default="stage1-6251")
    args = parser.parse_args()
    inputs = cases(args.case.startswith("held-"))
    chosen = next(c for c in inputs if c[0] == args.case)
    args.output.write_text(json.dumps(measure(chosen), indent=1, allow_nan=False) + "\n", encoding="utf8")
