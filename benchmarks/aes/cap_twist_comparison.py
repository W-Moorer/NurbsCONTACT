"""Paired one-sided CAD volume derivatives and independently displaced Boolean volumes."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import flint
from flint import arb
from OCP.BRep import BRep_Builder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Compound
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

from cap_twist_cad import prepare
from cap_twist_integral import dot, one_sided_rates
from coincident_cap_derivative import common_volume
from export_pressure_contours import solid
from pressure_section_comparison import cases


def bodies(name):
    if name in ("mixed-axial", "mixed-tilt"):

        def compound(bricks):
            builder = BRep_Builder()
            shape = TopoDS_Compound()
            builder.MakeCompound(shape)
            for lo, hi in bricks:
                builder.Add(shape, BRepPrimAPI_MakeBox(gp_Pnt(*lo), gp_Pnt(*hi)).Shape())
            return shape

        return (
            compound([((-1, -1, 0), (2, 2, 2)), ((5, -1, 0), (9, 2, 2))]),
            compound([((0, 0, 0), (1, 1, 2)), ((6, 0, 2), (8, 1, 4))]),
        )
    if name == "touching-boxes":
        return (
            BRepPrimAPI_MakeBox(4, 6, 3).Shape(),
            BRepPrimAPI_MakeBox(gp_Pnt(2, 1, 3), gp_Pnt(5, 4.5, 6)).Shape(),
        )
    if name == "offset-boxes":
        return (
            BRepPrimAPI_MakeBox(4, 6, 3).Shape(),
            BRepPrimAPI_MakeBox(gp_Pnt(2, 1, 0), gp_Pnt(5, 4.5, 3)).Shape(),
        )
    if name == "annulus":
        cylinder = lambda r: BRepPrimAPI_MakeCylinder(r, 10).Shape()
        return cylinder(12), BRepAlgoAPI_Cut(cylinder(10), cylinder(8)).Shape()
    case = next(row for row in cases(name.startswith("held-")) if row[0] == name)
    return tuple(solid(p, q) for p, q in zip(case[1], case[2], strict=True))


def displaced(shape, pivot, v, w, t):
    rot = gp_Trsf()
    length = dot(w, w) ** 0.5
    if length:
        rot.SetRotation(gp_Ax1(gp_Pnt(*pivot), gp_Dir(*w)), length * t)
    shift = gp_Trsf()
    shift.SetTranslation(gp_Vec(*(x * t for x in v)))
    return shape.Moved(TopLoc_Location(shift.Multiplied(rot)))


def measure(name):
    a, b = bodies(name)
    start = perf_counter_ns()
    caps, mid = prepare(a, b)
    setup_ns = perf_counter_ns() - start
    largest = max(caps, key=lambda c: c["native_area_mm2"])
    zs = [c["centroid_mm"][2] for c in caps]
    pivot = [*largest["centroid_mm"][:2], (min(zs) + max(zs)) / 2]
    if name == "annulus":
        pivot = [0, 0, 5]
    if name == "offset-boxes":
        pivot = [3, 2.75, 1.5]
    if name == "touching-boxes":
        pivot = [3, 2.75, 3]
    v = [0.0, 0.0, 0.0]
    w = [1.0, 0.0, 0.0] if name in ("annulus", "offset-boxes", "touching-boxes") else [0.6, 0.8, 0.0]
    if name == "touching-boxes":
        v[2] = 0.75
    if name.startswith("mixed-"):
        pivot = [0.5, 0.5, 1.0]
        v, w = (
            ([0.0, 0.0, 1.0], [0.0, 0.0, 0.0])
            if name == "mixed-axial"
            else ([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        )
    start = perf_counter_ns()
    left, right, midpoint, jump, counts = one_sided_rates((caps, mid), pivot, v, w)
    elapsed = perf_counter_ns() - start
    rate_bounds = {
        k: [str(x.lower().fmpq()), str(x.upper().fmpq())]
        for k, x in (("left", left), ("right", right), ("midpoint", midpoint))
    }
    analytic = {
        "annulus": 8 * arb(10**3 - 8**3) / 3,
        "offset-boxes": arb(12.25),
        "touching-boxes": arb(-7.25),
        "mixed-axial": arb(0),
        "mixed-tilt": arb(-12.5),
    }.get(name)
    expected_midpoint = arb({"touching-boxes": -2.625, "mixed-axial": -1, "mixed-tilt": 6.5}.get(name, 0))
    if analytic is not None and (
        abs(analytic - jump).upper() > 1e-8 or abs(midpoint - expected_midpoint).upper() > 1e-8
    ):
        raise ArithmeticError(f"Analytic tilt error for {name}: {jump}, {midpoint}")
    nominal, _ = common_volume(a, b, False)
    rows = []
    hs = (0.0004, 0.0002, 0.0001, 0.00005)
    for h in hs:
        start = perf_counter_ns()
        minus, _ = common_volume(a, displaced(b, pivot, v, w, -h), False)
        plus, _ = common_volume(a, displaced(b, pivot, v, w, h), False)
        pair_time = perf_counter_ns() - start
        lhs, rhs = (nominal - minus) / h, (plus - nominal) / h
        rows.append(
            dict(
                h_rad=h, minus=minus, plus=plus, left=lhs, right=rhs, jump=lhs - rhs, paired_time_ns=pair_time
            )
        )
        print(name, h, round(float(jump), 9), round(lhs - rhs, 9), flush=True)
    return dict(
        case=name,
        pivot=pivot,
        translation=v,
        omega=w,
        caps=caps,
        midpoint=float(midpoint),
        jump=float(jump),
        left=float(left),
        right=float(right),
        rate_bounds=rate_bounds,
        jump_bounds=[str(jump.lower().fmpq()), str(jump.upper().fmpq())],
        roots=counts,
        analytic_jump=None if analytic is None else float(analytic),
        setup_ns=setup_ns,
        cap_integral_ns=elapsed,
        nominal=nominal,
        differences=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("case")
    args = p.parse_args()
    flint.ctx.prec = 192
    args.output.write_text(json.dumps(measure(args.case), indent=1, allow_nan=False) + "\n", encoding="utf8")
