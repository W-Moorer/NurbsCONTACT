"""Compare the same closed STEP solid with one or two faces over its load-bearing surface."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_NurbsConvert
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakePrism
from OCP.Geom import Geom_BSplineSurface
from OCP.gp import gp_Pnt, gp_Vec
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCP.TColgp import TColgp_Array2OfPnt
from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer


def array(kind, values):
    result = kind(1, len(values))
    for i, value in enumerate(values, 1):
        result.SetValue(i, value)
    return result


def cap_solid(centers, heights, split):
    # Each loaded cap is z = H - k ((x-c)^2 + y^2) in mm. A cubic Hermite
    # bridge in the unloaded valley preserves both height and slope.
    curvature = 0.005
    knots = [-18.0, 18.0] if len(centers) == 1 else [-18.0, -4.0, 4.0, 18.0]
    poles = []
    for left, right in zip(knots, knots[1:]):
        xs = np.linspace(left, right, 4)
        ends = []
        for x in (left, right):
            i = int(np.argmin(np.abs(x - centers)))
            dx = x - centers[i]
            ends.append((heights[i] - curvature * dx**2, -2 * curvature * dx))
        (zl, dl), (zr, dr) = ends
        third = (right - left) / 3
        zs = [zl, zl + third * dl, zr - third * dr, zr]
        segment = list(zip(xs, zs))
        poles.extend(segment[1:] if poles else segment)
    net = TColgp_Array2OfPnt(1, len(poles), 1, 3)
    for i, (x, z) in enumerate(poles, 1):
        for j, (y, y_squared) in enumerate([(-8, 64), (0, -64), (8, 64)], 1):
            net.SetValue(i, j, gp_Pnt(x, y, z - curvature * y_squared))
    surface = Geom_BSplineSurface(
        net, array(TColStd_Array1OfReal, knots), array(TColStd_Array1OfReal, [-8., 8.]),
        array(TColStd_Array1OfInteger, [4] + [3] * (len(knots) - 2) + [4]),
        array(TColStd_Array1OfInteger, [3, 3]), 3, 2,
    )

    def prism(lo, hi):
        face = BRepBuilderAPI_MakeFace(surface, lo, hi, -8., 8., 1e-8).Face()
        return BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, -4)).Shape()

    solid = BRepAlgoAPI_Fuse(prism(-18., 0.), prism(0., 18.)).Shape() if split else prism(-18., 18.)
    return BRepBuilderAPI_NurbsConvert(solid, True).Shape()


def count(shape, kind):
    items = TopExp_Explorer(shape, kind)
    n = 0
    while items.More():
        n += 1
        items.Next()
    return n


def compile_step(solid, name, folder, compiler):
    step = str(folder / (name + ".step"))
    asset = folder / (name + ".ncpart")
    writer = STEPControl_Writer()
    assert writer.Transfer(solid, STEPControl_AsIs) == IFSelect_RetDone
    assert writer.Write(step) == IFSelect_RetDone
    reader = STEPControl_Reader()
    assert reader.ReadFile(step) == IFSelect_RetDone
    reader.TransferRoots()
    subprocess.run([compiler, step, asset], check=True)
    return reader.OneShape(), asset


def evaluate(compiler, runner, folder, rule):
    plane, plate = compile_step(BRepPrimAPI_MakeBox(gp_Pnt(-20, -10, 0), 40, 20, 3).Shape(),
                                "plate", folder, compiler)
    stiffness = 1e6
    rows = []
    for name, centers, heights in [
        ("single", [0.], [.075]), ("symmetric", [-10., 10.], [.075, .075]),
        ("right-loaded", [-10., 10.], [.075, .090]), ("left-loaded", [-10., 10.], [.090, .075]),
    ]:
        centers, heights = np.array(centers), np.array(heights)
        forces = stiffness * .001 * heights / len(heights)
        # By rotational symmetry about each apex its integrated normal is
        # vertical, its chord depth is H, and its torque is -c F about y.
        exact_force = np.array([0, 0, sum(forces)])
        exact_moment = np.array([0, -(.001 * centers) @ forces, 0])
        for split in (False, True):
            shape, asset = compile_step(cap_solid(centers, heights, split), name, folder, compiler)
            regions = count(BRepAlgoAPI_Common(shape, plane).Shape(), TopAbs_SOLID)
            assert regions == len(centers)
            args = [runner, asset, plate, ".0002", "--trim-boundary"]
            if rule != "ordinary":
                args += [rule, str(stiffness), "1", ".05", ".001"]
            pose = "0 0 0 0 0 1 0 0 0 0 0 0 1 0\n"
            separated = "0 0 0 0 0 1 0 0 0 .001 0 0 1 0\n"
            output = subprocess.run(args, input=pose + pose + separated + pose, text=True, capture_output=True, check=True)
            frame, warm, clear, reloaded = map(json.loads, output.stdout.splitlines())
            assert clear["resolved"] and clear["regions"] == []
            for check in (warm, reloaded):
                assert check["resolved"] == frame["resolved"]
                np.testing.assert_allclose(sorted(check["regions"]), sorted(frame["regions"]), rtol=0, atol=1e-10)
            records = np.array(frame["regions"])
            row = dict(case=name, split=split, rule=rule, faces=count(shape, TopAbs_FACE), reference_regions=regions,
                       resolved=frame["resolved"], regions=len(records), reference_force_N=exact_force.tolist(),
                       reference_moment_Nm=exact_moment.tolist(), reference_centers_x_mm=centers.tolist(),
                       group_faces=frame["group_faces"])
            if len(records):
                loads = stiffness * records[:, 9] / len(records)
                vectors = loads[:, None] * records[:, 3:6]
                row.update(force_N=vectors.sum(axis=0).tolist(),
                           moment_Nm=(np.cross(records[:, :3], vectors)
                                      + loads[:, None] * records[:, 6:9]).sum(axis=0).tolist(),
                           centers_x_mm=sorted((records[:, 0] * 1000).tolist()))
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiler", type=Path)
    parser.add_argument("runner", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rule", choices=["fixed96", "ordinary", "adaptive", "pose-adaptive"], default="fixed96")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        rows = evaluate(args.compiler.resolve(), args.runner.resolve(), Path(tmp), args.rule)
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for row in rows:
        assert row["resolved"] and row["regions"] == row["reference_regions"], row
        np.testing.assert_allclose(row["force_N"], row["reference_force_N"], rtol=0, atol=.15)
        np.testing.assert_allclose(row["moment_Nm"], row["reference_moment_Nm"], rtol=0, atol=.006)
        np.testing.assert_allclose(row["centers_x_mm"], row["reference_centers_x_mm"], rtol=0, atol=.06)
    for whole, split in zip(rows[::2], rows[1::2], strict=True):
        assert whole["faces"] < split["faces"] and whole["case"] == split["case"]
        for key, atol in [("force_N", .15), ("moment_Nm", .006), ("centers_x_mm", .06)]:
            np.testing.assert_allclose(whole[key], split[key], rtol=0, atol=atol)
