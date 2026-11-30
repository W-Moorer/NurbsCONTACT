"""Run the general event cover on actual STEP solids along an exported free-body trial."""

import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from OCP.BRep import BRep_Tool
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepLib import BRepLib
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakePrism
from OCP.GCE2d import GCE2d_MakeSegment
from OCP.Geom import Geom_BezierSurface
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCP.TColgp import TColgp_Array2OfPnt
from OCP.TColStd import TColStd_Array2OfReal
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Pnt, gp_Pnt2d, gp_Vec

from rotating_rigid_reference import PADS, minimum


def pad(info):
    c, a, polygon, _ = info
    low = polygon.min(axis=0)
    high = polygon.max(axis=0)
    extent = high - low
    # Exact quadratic Bernstein ordinates for x(t), x(t)^2.
    axes = np.array([low, (low + high) / 2, high])
    squares = np.array([low**2, low * high, high**2])
    pts = np.zeros((3, 3, 3))
    for i in range(3):
        for j in range(3):
            pts[i, j] = (c + [axes[i, 0], axes[j, 1], a * (squares[i, 0] + squares[j, 1])]) * 1000
    # Multiply the homogeneous polynomial by (1+u), then normalize poles.
    # This changes the weights and degree without changing the physical map.
    poles = TColgp_Array2OfPnt(1, 4, 1, 3)
    weights = TColStd_Array2OfReal(1, 4, 1, 3)
    for i in range(4):
        for j in range(3):
            f = i / 3
            x = (1 - f) * pts[min(i, 2), j] + 2 * f * pts[max(0, i - 1), j]
            poles.SetValue(i + 1, j + 1, gp_Pnt(*(x / (1 + f))))
            weights.SetValue(i + 1, j + 1, 1 + f)
    surface = Geom_BezierSurface(poles, weights)
    wire = BRepBuilderAPI_MakeWire()
    uv = (polygon - low) / extent
    for v, w in zip(uv, np.roll(uv, -1, axis=0)):
        segment = GCE2d_MakeSegment(gp_Pnt2d(*v), gp_Pnt2d(*w)).Value()
        wire.Add(BRepBuilderAPI_MakeEdge(segment, surface).Edge())
    face = BRepBuilderAPI_MakeFace(surface, wire.Wire(), True).Face()
    BRepLib.BuildCurves3d_s(face)
    solid = BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, 5), True).Shape()
    return BRepBuilderAPI_NurbsConvert(solid, True).Shape()


def store(shape, path):
    if not BRepCheck_Analyzer(shape).IsValid():
        raise RuntimeError("invalid source solid")
    writer = STEPControl_Writer()
    if (
        writer.Transfer(shape, STEPControl_AsIs) != IFSelect_RetDone
        or writer.Write(str(path)) != IFSelect_RetDone
    ):
        raise RuntimeError("STEP export failed")
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone or reader.TransferRoots() != 1:
        raise RuntimeError("STEP import failed")
    shape = reader.OneShape()
    if not BRepCheck_Analyzer(shape).IsValid() or not TopExp_Explorer(shape, TopAbs_SOLID).More():
        raise RuntimeError("invalid STEP round trip")
    cur = TopExp_Explorer(shape, TopAbs_FACE)
    faces = 0
    rational = 0
    while cur.More():
        geo = BRep_Tool.Surface_s(TopoDS.Face_s(cur.Current()))
        if hasattr(geo, "IsURational") and (geo.IsURational() or geo.IsVRational()):
            rational += 1
        faces += 1
        cur.Next()
    return dict(faces=faces, rational_faces=rational)


def roots(trial, idx):
    # Independently evaluate the same Hermite trial in SI units.
    dt = trial[1, 0] - trial[0, 0]
    q0, q1 = trial[:, 1:8]
    v0, v1 = trial[:, 8:15]

    def g(t):
        s = t / dt
        q = (
            (1 + 2 * s) * (1 - s) ** 2 * q0
            + s * (1 - s) ** 2 * dt * v0
            + s * s * (3 - 2 * s) * q1
            + s * s * (s - 1) * dt * v1
        )
        rot = Rotation.from_quat([*q[4:], q[3]]).as_matrix()
        return q[2] + (rot @ minimum(rot[2], PADS[idx]))[2]

    ts = np.linspace(0, dt, 513)
    vals = [g(t) for t in ts]
    return [brentq(g, a, b, xtol=1e-14) for a, b, x, y in zip(ts, ts[1:], vals, vals[1:]) if x * y < 0]


def united(windows):
    out = []
    for a, b in sorted(windows):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiler", type=Path)
    parser.add_argument("cover", type=Path)
    parser.add_argument("dynamics", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    trialfile = args.work / "hermite-trial.txt"
    subprocess.run(
        [args.dynamics, "1", "endpoint", "1e-6", ".00025", trialfile], capture_output=True, check=True
    )
    trial = np.loadtxt(trialfile)
    dt = trial[1, 0] - trial[0, 0]
    meta = {}
    for tag, shape in [
        ("floor", BRepPrimAPI_MakeBox(gp_Pnt(-120, -100, -10), 240, 200, 10).Shape()),
        ("secondary", pad(PADS[1])),
    ]:
        path = args.work / (tag + ".step")
        meta[tag] = store(shape, path)
        begin = perf_counter()
        subprocess.run([args.compiler, path, args.work / (tag + ".ncpart")], check=True, capture_output=True)
        meta[tag]["compile_process_s"] = perf_counter() - begin
    if not meta["secondary"]["rational_faces"]:
        raise RuntimeError("STEP lost the rational parametrization")
    ref = roots(trial, 1)
    if len(ref) != 2:
        raise ValueError("unexpected trial roots")
    statuses = []
    for lift, width, budget in [
        (100, 0.001, 50000), (0, 0.001, 15), (0, 0.001, 30000),
        (0, 0.00025, 100000), (0, 0.0000625, 300000),
    ]:
        origin = [0, 0, 0, 1, 0, 0, 0]
        zero = [0] * 7
        rows = trial[:, 1:].copy()
        rows[:, :3] *= 1000
        rows[:, 7:10] *= 1000
        rows[:, 2] += lift
        data = np.r_[origin, zero, origin, zero, rows.ravel()]
        start = perf_counter()
        call = subprocess.run(
            [
                args.cover,
                args.work / "floor.ncpart",
                args.work / "secondary.ncpart",
                str(dt),
                str(width),
                str(budget),
            ],
            input=" ".join(map(str, data)),
            capture_output=True,
            text=True,
            check=True,
        )
        wall = perf_counter() - start
        result = json.loads(call.stdout)
        windows = result.pop("candidates")
        feature_map = result.pop("feature_map")
        if list(map(len, feature_map)) != result["strata"]:
            raise ValueError("incomplete feature map")
        all_times = [[x[2], x[3]] for x in windows]
        pairs = int(np.prod(result["strata"]))
        if result["first_unvisited_pair"] < pairs:
            all_times.append([0, dt])
        compact = united(all_times)
        if not lift and any(not any(a - 1e-12 <= t <= b + 1e-12 for a, b in compact) for t in ref):
            raise RuntimeError("event outside general cover")
        if lift and (compact or not result["boundary_event_excluded"]):
            raise RuntimeError(f"separated replay failed: {result}")
        if budget == 15 and (not result["budget_exhausted"] or compact != [[0, dt]]):
            raise RuntimeError("unfinished pairs must retain their entire time domain")
        statuses.append(
            dict(
                lift_mm=lift,
                width_s=width,
                budget=budget,
                elapsed_process_s=wall,
                **result,
                boxes=len(windows),
                time_union_s=compact,
                covered_duration_s=sum(b - a for a, b in compact),
            )
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            dict(STEP=meta, reference_trial_events_s=ref, paths=trial.tolist(), sweep=statuses),
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
