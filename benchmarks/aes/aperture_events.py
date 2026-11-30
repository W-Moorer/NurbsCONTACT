"""Full STEP event cover and an independent signed rim check for a moving sphere over a circular bore."""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex, BRepBuilderAPI_Transform
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere
from OCP.GeomAbs import GeomAbs_Circle
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from scipy.optimize import brentq, minimize_scalar
from aperture_rim import cover as source_rim_cover, outward


RADIUS = 20.0
BORE = 5.0
PENETRATION = 0.1
Z_CENTER = RADIUS - PENETRATION
FOOTPRINT = math.sqrt(PENETRATION * (2 * RADIUS - PENETRATION))
DURATION = 0.020
AZIMUTH = math.pi / 4
UNIT = [math.cos(AZIMUTH), math.sin(AZIMUTH)]
PRIMARY_OFFSET = 50.0


def radial(t, bias):
    return BORE - FOOTPRINT + bias - 0.8 * (t / DURATION - 0.5) ** 2


def shift(s, primary=False):
    return [s * UNIT[0] + (PRIMARY_OFFSET if primary else 0.0), s * UNIT[1], 0.0]


def vertical_depth(s):
    return math.sqrt(RADIUS**2 - (BORE - s) ** 2) - Z_CENTER


def united(rows):
    result = []
    for lo, hi in sorted(rows):
        if result and lo <= result[-1][1]:
            result[-1][1] = max(hi, result[-1][1])
        else:
            result.append([lo, hi])
    return result


def make_step(shape, path):
    writer = STEPControl_Writer()
    if (
        writer.Transfer(shape, STEPControl_AsIs) != IFSelect_RetDone
        or writer.Write(str(path)) != IFSelect_RetDone
    ):
        raise ValueError(f"STEP export failed for {path}")
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone or reader.TransferRoots() != 1:
        raise ValueError(f"STEP import failed for {path}")
    solid = reader.OneShape()
    if not BRepCheck_Analyzer(solid).IsValid() or not TopExp_Explorer(solid, TopAbs_SOLID).More():
        raise ValueError("invalid STEP solid")
    return solid


def shapes(folder, compiler):
    bottom = gp_Pnt(-80, -35, -5)
    plate = BRepPrimAPI_MakeBox(bottom, 160, 70, 5).Shape()
    drill = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -6), gp_Dir(0, 0, 1)), BORE, 7).Shape()
    plate = BRepAlgoAPI_Cut(plate, drill).Shape()
    # Horizontal polar axis and +y meridian keep the physical tangency off
    # the spherical pole/seam. The imported closure strata remain in the scan.
    sphere = BRepPrimAPI_MakeSphere(
        gp_Ax2(gp_Pnt(0, 0, Z_CENTER), gp_Dir(1, 0, 0), gp_Dir(0, 1, 0)), RADIUS
    ).Shape()
    primary = BRepPrimAPI_MakeSphere(
        gp_Ax2(gp_Pnt(PRIMARY_OFFSET, 0, Z_CENTER), gp_Dir(1, 0, 0), gp_Dir(0, 1, 0)), RADIUS
    ).Shape()
    neck = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0, 0, Z_CENTER), gp_Dir(1, 0, 0), gp_Dir(0, 1, 0)), 3, PRIMARY_OFFSET
    ).Shape()
    joined = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(sphere, neck).Shape(), primary).Shape()
    files = {}
    data = {}
    imported = []
    for name, part in [("plate", plate), ("sphere", sphere), ("joined", joined)]:
        path = folder / (name + ".step")
        part = make_step(part, path)
        imported.append(part)
        artifact = path.with_suffix(".ncpart")
        call = subprocess.run([compiler, path, artifact], text=True, capture_output=True)
        if call.returncode:
            raise RuntimeError(f"{compiler} exited {call.returncode:#x}: {call.stdout}{call.stderr}")
        files[name] = artifact
        faces = []
        cursor = TopExp_Explorer(part, TopAbs_FACE)
        while cursor.More():
            surf = BRepAdaptor_Surface(TopoDS.Face_s(cursor.Current()))
            record = {
                "id": len(faces) + 1,
                "type": str(surf.GetType()),
                "uv": [
                    surf.FirstUParameter(),
                    surf.LastUParameter(),
                    surf.FirstVParameter(),
                    surf.LastVParameter(),
                ],
            }
            if surf.GetType() == GeomAbs_Sphere:
                f = surf.Sphere()
                frame = f.Position()
                record.update(
                    radius=f.Radius(),
                    center=list(frame.Location().Coord()),
                    axis=list(frame.Direction().Coord()),
                    x_axis=list(frame.XDirection().Coord()),
                    y_axis=list(frame.YDirection().Coord()),
                )
            if surf.GetType() == GeomAbs_Cylinder:
                record["radius"] = surf.Cylinder().Radius()
            if surf.GetType() == GeomAbs_Plane:
                pl = surf.Plane()
                record.update(origin=list(pl.Location().Coord()), axis=list(pl.Axis().Direction().Coord()))
            faces.append(record)
            cursor.Next()
        data[name] = {
            "compiled_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            "step_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "faces": faces,
        }
    plate, sphere, joined = imported
    # Select the top circle from the reread STEP topology, independently of
    # the event solver's IDs, native p-curves, and mathematical rim formula.
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    cursor = TopExp_Explorer(plate, TopAbs_EDGE)
    while cursor.More():
        edge = TopoDS.Edge_s(cursor.Current())
        curve = BRepAdaptor_Curve(edge)
        if curve.GetType() == GeomAbs_Circle:
            c = curve.Circle()
            if abs(c.Radius() - BORE) < 1e-7 and abs(c.Location().Z()) < 1e-7:
                frame = c.Position()
                data["plate"]["top_rim"] = dict(
                    center=list(c.Location().Coord()),
                    radius=c.Radius(),
                    axis=list(frame.Direction().Coord()),
                    x_axis=list(frame.XDirection().Coord()),
                    y_axis=list(frame.YDirection().Coord()),
                )
                return files, data, plate, sphere, joined, edge
        cursor.Next()
    raise ValueError("round-trip plate lost its top circular trim")


def source_rim_gap(rim, x, y):
    vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(x, y, Z_CENTER)).Vertex()
    distance = BRepExtrema_DistShapeShape(vertex, rim)
    distance.Perform()
    if not distance.IsDone():
        raise RuntimeError("source rim distance failed")
    return distance.Value() - RADIUS


def overlap(plate, part, translation):
    x, y, z = translation
    tr = gp_Trsf()
    tr.SetTranslation(gp_Vec(x, y, z))
    placed = BRepBuilderAPI_Transform(part, tr, False).Shape()
    common = BRepAlgoAPI_Common(plate, placed)
    if not common.IsDone():
        raise RuntimeError("source Boolean intersection failed")
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(common.Shape(), props)
    count = 0
    cur = TopExp_Explorer(common.Shape(), TopAbs_SOLID)
    while cur.More():
        count += 1
        cur.Next()
    return props.Mass(), count


def source_check(plate, sphere, rim, s, primary=False):
    x, y, z = shift(s, primary)
    vol, count = overlap(plate, sphere, [x, y, z])
    return dict(
        center_mm=[x, y, Z_CENTER],
        source_center_to_rim_minus_radius_mm=source_rim_gap(rim, x, y),
        source_common_volume_mm3=vol,
        source_overlap_solids=count,
    )


def path(bias, primary):
    poses = []
    fixed = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    for t in (0.0, DURATION):
        poses += fixed + [0.0] * 7
    for t in (0.0, DURATION):
        v = -1.6 * (t / DURATION - 0.5) / DURATION
        poses += (
            shift(radial(t, bias), primary)
            + [1.0, 0.0, 0.0, 0.0]
            + [UNIT[0] * v, UNIT[1] * v, 0.0]
            + [0.0] * 4
        )
    return " ".join(map(repr, poses))


def native(files, exe, bias, width, budget, primary=False, moving="sphere"):
    start = perf_counter()
    call = subprocess.run(
        [exe, files["plate"], files[moving], str(DURATION), str(width), str(budget)],
        input=path(bias, primary),
        text=True,
        capture_output=True,
        check=True,
    )
    elapsed = perf_counter() - start
    row = json.loads(call.stdout)
    cells = row.pop("candidates")
    maps = row.pop("feature_map")
    windows = [[c[2], c[3]] for c in cells]
    if row["first_unvisited_pair"] < math.prod(row["strata"]):
        windows.append([0, DURATION])
    groups = Counter(f"{maps[0][c[0]][0]}/{maps[1][c[1]][0]}" for c in cells)
    groups_dim = Counter(f"{maps[0][c[0]][1]}/{maps[1][c[1]][1]}" for c in cells)
    union = united(windows)
    return dict(
        **row,
        bias_mm=bias,
        primary=primary,
        moving=moving,
        time_tolerance_s=width,
        node_budget=budget,
        cells=len(cells),
        time_union_s=union,
        covered_duration_s=sum(b - a for a, b in union),
        candidate_face_pair_counts=dict(groups),
        candidate_dimension_pair_counts=dict(groups_dim),
        process_s=elapsed,
    )


def rim_filter(bias, tolerance):
    # The outward rim overshoot is an exact rational polynomial after
    # substituting the prescribed centre path. Time is normalized to [0,1].
    b = Fraction(str(bias))
    width = Fraction(str(tolerance)) / Fraction(1, 50)
    todo = [(Fraction(), Fraction(1))]
    leaves = []
    checks = 0
    while todo:
        lo, hi = todo.pop()
        checks += 1
        h = lambda x: b - Fraction(4, 5) * (x - Fraction(1, 2)) ** 2
        lower = min(h(lo), h(hi))
        upper = b if lo <= Fraction(1, 2) <= hi else max(h(lo), h(hi))
        if lower > 0 or upper < 0:
            continue
        if hi - lo <= width:
            leaves.append([outward(lo / 50, True), outward(hi / 50, False)])
        else:
            m = (lo + hi) / 2
            todo.extend([(lo, m), (m, hi)])
    union = united(leaves)
    return dict(
        time_tolerance_s=tolerance,
        exact_range_tests=checks,
        leaves=len(leaves),
        time_union_s=union,
        covered_duration_s=sum(hi - lo for lo, hi in union),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["compiler", "cover", "work", "output"]:
        parser.add_argument(name, type=Path)
    parser.add_argument("--budget", type=int, default=80000)
    parser.add_argument("--width", type=float, default=0.00025)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    files, step, plate, sphere, joined, rim = shapes(args.work, args.compiler)
    study = dict(
        dimensions_mm=dict(
            sphere_radius=RADIUS,
            bore_radius=BORE,
            penetration=PENETRATION,
            sphere_center_z=Z_CENTER,
            footprint_radius=FOOTPRINT,
            plate_xyz=[[-80, 80], [-35, 35], [-5, 0]],
            primary_offset=[PRIMARY_OFFSET, 0, 0],
            neck_radius=3.0,
        ),
        duration_s=DURATION,
        path_azimuth_rad=AZIMUTH,
        STEP=step,
        cases=[],
    )
    sph = next(f for f in step["sphere"]["faces"] if "Sphere" in f["type"])
    norm = [FOOTPRINT * UNIT[0] / RADIUS, FOOTPRINT * UNIT[1] / RADIUS, -Z_CENTER / RADIUS]
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    u = math.atan2(dot(norm, sph["y_axis"]), dot(norm, sph["x_axis"])) % (2 * math.pi)
    v = math.asin(dot(norm, sph["axis"]))
    u0, u1, v0, v1 = sph["uv"]
    study["witness_chart"] = dict(
        world_rim_point_mm=[BORE * UNIT[0], BORE * UNIT[1], 0],
        sphere_uv_rad=[u, v],
        nearest_sphere_seam_rad=min(u - u0, u1 - u),
        nearest_sphere_pole_rad=min(v - v0, v1 - v),
        spherical_chart_kept_whole=True,
    )
    assert min(u - u0, u1 - u, v - v0, v1 - v) > 0.5
    for bias, kind, events in [
        (-0.05, "remains inside bore", []),
        (0.0, "grazing", [0.01]),
        (0.05, "birth and release", [0.005, 0.015]),
    ]:
        exact = rim_filter(bias, 0.000005)
        generic = native(files, args.cover, bias, args.width, args.budget)
        assembly = native(files, args.cover, bias, args.width, 3 * args.budget, moving="joined")
        assert all(any(lo - 1e-12 <= t <= hi + 1e-12 for lo, hi in generic["time_union_s"]) for t in events)
        assert len(exact["time_union_s"]) == len(events) and all(
            lo <= t <= hi for (lo, hi), t in zip(exact["time_union_s"], events)
        )
        samples = []
        for t in [0, 0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02]:
            s = radial(t, bias)
            sample = source_check(plate, sphere, rim, s)
            signed_gap = math.hypot(Z_CENTER, BORE - s) - RADIUS
            assert abs(sample["source_center_to_rim_minus_radius_mm"] - signed_gap) < 1e-8
            if vertical_depth(s) > 1e-6:
                assert sample["source_common_volume_mm3"] > 0
            if vertical_depth(s) < -1e-6:
                assert abs(sample["source_common_volume_mm3"]) < 1e-8
            combined, count = overlap(plate, joined, shift(s))
            expected_primary = math.pi * PENETRATION**2 * (RADIUS - PENETRATION / 3)
            assert abs(combined - sample["source_common_volume_mm3"] - expected_primary) < 2e-6
            assert count == (2 if vertical_depth(s) > 1e-6 else 1)
            samples.append(
                dict(
                    time_s=t,
                    signed_rim_gap_mm=signed_gap,
                    signed_vertical_depth_mm=vertical_depth(s),
                    joined_overlap_volume_mm3=combined,
                    joined_overlap_solids=count,
                    **sample,
                )
            )

        def gap(t):
            return source_rim_gap(rim, *shift(radial(t, bias))[:2])

        m = minimize_scalar(gap, bounds=(0.0, DURATION), method="bounded", options={"xatol": 1e-13})
        reference = dict(minimizing_time_s=m.x, minimum_signed_gap_mm=m.fun, crossing_times_s=[])
        moving_states = list(map(float, path(bias, False).split()))[28:]
        source_filters = [
            source_rim_cover(sph, step["plate"]["top_rim"], moving_states, DURATION, 0.000005, band)
            for band in [0.0, 1e-7]
        ]
        if bias == 0:
            source_filters.append(
                source_rim_cover(sph, step["plate"]["top_rim"], moving_states, DURATION, 1e-12, 0.0)
            )
            assert len(source_filters[-1]["certified_unique_zero_boxes"]) == 2
        assert len(source_filters[1]["time_union_s"]) == len(events)
        assert all(lo <= t <= hi for (lo, hi), t in zip(source_filters[1]["time_union_s"], events))
        if m.fun < -1e-8:
            reference["crossing_times_s"] = [
                brentq(gap, 0.0, m.x, xtol=1e-14),
                brentq(gap, m.x, DURATION, xtol=1e-14),
            ]
            assert events and max(abs(a - b) for a, b in zip(events, reference["crossing_times_s"])) < 1e-9
        elif bias == 0.0:
            assert abs(m.fun) < 1e-9 and gap(0.009) > 0 and gap(0.011) > 0
        else:
            assert m.fun > 0
        study["cases"].append(
            dict(
                bias_mm=bias,
                disposition=kind,
                analytic_event_times_s=events,
                independent_STEP=reference,
                analytic_active_duration_s=0.01 if bias > 0 else 0.0,
                raw_native=generic,
                joined_native=assembly,
                rim_filter=exact,
                STEP_hermite_rim=source_filters,
                moving_endpoint_data=moving_states,
                source_checks=samples,
                plot=[
                    dict(
                        time_s=t * DURATION / 200,
                        center_radius_mm=radial(t * DURATION / 200, bias),
                        signed_vertical_depth_mm=vertical_depth(radial(t * DURATION / 200, bias)),
                    )
                    for t in range(201)
                ],
            )
        )
        print(
            bias,
            kind,
            "native",
            generic["time_union_s"],
            generic["visited"],
            generic["budget_exhausted"],
            flush=True,
        )
    # The primary pad's entire footprint stays inside the rectangular top
    # and at least 44 mm radially outside the bore across all three trials.
    prim = [source_check(plate, sphere, rim, radial(t, 0.05), True) for t in [0, 0.005, 0.01, 0.015, 0.02]]
    expected = math.pi * PENETRATION**2 * (RADIUS - PENETRATION / 3)
    assert all(abs(p["source_common_volume_mm3"] - expected) < 2e-6 for p in prim)
    study["primary"] = dict(expected_volume_mm3=expected, prescribed_depth_mm=PENETRATION, source_checks=prim)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name in files:
        shutil.copyfile(args.work / (name + ".step"), args.output.parent / (name + ".step"))
    args.output.write_text(json.dumps(study, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
