"""Independent finite rotations of upright prismatic STEP gears by planar clipping and slicing."""

import argparse
import json
from math import comb, cos, sin, tan
from pathlib import Path

import numpy as np
from shapely import Polygon, box
from shapely.affinity import affine_transform
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_BSplineSurface, GeomAbs_Cylinder
from OCP.TopAbs import TopAbs_FACE
from OCP.TopoDS import TopoDS

from cap_twist_cad import cap_face
from cap_twist_comparison import bodies
from export_pressure_contours import explore
from pressure_section_chain import oriented_plane


def loops_xy(cap, chords, indices=(0, 1)):
    loops = []
    start = 0
    for size in cap["loops"]:
        rows = []
        for arc in cap["spans"][start : start + size]:
            n = len(arc) - 1
            p = np.asarray(arc)
            if n == 1:
                rows.append(p[:1, indices])
            else:
                t = np.arange(chords) / chords
                basis = np.stack([comb(n, j) * t**j * (1 - t) ** (n - j) for j in range(n + 1)], axis=1)
                w = p[:, 3]
                rows.append(((basis * w) @ p[:, indices]) / (basis @ w)[:, None])
        loops.append(np.concatenate(rows))
        start += size
    return loops


def profile(loops, pivot, axis, digits=None):
    frame = np.array([axis[:2], [-axis[1], axis[0]]]).T
    rings = [(p - pivot[:2]) @ frame for p in loops]
    if digits is not None:
        rings = [np.round(r, digits) for r in rings]
    outer = max(range(len(rings)), key=lambda k: Polygon(rings[k]).area)
    result = Polygon(rings[outer], [r for k, r in enumerate(rings) if k != outer])
    if not result.is_valid:
        raise ValueError("Invalid polygonal gear profile")
    return result


def cut_area(a, b, z, t, H):
    s, c = sin(t), cos(t)
    q = affine_transform(b, [1, 0, 0, 1 / c, 0, -z * tan(t)])
    common = a.intersection(q)
    if common.is_empty:
        return 0.0
    ymin, ymax = sorted(((z * c - H) / s, (z * c + H) / s))
    xmin, lo, xmax, hi = common.bounds
    if ymin <= lo and hi <= ymax:
        return common.area
    if ymax <= lo or hi <= ymin:
        return 0.0
    return common.intersection(box(xmin - 1, ymin, xmax + 1, ymax)).area


def source_cap_reference(reference):
    """Intersect the complete original end faces at each end (also valid for helical flanks)."""
    ends = []
    for shape in bodies(reference["case"]):
        by_z = {}
        for item in explore(shape, TopAbs_FACE):
            face = TopoDS.Face_s(item)
            plane = oriented_plane(face)
            if plane and not any(plane[:2]):
                by_z[float(-plane[3] / plane[2])] = cap_face(face)
        if len(by_z) != 2:
            raise ValueError("Expected two horizontal input end caps")
        ends.append(by_z)
    if ends[0].keys() != ends[1].keys() or any(reference["translation"]):
        raise ValueError("Expected a tilt at matching end heights")
    results = []
    for n, digits in ((8, 10), (32, 10), (128, 10), (256, 10), (256, 9), (256, 11)):
        jumps = []
        for z in sorted(ends[0]):
            a, b = (
                profile(loops_xy(body[z], n), reference["pivot"], reference["omega"], digits) for body in ends
            )
            common = a.intersection(b)
            x, y, X, Y = common.bounds
            first = common.intersection(box(x - 1, 0, X + 1, max(1, Y + 1)))
            positive = 0 if first.is_empty else first.area * first.centroid.y
            jumps.append(2 * positive - common.area * common.centroid.y)
        results.append(dict(chords_per_curved_span=n, decimal_places_mm=digits, ends=jumps, jump=sum(jumps)))
    return dict(case=reference["case"], cad_jump=reference["jump"], rows=results)


def integrate_volume(a, b, t, H, order, common):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    levels = {-H, H}
    # Resolve the two moving ends separately from the full-height central interval.
    coords = [a.bounds[1], a.bounds[3]]
    for part in getattr(common, "geoms", [common]):
        coords.extend([part.bounds[1], part.centroid.y, part.bounds[3]])
    for y in coords:
        for end in (-H, H):
            levels.add(max(-H, min(H, (end + sin(t) * y) / cos(t))))
    levels = sorted(levels)
    total = 0.0
    for lo, hi in zip(levels, levels[1:]):
        delta = (hi - lo) / 2
        z = (lo + hi) / 2 + delta * nodes
        total += delta * sum(w * cut_area(a, b, h, t, H) for w, h in zip(weights, z))
    return total


def run(reference):
    caps = []
    heights = []
    checks = []
    for shape in bodies(reference["case"]):
        planar = []
        xy_drift = weight_drift = z_drift = 0.0
        for item in explore(shape, TopAbs_FACE):
            face = TopoDS.Face_s(item)
            p = oriented_plane(face)
            if p and not any(p[:2]):
                planar.append((float(-p[3] / p[2]), face))
                continue
            s = BRepAdaptor_Surface(face)
            if s.GetType() == GeomAbs_Cylinder:
                if any(s.Cylinder().Axis().Direction().Coord()[:2]):
                    raise ValueError("Cylinder axis is not vertical")
                continue
            if s.GetType() != GeomAbs_BSplineSurface:
                raise ValueError("Untested flank type in independent prism control")
            surface = s.BSpline()
            for i in range(1, surface.NbUPoles() + 1):
                x, y, _ = surface.Pole(i, 1).Coord()
                weight = surface.Weight(i, 1)
                for j in range(1, surface.NbVPoles() + 1):
                    X, Y, Z = surface.Pole(i, j).Coord()
                    xy_drift = max(xy_drift, abs(x - X), abs(y - Y))
                    z_drift = max(z_drift, abs(Z - surface.Pole(1, j).Z()))
                    weight_drift = max(weight_drift, abs(weight - surface.Weight(i, j)))
        if max(xy_drift, z_drift) > 1e-6 or weight_drift != 0:
            raise ValueError("Actual flanks are outside the prismatic control")
        checks.append(
            dict(max_xy_column_drift_mm=xy_drift, max_z_row_drift_mm=z_drift, max_weight_change=weight_drift)
        )
        if len(planar) != 2:
            raise ValueError("Expected two horizontal ends")
        planar.sort(key=lambda x: x[0])
        heights.append([v for v, _ in planar])
        caps.append(cap_face(planar[1][1]))
    if heights[0] != heights[1] or sum(heights[0]) / 2 != reference["pivot"][2]:
        raise ValueError("Misaligned ends")
    H = (heights[0][1] - heights[0][0]) / 2
    hs = (1e-5, 1e-6, 1e-7, 2.5e-8)
    rows = []
    for chords in (8, 32, 128):
        p, q = [profile(loops_xy(c, chords), reference["pivot"], reference["omega"]) for c in caps]
        nominal = p.intersection(q)
        # Every projected slice of Q stays within this distance of Q's nominal footprint.
        max_h = max(hs)
        motion = max(abs(q.bounds[1]), abs(q.bounds[3])) * (1 / cos(max_h) - 1) + H * tan(max_h)
        pad = max(0.05, 10 * motion)
        # A's possible intersection points lie in A intersect buffer(Q); pad covers Q preimages too.
        near = p.intersection(q.buffer(pad, quad_segs=8))
        x, y, X, Y = near.bounds
        region = box(x - pad, y - pad, X + pad, Y + pad)
        a, b = p.intersection(region), q.intersection(region)
        if abs(nominal.area - a.intersection(b).area) > 1e-11:
            raise ArithmeticError("Invalid cropped profile")
        for h in hs:
            orders = (8, 16) if h == hs[-1] else (8,)
            for order in orders:
                v = [integrate_volume(a, b, t, H, order, nominal) for t in (-h, h)]
                base = 2 * H * nominal.area
                left, right = (base - v[0]) / h, (v[1] - base) / h
                rows.append(
                    dict(
                        chords_per_curved_span=chords,
                        h_rad=h,
                        gauss_order=order,
                        nominal_mm3=base,
                        minus_mm3=v[0],
                        plus_mm3=v[1],
                        left=left,
                        right=right,
                        jump=left - right,
                        full_profile_vertices=[sum(len(k) for k in loops_xy(c, chords)) for c in caps],
                    )
                )
            print(reference["case"], chords, h, left - right, flush=True)
    richardson = {}
    for n in (8, 32, 128):
        fine = [r for r in rows if r["chords_per_curved_span"] == n and r["gauss_order"] == 8]
        richardson[n] = {k: (4 * fine[-1][k] - fine[-2][k]) / 3 for k in ("left", "right", "jump")}
    return dict(
        case=reference["case"],
        cad_left=reference["left"],
        cad_right=reference["right"],
        cad_jump=reference["jump"],
        prism_check=checks,
        extrapolated=richardson,
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--end-faces", action="store_true")
    args = p.parse_args()
    result = (source_cap_reference if args.end_faces else run)(json.loads(args.reference.read_bytes()))
    args.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n", encoding="utf8")
