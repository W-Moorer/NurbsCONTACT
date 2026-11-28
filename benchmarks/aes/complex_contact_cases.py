"""Shared eight-pad fixture, multiscale sphere array and a reducer preload sweep."""

import argparse
import json
import math
import subprocess
import sys
from fractions import Fraction as Q
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mpmath as mp
import numpy as np
from flint import ctx
from OCP.BRep import BRep_Builder
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeSphere
from OCP.TopoDS import TopoDS_Compound
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

from cap_twist_cad import prepare as prepare_twist
from cap_twist_integral import one_sided_rates
from export_pressure_contours import native_common_chains
from friction_capacity_comparison import REVISION, author_solver, inverse, polar_check
from friction_torque_capacity import capacity, prepare as prepare_friction
from load_sharing_range import Patch, equilibrium, extremum, lp_bounds, step_cases
from pressure_polyline_comparison import polygon_skin
from pressure_section_chain import pave, section_chain
from pressure_section_comparison import moments


def pads():
    # Each diametrically opposite pair shares its nominal gap. Tolerances are independent.
    return [(sign * x, sign * 2, g) for x, g in zip((-9, -3, 3, 9), (0, 4, 11, 21)) for sign in (-1, 1)]


def compound(parts):
    shape = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(shape)
    for solid in parts:
        builder.Add(shape, solid)
    return shape


def checked_range(patches, load):
    witnesses = [extremum(patches, Q(load), side) for side in (False, True)]
    bounds = [float(w["value"]) for w in witnesses]
    reference = lp_bounds(patches, load)
    if not np.allclose(bounds, reference, atol=1e-7, rtol=0):
        raise ArithmeticError("Independent LP disagrees")
    return dict(bounds=bounds, lp=reference, witnesses=witnesses)


def clamp(load):
    geometry = pads()
    approach = equilibrium([(Q(g), Q(12)) for x, y, g in geometry], Q(load))
    reactions = [12 * max(0, approach - g) for x, y, g in geometry]
    assert sum(reactions) == load
    # Torque about y for forces in +z. Distances are mm, gaps micrometres.
    patches = [Patch(Q(-x), Q(10), Q(14), Q(g) - 1, Q(g) + 1) for x, y, g in geometry]
    yrange = checked_range(patches, load)
    parts = []
    rectangles = []
    for (x, y, g), r in zip(geometry, reactions):
        if not r:
            continue
        # Each pad is 2 by 1 mm. Author grid uses a 10 N friction budget.
        weight = 10 * r / (2 * load)
        a, b, c, d = x - 1, y - 0.5, x + 1, y + 0.5
        parts.append(dict(vertices=[(a, b), (c, b), (c, d), (a, d)], density=str(weight)))
        rectangles.append((a, b, c, d, float(weight)))
    body = prepare_friction(parts)
    grid = author_solver(None, 101, rectangles=rectangles)
    fine = author_solver(None, 201, "cached", rectangles=rectangles)
    scale = float(Q(load, 40))  # mu=1/4; scale both forces and moments from 10 N.
    zero = capacity(body, [0, 0])
    pure = sum(map(Q, zero["maximum"])) / 2
    equal_parts = [dict(vertices=p["vertices"], density=str(Q(5, len(parts)))) for p in parts]
    equal_body = prepare_friction(equal_parts)
    assert equal_body[1] == body[1]
    queries = []
    for fraction in (Q(1, 2), Q(4, 5), Q(19, 20)):
        for dx, dy in ((1, 0), (0, 1), (Q(3, 5), Q(4, 5)), (Q(-3, 5), Q(4, 5))):
            force = [10 * fraction * dx, 10 * fraction * dy]
            cert = capacity(body, force)
            assert cert["status"] == "certified"
            lo, hi = map(Q, cert["maximum"])
            target = np.array(list(map(float, force)))
            f, m = polar_check(body, [float(Q(l)) for l in cert["multiplier"]])
            assert np.linalg.norm(f - target) < 1e-8 and abs(m - float(lo)) < 1e-8
            controls = [inverse(fn, target, [0, 0]) for fn in (grid, fine)]
            assert max(c["force_error"] for c in controls) < 1e-7
            ellipse = float(pure) * math.sqrt(1 - float(fraction) ** 2)
            equal = capacity(equal_body, force)
            assert equal["status"] == "certified"
            uniform = scale * float(sum(map(Q, equal["maximum"])) / 2)
            counts = {name: [0, 0] for name in ("ellipse", "grid101", "grid201")}
            # Applied torques span 5% to 100% of W times the 10 mm reference arm.
            for t in range(5, 101, 5):
                if lo < t <= hi:
                    raise ArithmeticError("Test load falls inside the numerical uncertainty")
                for name, limit in zip(counts, [ellipse, *[c["moment"] for c in controls]]):
                    if t <= limit and t > hi:
                        counts[name][0] += 1
                    if t > limit and t <= lo:
                        counts[name][1] += 1
            queries.append(
                dict(
                    force_N=(scale * target).tolist(),
                    certificate_at_10N=cert,
                    torque_Nmm=scale * float((lo + hi) / 2),
                    independent_Nmm=scale * m,
                    equal_active_pad_pressure_Nmm=uniform,
                    ellipse_Nmm=scale * ellipse,
                    grid_Nmm=[scale * c["moment"] for c in controls],
                    false_admit_reject=counts,
                )
            )
    return dict(
        preload_N=load,
        nominal_approach_um=approach,
        normal_loads_N=reactions,
        moment_y_Nmm=yrange,
        friction_scale=scale,
        queries=queries,
    )


def rectangle_positive_integral(x, y, a, b, c):
    # Direct vertical-column volume. Integrate [a X+b Y+c]+ over a 2-by-1 pad.
    xp = (x - 1, x + 1)
    yp = (y - mp.mpf(".5"), y + mp.mpf(".5"))
    pos = lambda v: max(mp.mpf(0), v)
    if a and b:
        return sum(
            (-1) ** (i + j) * pos(a * u + b * v + c) ** 3 for i, u in enumerate(xp) for j, v in enumerate(yp)
        ) / (6 * a * b)
    if a:
        return (pos(a * xp[1] + c) ** 2 - pos(a * xp[0] + c) ** 2) / (2 * a)
    if b:
        return (pos(b * yp[1] + c) ** 2 - pos(b * yp[0] + c) ** 2) / b
    return 2 * pos(c)


def transitions():
    geometry = pads()
    # Build down from the measured pad face so the two coincident CAD planes
    # have the same binary coordinate; a bottom-plus-height sum can round differently.
    fixed = compound(
        BRepPrimAPI_MakeBox(
            gp_Ax2(gp_Pnt(x - 1, y + 0.5, -g / 1000), gp_Dir(0, 0, -1), gp_Dir(1, 0, 0)), 2, 1, 2 - g / 1000
        ).Shape()
        for x, y, g in geometry
    )
    rows = []
    for depth in (0, 4, 11, 21, 25):
        pivot = [0, 0, -depth / 1000]
        plate = BRepPrimAPI_MakeBox(gp_Pnt(-15, -15, pivot[2]), 30, 30, 1).Shape()
        prepared = prepare_twist(fixed, plate)
        for wx, wy in ((1, 0), (0, 1), (0.6, 0.8)):
            vz = 0.5
            left, right, _, jump, _ = one_sided_rates(prepared, pivot, [0, 0, vz], [wx, wy, 0])
            with mp.workdps(45):

                def volume(t):
                    a, b = mp.mpf(str(wy)) * mp.tan(t), -mp.mpf(str(wx)) * mp.tan(t)
                    return sum(
                        rectangle_positive_integral(x, y, a, b, mp.mpf(depth - g) / 1000 - vz * t)
                        for x, y, g in geometry
                    )

                steps = []
                for exponent in (4, 5, 6):
                    h = mp.mpf(10) ** -exponent
                    steps.append(
                        [float(h), float((volume(0) - volume(-h)) / h), float((volume(h) - volume(0)) / h)]
                    )
            assert max(abs(float(left) - steps[-1][1]), abs(float(right) - steps[-1][2])) < 1e-8
            rows.append(
                dict(
                    approach_um=depth,
                    axis=[wx, wy],
                    entering_pads=sum(g == depth for x, y, g in geometry),
                    left=float(left),
                    right=float(right),
                    single_gradient_error_floor=float(abs(jump)) / 2,
                    reference_h_left_right=steps,
                )
            )
    return rows


def sphere_array():
    # Spheres are disjoint. Without the extra depth, opposite centres cancel moments.
    table = [
        (s * x, s * y, r, h)
        for x, y, r, h in ((14, 4, 2, 0.003), (5, 7, 3, 0.02), (12, -6, 2, 0.08), (2, -3, 1, 0.001))
        for s in (-1, 1)
    ]
    plate = BRepPrimAPI_MakeBox(gp_Pnt(-20, -15, -5), 40, 30, 5).Shape()
    rows = []
    for extra in (0, 0.002):
        beads = [(x, y, r, h + (extra if i == 0 else 0)) for i, (x, y, r, h) in enumerate(table)]
        balls = compound(BRepPrimAPI_MakeSphere(gp_Pnt(x, y, r - h), r).Shape() for x, y, r, h in beads)
        origin = [0, 0, 0]
        chain = section_chain(plate, balls, origin)
        values = np.array([float(v) / 2 for v in moments([chain])])
        fresh = native_common_chains(plate, balls, origin, pave(plate, balls))
        control = np.array([float(v) / 2 for v in moments(fresh)])
        exact = np.zeros(6)
        for x, y, r, h in beads:
            exact += math.pi * h * (2 * r - h) * np.array([0, 0, 1, y, -x, 0])
        assert max(abs(values - exact)) < 1e-8 and max(abs(control - values)) < 1e-8
        polygons = []
        previous = None
        for n in (1, 4, 16, 64, 256, 1024, 2048):
            poly = polygon_skin(chain, n) / 2
            extrap = None if previous is None else poly + (poly - previous[1]) / ((n / previous[0]) ** 2 - 1)
            polygons.append(
                dict(
                    chords_per_span=n,
                    area_error_mm2=max(abs(poly[:3] - exact[:3])),
                    moment_error_mm3=max(abs(poly[3:] - exact[3:])),
                    extrap_area_error=None if extrap is None else max(abs(extrap[:3] - exact[:3])),
                    extrap_moment_error=None if extrap is None else max(abs(extrap[3:] - exact[3:])),
                )
            )
            previous = (n, poly)
        budgets = (1e-6, 1e-6)
        direct = next(
            r["chords_per_span"]
            for r in polygons
            if r["area_error_mm2"] <= budgets[0] and r["moment_error_mm3"] <= budgets[1]
        )
        j = next(
            i
            for i, r in enumerate(polygons)
            if r["extrap_area_error"] is not None
            and r["extrap_area_error"] <= budgets[0]
            and r["extrap_moment_error"] <= budgets[1]
        )
        coarse, fine = (r["chords_per_span"] for r in polygons[j - 1 : j + 1])

        def extrapolated():
            m1, m2 = polygon_skin(chain, coarse), polygon_skin(chain, fine)
            return (m2 + (m2 - m1) / ((fine / coarse) ** 2 - 1)) / 2

        routines = [
            ("rational", lambda: moments([chain])),
            ("direct", lambda: polygon_skin(chain, direct)),
            ("extrapolated", extrapolated),
        ]
        times = {k: [] for k, _ in routines}
        for trial in range(8):
            for k, fn in (routines if trial % 2 == 0 else routines[::-1]):
                start = perf_counter_ns()
                fn()
                if trial:
                    times[k].append(perf_counter_ns() - start)
        rows.append(
            dict(
                extra_depth_mm=extra,
                spheres=beads,
                cad=values.tolist(),
                analytic=exact.tolist(),
                native_boolean=control.tolist(),
                spans=sum(len(e["spans"]) for e in chain["edges"]),
                feng=polygons,
                direct_subdivisions=direct,
                extrapolated_subdivisions=[coarse, fine],
                prepared_query_ns=times,
                median_ns={k: median(v) for k, v in times.items()},
            )
        )
    return rows


def gear_sweep():
    rows = []
    for pose, patches, _ in step_cases(spatial=True):
        if not pose.endswith("/Mx"):
            continue
        for load in (200, 600, 2000):
            ans = checked_range(patches, load)
            rows.append(dict(pose=pose, load_N=load, contacts=len(patches), **ans))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["clamp", "transitions", "sphere-array", "gear-sweep"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--author-source", type=Path)
    args = parser.parse_args()
    with ctx.workprec(192):
        if args.suite == "clamp":
            if (
                not args.author_source
                or subprocess.check_output(
                    ["git", "-C", str(args.author_source), "rev-parse", "HEAD"], text=True
                ).strip()
                != REVISION
            ):
                parser.error("Expected the archived 2024 authors' repository revision")
            sys.path.insert(0, str(args.author_source.resolve()))
            result = dict(
                pad_xy_mm_gap_um=pads(), author_revision=REVISION, cases=[clamp(n) for n in (120, 600, 1200)]
            )
        else:
            result = {"transitions": transitions, "sphere-array": sphere_array, "gear-sweep": gear_sweep}[
                args.suite
            ]()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=1, default=str, allow_nan=False) + "\n", encoding="utf-8"
    )
