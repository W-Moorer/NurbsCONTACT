"""Evaluate fixed-pose support certificates on a Bernstein cap roof and a finite plate."""

import argparse
import ctypes as ct
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import tempfile
from fractions import Fraction as Q
from statistics import median
from time import perf_counter_ns

import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCP.IFSelect import IFSelect_RetDone
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.gp import gp_Pnt

from face_partition import cap_solid

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "results/aes/contact-research/face-partition/static.json"
PI_LO = Q(314159265358979323846264338327950288419716939937510, 10**50)
PI_HI = PI_LO + Q(1, 10**50)
CURVATURE = Q(1, 200)  # mm^-1
ORIGINS = ((0, 0, 0), (2, -1, 3))  # mm, in the roof frame
STIFFNESS = (1000., 40.)  # N/mm or N/mm^3
BUDGETS = {"tight": (1., 15.), "loose": (12., 150.)}  # N and N mm, componentwise
DP = ct.POINTER(ct.c_double)


def enclosure(q):
    """Smallest binary64 interval enclosing the rational q."""
    v = float(q)
    return (math.nextafter(v, -math.inf) if v > q else v, math.nextafter(v, math.inf) if v < q else v)


def doubles(values):
    flat = np.asarray(values, dtype=np.float64).ravel()
    return (ct.c_double * len(flat))(*flat)


def load_bridge(folder):
    cpp = ROOT / "benchmarks/aes/region_bounds_bridge.cpp"
    if os.name == "nt":
        lib = folder / "build/Release/region_bounds.dll"
        (folder / "CMakeLists.txt").write_text(
            'cmake_minimum_required(VERSION 3.20)\nproject(region_bounds LANGUAGES CXX)\n'
            f'add_library(region_bounds SHARED "{cpp.as_posix()}")\n'
            f'target_include_directories(region_bounds PRIVATE "{(ROOT / "include").as_posix()}")\n'
            'target_compile_features(region_bounds PRIVATE cxx_std_20)\n'
            'target_compile_options(region_bounds PRIVATE /fp:strict)\n', encoding="utf-8")
        subprocess.run(["cmake", "-S", ".", "-B", "build", "-A", "x64"], cwd=folder, check=True)
        args = ["cmake", "--build", "build", "--config", "Release"]
    else:
        lib = folder / "region_bounds.so"
        args = [os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-ffp-contract=off", "-fPIC",
                "-shared", "-I", str(ROOT / "include"), str(cpp), "-o", str(lib)]
    subprocess.run(args, cwd=folder, check=True)
    api = ct.CDLL(str(lib))
    api.create_roof.restype = ct.c_void_p
    api.create_roof.argtypes = [ct.c_int, DP, ct.POINTER(ct.c_int), DP, ct.c_double, ct.c_double, DP, ct.c_uint]
    api.free_roof.argtypes = [ct.c_void_p]
    api.free_roof.restype = None
    api.query_roof.argtypes = [ct.c_void_p, DP, ct.c_int, DP]
    api.roof_load.argtypes = [DP, ct.c_double, ct.c_int, DP, DP]
    api.roof_load.restype = None
    api.test_budget.argtypes = [ct.c_int, DP, ct.c_int, DP, ct.c_int, DP, DP]
    return api


class Cover:
    def __init__(self, api, ends, polys, levels):
        self.api = api
        deg = [len(p) - 1 for p in polys]
        if any(p[-1] != q[0] for p, q in zip(polys, polys[1:])):
            raise ValueError("discontinuous source")
        controls = [polys[0][0], *(v for p in polys for v in p[1:])]
        self.handle = api.create_roof(len(deg), doubles(ends), (ct.c_int * len(deg))(*deg),
                                      doubles([enclosure(x) for x in controls]), 8., 4.,
                                      doubles(enclosure(CURVATURE)), levels)
        self.capacity = len(deg) * 2**levels
        if not self.handle:
            raise ValueError("roof compilation failed")

    def close(self):
        self.api.free_roof(self.handle)

    def query(self, z, xmin=-20., ztop=None):
        out = (ct.c_double * (5 * self.capacity))()
        n = self.api.query_roof(self.handle, doubles([xmin, 20, -10, 10, z, z + 3 if ztop is None else ztop]),
                                self.capacity, out)
        if n == -1:
            return None
        if n < 0:
            raise RuntimeError("roof query failed")
        return [tuple(out[j:j + 5]) for j in range(0, 5 * n, 5)]


def cap_profile(centers, heights):
    """Exact rational counterpart of the cubic Hermite source used in face_partition."""
    ends = [-18, 18] if len(centers) == 1 else [-18, -4, 4, 18]
    polys = []
    for a, b in zip(ends, ends[1:]):
        vals = []
        for x in (a, b):
            j = min(range(len(centers)), key=lambda i: abs(x - centers[i]))
            dx = x - centers[j]
            vals.append((heights[j] - CURVATURE * dx**2, -2 * CURVATURE * dx))
        (za, da), (zb, db) = vals
        third = Q(b - a, 3)
        polys.append([za, za + third * da, zb - third * db, zb])
    return ends, polys


def local_load(center, height, level, law, origin):
    """Closed-form regional integral on one circular parabolic cap, rounded outwards."""
    d = max(Q(0), height - Q(level))
    if law == 0:
        lo = hi = Q(STIFFNESS[0]) * d
    else:
        factor = Q(STIFFNESS[1]) * d**2 / (2 * CURVATURE)
        lo, hi = factor * PI_LO, factor * PI_HI
    output = []
    for lever in (0, 0, 1, -origin[1], origin[0] - center, 0):
        lower, upper = sorted([lo * lever, hi * lever])
        output.append([enclosure(lower)[0], enclosure(upper)[1]])
    return np.array(output)


def return_load(known, law):
    if not known:
        return np.zeros(6)
    value = np.sum([k.mean(axis=1) for k in known], axis=0) / (1 if law else len(known))
    # Mimic a reported load rounded to 0.01 in the corresponding N or N mm units.
    return np.round(value, 2)


def passed(api, known, optional, law, returned, budget):
    return bool(api.test_budget(len(known), doubles(known), len(optional), doubles(optional), law,
                                doubles(returned), doubles(budget)))


def optional_box(api, block, law, origin):
    out = (ct.c_double * 12)()
    api.roof_load(doubles(block), STIFFNESS[law], law, doubles(origin), out)
    return np.asarray(out).reshape(6, 2).copy()


def exact_pair(centers, heights, level, law, origin):
    loads = [local_load(c, h, level, law, origin).mean(axis=1)
             for c, h in zip(centers, heights) if h > Q(level)]
    return sum(loads, np.zeros(6)) / (1 if law else max(1, len(loads)))


def exact_bodies(centers, heights, level, law):
    return [sign * exact_pair(centers, heights, level, law, o) for sign, o in zip((1, -1), ORIGINS)]


def check_cover(api, blocks, centers, heights, level):
    """Use the exact distinct disks to check the complete footprint and both load laws."""
    seen = set()
    for block in blocks:
        xlo, xhi, dmax, ymax, confirmed = block
        members = []
        for j, (c, h) in enumerate(zip(centers, heights)):
            d = h - Q(level)
            if d > 0 and xlo <= c <= xhi:
                assert d <= Q(dmax) and d <= CURVATURE * Q(ymax)**2
                assert d <= CURVATURE * min(c - Q(xlo), Q(xhi) - c)**2
                for law, origin in itertools.product(range(2), ORIGINS):
                    actual = local_load(c, h, level, law, origin)
                    bounded = optional_box(api, block, law, origin)
                    assert np.all(bounded[:, 0] <= actual[:, 0]) and np.all(actual[:, 1] <= bounded[:, 1])
                members.append(j)
        assert len(members) <= 1 and (members or not confirmed) and not seen.intersection(members)
        seen.update(members)
    assert seen == {j for j, h in enumerate(heights) if h > Q(level)}


def decide(api, blocks, centers, heights, z, law, budget, test=True):
    tolerance = [budget[0]] * 3 + [budget[1]] * 3
    allowed = True
    values = []
    for body, origin in enumerate(ORIGINS):
        known, optional = [], []
        for block in blocks:
            if block[4]:
                # Once a block has an interior witness its local evaluator can
                # use its cap polynomial. Optional blocks have no such call.
                local = [j for j, c in enumerate(centers) if block[0] <= c <= block[1]]
                assert len(local) == 1
                j = local[0]
                known.append(local_load(centers[j], heights[j], z, law, origin))
            else:
                optional.append(optional_box(api, block, law, origin))
        if body == 1:
            known = [-b[:, ::-1] for b in known]
            optional = [-b[:, ::-1] for b in optional]
        returned = return_load(known, law)
        if test:
            allowed &= passed(api, known, optional, law, returned, tolerance)
        values.append(returned)
    return allowed, values


def read_step_shape(folder, centers, heights, split):
    name = folder / "cap.step"
    solid = cap_solid(np.array(centers), np.array(heights, dtype=float), split)
    writer = STEPControl_Writer()
    assert writer.Transfer(solid, STEPControl_AsIs) == IFSelect_RetDone and writer.Write(str(name)) == IFSelect_RetDone
    reader = STEPControl_Reader()
    assert reader.ReadFile(str(name)) == IFSelect_RetDone
    reader.TransferRoots()
    return reader.OneShape()


def discover(shape, z):
    plate = BRepPrimAPI_MakeBox(gp_Pnt(-20, -10, z), 40, 20, 3).Shape()
    common = BRepAlgoAPI_Common(shape, plate)
    if not common.IsDone():
        raise RuntimeError("OCCT solid intersection failed")
    regions = []
    iterator = TopExp_Explorer(common.Shape(), TopAbs_SOLID)
    while iterator.More():
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(iterator.Current(), props)
        regions.append((props.CentreOfMass().X(), props.Mass()))
        iterator.Next()
    return sorted(regions)


def edge_max(z0, z1, zm):
    a = 2 * (z0 + z1 - 2 * zm)
    b = z1 - z0 - a
    best = max(z0, z1)
    if a < 0:
        t = -b / (2 * a)
        if 0 < t < 1:
            best = max(best, z0 + t * (b + a * t))
    return best


def triangle_max(values):
    """Maximum of a strictly concave P2 triangular graph on its closed simplex."""
    z0, z1, z2, z01, z02, z12 = values
    a, c = 2 * (z0 + z1 - 2 * z01), 2 * (z0 + z2 - 2 * z02)
    d, e = z1 - z0 - a, z2 - z0 - c
    b = 4 * (z12 - z0 - (d + e) / 2) - a - c
    determinant = 4 * a * c - b**2
    assert a < 0 and determinant > 0
    peak = max(edge_max(z0, z1, z01), edge_max(z0, z2, z02), edge_max(z1, z2, z12))
    u, v = (b * e - 2 * c * d) / determinant, (b * d - 2 * a * e) / determinant
    if min(u, v, 1 - u - v) >= 0:
        peak = max(peak, z0 + d * u + e * v + a * u**2 + b * u * v + c * v**2)
    return peak


class TriangleControl:
    """Two exact curved source triangles per quadratic cap and the intervening ridge bound."""
    def __init__(self, ends, polys):
        self.bridge_max = max(polys[1])
        self.caps = []
        for idx in (0, 2):
            left, right = ends[idx:idx + 2]
            p = polys[idx]
            assert p[3] - 3 * p[2] + 3 * p[1] - p[0] == 0

            def z(pt):
                x, y = pt
                t = Q(x - left, right - left)
                return sum(math.comb(3, i) * t**i * (1-t)**(3-i) * v for i, v in enumerate(p)) - CURVATURE * y**2

            def mid(a, b):
                return tuple((Q(x) + y) / 2 for x, y in zip(a, b))

            a, b, c, d = (left, -8), (right, -8), (right, 8), (left, 8)
            caps = []
            for tri in ((a, b, c), (a, c, d)):
                p0, p1, p2 = tri
                nodes = (*tri, mid(p0, p1), mid(p0, p2), mid(p1, p2))
                caps.append(triangle_max([z(pt) for pt in nodes]))
            join = edge_max(z(a), z(c), z(mid(a, c)))
            self.caps.append((caps, join))

    def discover(self, level):
        z = Q(level)
        assert z > self.bridge_max
        active = []
        for j, (peaks, join) in enumerate(self.caps):
            count = sum(v > z for v in peaks)
            if count == 2:
                assert join > z  # positive path across the physical triangle seam
            if count:
                active.append(j)
        return active


def online_run(api, cover, resolve, levels, centers, heights, law, budget, mode):
    calls, values = 0, []
    start = perf_counter_ns()
    for z in levels:
        blocks = None if mode == "direct" else cover.query(z)
        accept = False
        if blocks is not None and (mode == "budget_gated" or all(b[4] for b in blocks)):
            accept, result = decide(api, blocks, centers, heights, z, law, budget, test=mode == "budget_gated")
        if not accept:
            calls += 1
            ids = resolve(z)
            assert len(set(ids)) == len(ids)
            result = [sign * return_load([local_load(centers[j], heights[j], z, law, o) for j in ids], law)
                      for sign, o in zip((1, -1), ORIGINS)]
        values.append(result)
    elapsed = (perf_counter_ns() - start) * 1e-9
    reference = [exact_bodies(centers, heights, z, law) for z in levels]
    error = np.abs(np.asarray(values) - reference)
    assert error[:, :, :3].max() <= budget[0] and error[:, :, 3:].max() <= budget[1]
    return dict(wall_s=elapsed, full_discoveries=calls,
                max_force_error_N=float(error[:, :, :3].max()), max_moment_error_Nm=float(error[:, :, 3:].max()) / 1000)


def mechanics_controls(api):
    rng = random.Random(62137)
    checked = 0
    for law in range(2):
        for _ in range(100):
            m, k = rng.randrange(4), rng.randrange(1, 5)
            boxes = []
            for j in range(m + k):
                lo = np.array([rng.randrange(-20, 16) for _ in range(6)], dtype=float)
                boxes.append(np.column_stack([lo, lo + [rng.randrange(6) for _ in range(6)]]))
            target = np.array([rng.randrange(-10, 11) for _ in range(6)])
            candidates = []
            for flags in itertools.product((False, True), repeat=k):
                members = boxes[:m] + [b for b, active in zip(boxes[m:], flags) if active]
                candidates.append(sum(members, np.zeros((6, 2))) / (1 if law else max(1, len(members))))
            required = np.max(np.abs(candidates - target[:, None]), axis=(0, 2))
            for sign in (-1, 1):
                budget = np.maximum(0., required + sign * .1)
                outcome = passed(api, boxes[:m], boxes[m:], law, target, budget)
                assert outcome == bool(np.all(budget >= required))
                checked += 1
    # Prior integration uncertainty alone crosses the force budget.
    uncertain = np.zeros((6, 2))
    uncertain[2] = [9, 11]
    assert not passed(api, [uncertain], [], 0, [0, 0, 10, 0, 0, 0], [.5] * 6)
    return checked


def topology_controls(api):
    # Two possible maxima separated by an unresolved valley inside a single
    # quartic Bernstein span; the coarse block must not be counted as optional-one.
    values = [Q(x, 100) for x in (-1, 5, -9, 5, -1)]
    coarse = Cover(api, [-2, 2], [values], 0)
    refined = Cover(api, [-2, 2], [values], 5)
    assert coarse.query(0) is None
    fine = refined.query(0)
    assert fine is not None and len(fine) == 2 and all(b[4] for b in fine)
    # Positive paths across a CAD seam between two monotone linear spans.
    seam = Cover(api, [-2, 0, 2], [[Q(-1), Q('.05')], [Q('.05'), Q(-1)]], 1)
    assert len(seam.query(0)) == 1 and seam.query(0)[0][4]
    assert seam.query(0, xmin=-1) is None and seam.query(0, ztop=.01) is None
    for cover in (coarse, refined, seam):
        cover.close()
    return {"coarse_hidden_split": "fallback", "refined_components": len(fine),
            "connected_across_face_seam": 1, "clipped_plate": "fallback", "thin_plate": "fallback"}


def run(folder, api):
    centers, heights = [-10, 10], [Q('.075'), Q('.09')]
    source = cap_profile(centers, heights)
    start = perf_counter_ns()
    cover = Cover(api, *source, levels=2)
    compile_ns = perf_counter_ns() - start
    ops = mechanics_controls(api)
    topology = topology_controls(api)
    shape = read_step_shape(folder, centers, heights, False)
    # Uniform half-bin offsets avoid evaluating a known analytical tangency.
    # Permutation fixes the order before the geometry or budgets are queried.
    levels = [float(Q(64, 1000) + Q(2 * ((j * 17) % 40) + 1, 2000)) for j in range(40)]
    rows, query_times, decision_times = [], [], []
    for z in levels:
        start = perf_counter_ns()
        blocks = cover.query(z)
        query_times.append(perf_counter_ns() - start)
        assert blocks is not None
        row = dict(plate_z_mm=z, blocks=blocks, policies={})
        for law, name in enumerate(("shared", "additive")):
            for budget_name, budget in BUDGETS.items():
                start = perf_counter_ns()
                skip, values = decide(api, blocks, centers, heights, z, law, budget)
                decision_times.append(perf_counter_ns() - start)
                errors = np.abs(values - np.array(exact_bodies(centers, heights, z, law)))
                if skip:
                    assert np.max(errors[:, :3]) <= budget[0] and np.max(errors[:, 3:]) <= budget[1]
                row["policies"][name + "_" + budget_name] = dict(
                    pass_budget=skip, confirmed_only_force_error_N=float(np.max(errors[:, :3])),
                    confirmed_only_moment_error_Nm=float(np.max(errors[:, 3:])) / 1000)
        # Independent checks occur after all four mechanical decisions.
        check_cover(api, blocks, centers, heights, z)
        start = perf_counter_ns()
        measured = discover(shape, z)
        row["occt_common_ns"] = perf_counter_ns() - start
        expected = [(c, float((h - Q(z))**2 * PI_LO / (2 * CURVATURE)))
                    for c, h in zip(centers, heights) if h > Q(z)]
        assert len(measured) == len(expected)
        if measured:
            np.testing.assert_allclose(np.array(measured)[:, 0], np.array(expected)[:, 0], atol=.01, rtol=0)
            np.testing.assert_allclose(np.array(measured)[:, 1], np.array(expected)[:, 1], rtol=.012, atol=1e-7)
        row["occt_centers_mm_volume_mm3"] = measured
        rows.append(row)

    results = {}
    for key in rows[0]["policies"]:
        uncertain = [r for r in rows if any(not b[4] for b in r["blocks"])]
        skipped = [r for r in uncertain if r["policies"][key]["pass_budget"]]
        accepted = [r for r in rows if r["policies"][key]["pass_budget"]]
        results[key] = dict(heldout=len(rows), optional_poses=len(uncertain), skipped_with_optional=len(skipped),
                            skipped_with_present_optional=sum(len(r["occt_centers_mm_volume_mm3"]) >
                                                             sum(b[4] for b in r["blocks"]) for r in skipped),
                            full_discoveries=len(rows) - len(accepted),
                            max_returned_force_error_N=max(r["policies"][key]["confirmed_only_force_error_N"] for r in accepted),
                            max_returned_moment_error_Nm=max(r["policies"][key]["confirmed_only_moment_error_Nm"] for r in accepted))
    # Independent archived fixed-96 compiled-CAD loads at z=0, using both
    # STEP partitions. Compare to the certified exact continuum box separately.
    archive = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    checks = []
    for ar in archive["updated"]["fixed96"]:
        cs, hs = {"single": ([0], [Q('.075')]), "symmetric": (centers, [Q('.075')] * 2),
                  "right-loaded": (centers, heights), "left-loaded": (centers, heights[::-1])}[ar["case"]]
        cv = Cover(api, *cap_profile(cs, hs), levels=2)
        blocks = cv.query(0)
        check_cover(api, blocks, cs, hs, 0)
        assert sum(b[4] for b in blocks) == len(blocks) == ar["regions"]
        ref = exact_pair(cs, hs, 0, 0, ORIGINS[0])
        checks.append(dict(case=ar["case"], split=ar["split"], regions=ar["regions"],
                           force_error_N=float(np.max(np.abs(ref[:3] - ar["force_N"]))),
                           moment_error_Nm=float(np.max(np.abs(ref[3:] / 1000 - ar["moment_Nm"])))))
        cv.close()
    start = perf_counter_ns()
    triangles = TriangleControl(*source)
    tri_ns = perf_counter_ns() - start
    for z in levels:
        assert triangles.discover(z) == [i for i, h in enumerate(heights) if h > Q(z)]

    def resolve_step(z):
        return [min(range(len(centers)), key=lambda j: abs(c - centers[j])) for c, _ in discover(shape, z)]

    replay = {}
    for backend, resolve in (("step_boolean", resolve_step), ("direct_curved_triangles", triangles.discover)):
        replay[backend] = {}
        for law, name in enumerate(("shared", "additive")):
            modes = ["always_resolve_optional", "budget_gated"]
            if backend == "direct_curved_triangles":
                modes.append("direct")
            record = {m: [] for m in modes}
            replay[backend][name + "_tight"] = record
            for order in (modes, reversed(modes)):
                for mode in order:
                    record[mode].append(online_run(api, cover, resolve, levels, centers, heights,
                                                   law, BUDGETS["tight"], mode))
    cover.close()
    return dict(schema=1, archive_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
                platform=platform.platform(), budgets_N_Nmm=BUDGETS, origins_mm=ORIGINS,
                exhaustive_budget_tests=ops, topology_controls=topology, policies=results, paired_online_replays=replay,
                archived_static=checks,
                timing_ns=dict(compile_once=compile_ns, triangle_preparation=tri_ns, median_cover_query=median(query_times),
                               median_decision_including_python_local_evaluator=median(decision_times),
                               median_full_OCCT_common_and_volume=median(r["occt_common_ns"] for r in rows)),
                rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--build-dir", type=Path, help="reuse a C++ bridge build directory on subsequent replays")
    args = parser.parse_args()
    # Windows holds loaded DLL files open until explicitly unloaded.
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        build = args.build_dir.resolve() if args.build_dir else folder
        build.mkdir(parents=True, exist_ok=True)
        api = load_bridge(build)
        try:
            report = run(folder, api)
        finally:
            if os.name == "nt":
                import _ctypes
                _ctypes.FreeLibrary(api._handle)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n", encoding="utf-8")
