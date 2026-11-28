"""Check finite-follower profile certificates against exact cam support and fixed-pose CPU data."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

from profile_contact_certificate import Q, certify


ROOT = Path(__file__).resolve().parents[2]
BOUNDARY = ROOT / "results/aes/cpu-bezier/boundary"


def circle(radius, cx):
    arc = [(1, 0, 1), (1, 1, 1), (0, 1, 2)]
    profile = []
    for _ in range(4):
        profile.append([(cx + radius * x, radius * y, w) for x, y, w in arc])
        arc = [(-y, x, w) for x, y, w in arc]
    return profile


def trace_cases(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 32001:
        raise ValueError("Expected the complete 3.2 s cam control")
    ids = range(137, len(rows), 509)
    return dict(
        source_sha256=sha256(path.read_bytes()).hexdigest(),
        rows=[
            dict(
                step=i,
                pose=[
                    0.0,
                    float(rows[i]["b0_y_m"]),
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    float(rows[i]["b1_angle_rad"]),
                ],
            )
            for i in ids
        ],
    )


def graph_cap(a, b, sign=1):
    # y=sign*(t-a)*(b-t), completed below by three straight edges.
    c = [-a * b, -a * b + (a + b) / 2, (1 - a) * (b - 1)]
    top = [(Q(i, 2), sign * y, 1) for i, y in enumerate(c)]
    return [top, [top[-1], (1, -2, 1)], [(1, -2, 1), (0, -2, 1)], [(0, -2, 1), top[0]]]


def exact_checks():
    a = Q(1, 3) + Q(1, 2**40)
    b = a + Q(1, 2**38)
    width = Q(1, 2**100)
    plane = [(0, 1, 0)]
    narrow = certify(graph_cap(a, b), plane, width)
    peak = ((b - a) / 2) ** 2
    assert len(narrow) == 1 and narrow[0]["peak"][0] <= peak <= narrow[0]["peak"][1]
    misses = [n for n in (16, 96, 384, 4096) if all(not a < Q(j, n) < b for j in range(n + 1))]
    assert len(misses) == 4
    assert certify(graph_cap(a, a), plane, width) == []
    split = certify(graph_cap(a, a, -1), plane, width)
    assert len(split) == 2
    square = [
        [u, v]
        for u, v in zip(
            [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], [(1, 0, 1), (1, 1, 1), (0, 1, 1), (0, 0, 1)]
        )
    ]
    assert certify(square, [(0, 1, 1)], width) == []
    assert len(certify(square, [(0, 1, -1)], width)) == 1
    ring = circle(5, 0)
    clipped = certify(ring, [(0, 1, 0), (1, 0, 3), (-1, 0, -4)], width)
    # 3<x<4 on the upper semicircle has supremal height 4 at x=3.
    assert len(clipped) == 1 and clipped[0]["peak"][0] <= 4 <= clipped[0]["peak"][1]
    assert not certify(ring, [(0, 1, 0), (1, 0, 5)], width)
    return dict(
        narrow_interval=[str(a), str(b)],
        exact_peak=str(peak),
        reported_peak=narrow[0]["peak"],
        uniform_grids_missing=misses,
        positive_arcs_at_internal_even_zero=len(split),
        finite_plate_peak=clipped[0]["peak"],
    )


def constant_breadth():
    # Dhande and Rajaram's Type I family, with a rational 3-4-5 triangle.
    a, b, c, d = 5, 4, 3, 2
    ux, uy = Q(3, 5), Q(4, 5)
    directions = [(1, 0), (ux, uy), (-uy, ux), (-1, 0), (-ux, -uy), (uy, -ux), (1, 0)]
    centers = [(-5, 0), (-Q(16, 5), Q(12, 5)), (0, 0)] * 2
    radii = (a + d, a + d - c, a + b + d - c, b + d - c, b + d, d)
    profile = []
    for (x, y), (z, v), (cx, cy), r in zip(directions[:-1], directions[1:], centers, radii, strict=True):
        u = Q(x * v - y * z) / (1 + x * z + y * v)
        profile.append(
            [
                (cx + r * x, cy + r * y, 1),
                (cx + r * (x - u * y), cy + r * (y + u * x), 1),
                (cx + r * z, cy + r * v, 1 + u * u),
            ]
        )
    # Table 2 specifies support independently as d + C - L*cos(theta-offset).
    beta, alpha = math.acos(0.8), math.acos(0.6)
    switches = [beta, math.pi - alpha, math.pi, math.pi + beta, 2 * math.pi - alpha]
    table = [
        (0, 0, False),
        (b, b, True),
        (b - c, a, False),
        (a + b - c, 0, False),
        (a - c, b, True),
        (a, a, False),
    ]
    rows = []
    for degrees in range(3, 360, 7):
        theta = math.radians(degrees)
        u = Q(math.tan(theta / 2))
        s, co = 2 * u / (1 + u * u), (1 - u * u) / (1 + u * u)
        h, l, offset = table[sum(theta > cut for cut in switches)]
        support = d + h - l * (co * uy + s * ux if offset else co)
        # A common physical height is used throughout the whole revolution.
        height = Q(7, 2)
        expected = max(0, support - height)
        answer = certify(profile, [(co, -s, height)], Q(1, 10**8))
        assert len(answer) == int(bool(expected > 0))
        lo, hi = answer[0]["peak"] if answer else (0, 0)
        assert lo <= expected <= hi and hi - lo <= Q(1, 10**8)
        rows.append(dict(degrees=degrees, exact_depth_mm=str(expected), peak=[str(lo), str(hi)]))
    return dict(dimensions_mm=[a, b, c, d], plane_mm="7/2", rows=rows)


def cam_cases(trace):
    # The STEP cylinder and flat working rectangle have source dimensions in mm.
    step = ROOT / "results/hht/models/cam.step"
    legacy = json.loads((BOUNDARY / "cam-poses.json").read_text())
    if sha256(step.read_bytes()).hexdigest() != legacy["step_sha256"]["cam"]:
        raise ValueError("Different STEP cam")
    profile = circle(105, 24)
    rows = []
    for group, data in (("step-checked", legacy["rows"]), ("uniform-stride", trace["rows"])):
        for row in data:
            pose = row["pose"]
            u = Q(math.tan(pose[-1] / 2))
            s, c = 2 * u / (1 + u * u), (1 - u * u) / (1 + u * u)
            height = 1000 * Q(pose[1])
            # World coordinates are y=s*x+c*y and x=c*x-s*y in the cam frame.
            regions = certify(profile, [(s, c, height), (c, -s, -172), (-c, s, -172)], Q(1, 10**8))
            exact = max(0, 105 + 24 * s - height)
            assert len(regions) == int(bool(exact > 0))
            lo, hi = regions[0]["peak"] if regions else (0, 0)
            assert lo <= exact <= hi and hi - lo <= Q(1, 10**8)
            result = dict(
                group=group,
                step=row["step"],
                pose=pose,
                half_angle_tangent=str(u),
                regions=regions,
                normal_N_interval=[str(5 * lo), str(5 * hi)],
                analytic_N=float(5 * exact),
            )
            if group == "step-checked":
                for key in ("step_force_N", "boundary", "fixed96", "adaptive"):
                    result[key] = row[key]
            rows.append(result)
    return dict(
        trace_sha256=trace["source_sha256"],
        step_sha256=legacy["step_sha256"]["cam"],
        cases=rows,
        analytic_tests=exact_checks(),
        noncircular=constant_breadth(),
    )


def controls(trace, method, exe, assets):
    from cpu_boundary_replay import replay

    rows = json.loads((BOUNDARY / "cam-poses.json").read_text())["rows"] + trace["rows"]
    stage = dict(
        stage=1,
        steps=[r["step"] for r in rows],
        poses=[r["pose"] for r in rows],
        parts=["follower", "cam"],
        limit_m=0.012,
        stiffness_N_m=5000.0,
    )
    result = replay(dict(stages=[stage]), exe.resolve(), assets, method)
    manifest = json.loads((BOUNDARY / "cam-builds.json").read_text())
    probes = json.loads((BOUNDARY / "probe-builds.json").read_text())
    key = "mesh_assets" if method == "mesh-obb" else "compiled_parts"
    if (
        result["assets"] != manifest[key]
        or result["executable_sha256"] != probes[method]["executable_sha256"]
    ):
        raise ValueError("Different baseline input or program")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("sample", "check", "mesh-obb", "cad-compiled"))
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--exe", type=Path)
    p.add_argument("--assets", type=Path)
    args = p.parse_args()
    if args.mode == "sample":
        result = trace_cases(args.input)
    else:
        trace = json.loads(args.input.read_text())
        if args.mode == "check":
            result = cam_cases(trace)
        else:
            if not args.exe or not args.assets:
                p.error("The baseline needs --exe and --assets")
            result = controls(trace, args.mode, args.exe, args.assets)
    args.output.write_text(
        json.dumps(result, default=str, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8"
    )
