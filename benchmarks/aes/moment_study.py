"""Replay paired fixed-order native queries and verify a direct rational-triangle control."""

import argparse
import hashlib
import json
import platform
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


def box(path, half):
    """Create an analytical six-plane test solid in the native part stream format."""
    table, charts = bytearray(), bytearray()
    for axis in range(3):
        for sign in (-1, 1):
            u, v = (axis + 1) % 3, (axis + 2) % 3
            origin, x, y = np.zeros((3, 3))
            lo, hi = -np.array(half), np.array(half)
            origin[axis] = lo[axis] = hi[axis] = sign * half[axis]
            x[u], y[v] = 1, sign
            domain = (-half[u], half[u], -half[v], half[v])
            table += struct.pack("<11diI", *domain, *lo, *hi, 1e-7, 1, 1)
            charts += struct.pack("<II4dI", 2 * axis + 1 + int(sign > 0), 0, *domain, 0)
            charts += np.repeat([origin, x, y], 2, axis=1).astype("<f8").tobytes()
    path.write_bytes(b"NCDPART1" + struct.pack("<I", 6) + table + struct.pack("<III", 1, 0, 6) + charts)


def box_reference(tilt, stiffness):
    """Clip each contributing plane against the other convex box and integrate degree two exactly."""
    c, s = np.cos(tilt), np.sin(tilt)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    bodies = [
        (np.zeros(3), np.eye(3), np.ones(3)),
        (np.array([0.08, -0.07, 1.9]), rotation, np.array([1.4, 1.4, 1.0])),
    ]
    A, Q, C = np.zeros((3, 3))
    V = 0.0
    for side in (0, 1):
        o, R, half = bodies[side]
        other_o, other_R, other_half = bodies[1 - side]
        sign = 1 - 2 * side
        n = sign * R[:, 2]
        other_n = -sign * other_R[:, 2]

        def column(uv):
            p = o + R @ [*uv, sign * half[2]]
            depth = np.dot(other_o + other_n * other_half[2] - p, other_n) / np.dot(-n, other_n)
            end = p - n * depth
            # The original point lies in the target. The other endpoint lies
            # inside the target face. Convexity then proves first-exit ownership.
            p_local = other_R.T @ (p - other_o)
            end_uv = (other_R.T @ (end - other_o))[:2]
            margins = np.r_[
                other_half - p_local,
                other_half + p_local,
                other_half[:2] - end_uv,
                other_half[:2] + end_uv,
                depth,
                0.36 - depth,
            ]
            return p, depth, margins

        poly = [half[:2] * corner for corner in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
        for k in range(12):
            clipped = []
            for first, last in zip(poly, poly[1:] + poly[:1]):
                f, g = column(first)[2][k], column(last)[2][k]
                if f >= 0:
                    clipped.append(first)
                if (f >= 0) != (g >= 0):
                    clipped.append(first + (last - first) * (f / (f - g)))
            poly = clipped
        for i in range(1, len(poly) - 1):
            triangle = np.array([poly[0], poly[i], poly[i + 1]])
            sides = triangle[1:] - triangle[0]
            area = abs(np.linalg.det(sides)) / 2
            for j in range(3):
                uv = triangle.sum(axis=0) / 6 + triangle[j] / 2
                p, d, _ = column(uv)
                area_vector = sign * n * area / 3
                A += area_vector
                Q += np.cross(p, area_vector)
                V += d * area / 3
                C += (p - n * d / 2) * d * area / 3
    normal = A / np.linalg.norm(A)
    centroid = C / V
    chord = 0.0
    for side, (o, R, half) in enumerate(bodies):
        p, ray = R.T @ (centroid - o), R.T @ (normal * (1 - 2 * side))
        assert np.all(np.abs(p) < half)
        chord += min((np.sign(d) * h - x) / d for x, h, d in zip(p, half, ray) if abs(d) > 1e-14)
    load = 0.001 * stiffness * chord
    return normal * load, 0.001 * load * Q / np.linalg.norm(A)


def replay(exe, parts, poses, reach, stiffness, repeats, reference=None):
    pose_input = "".join(" ".join(map(str, p)) + "\n" for p in poses)
    result = {
        "parts_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in parts],
        "poses": len(poses),
        "stiffness_N_m": stiffness,
        "maximum_depth_m": reach,
        "runs": [],
    }
    for repeat in range(repeats):
        modes = ["fixed96", "fixed96-moments"]
        rows = {}
        run = {}
        for mode in modes[:: 1 if repeat % 2 == 0 else -1]:
            args = [
                str(exe),
                *map(str, parts),
                str(reach),
                "--trim-boundary",
                mode,
                str(stiffness),
                "1",
                ".01",
                ".0001",
            ]
            start = perf_counter()
            output = subprocess.run(args, text=True, input=pose_input, capture_output=True, check=True)
            wall = perf_counter() - start
            records = [json.loads(line) for line in output.stdout.splitlines()]
            assert len(records) == len(poses) and all(r["resolved"] for r in records)
            rows[mode] = records
            run[mode] = dict(
                process_wall_s=wall,
                prepare_s=records[0]["prepare_s"],
                **{
                    k: sum(r[k] for r in records)
                    for k in ["query_s", "area_s", "quadrature_columns", "moment_cells", "moment_columns_saved"]
                },
            )
            if reference:
                errors = []
                for r, (f, m) in zip(records, reference):
                    [region] = np.array(r["regions"])
                    load = stiffness * region[9]
                    force = load * region[3:6]
                    moment = np.cross(region[:3], force) + load * region[6:9]
                    errors.append((np.linalg.norm(force - f), np.linalg.norm(moment - m)))
                run[mode]["max_force_error_vs_polygon_N"], run[mode]["max_moment_error_vs_polygon_Nm"] = np.max(
                    errors, axis=0
                ).tolist()
        force_error = moment_error = centroid_error = 0.0
        counts = []
        for a, b in zip(rows["fixed96"], rows["fixed96-moments"]):
            assert a["group_faces"] == b["group_faces"]
            counts.append(len(a["regions"]))
            for left, right in zip(a["regions"], b["regions"]):
                left, right = np.array(left), np.array(right)

                def wrench(r, origin):
                    load = stiffness * r[9] / len(a["regions"])
                    force = r[3:6] * load
                    return force, np.cross(r[:3] - origin, force) + load * r[6:9]

                for origin in [np.array(poses[len(counts) - 1][:3]), np.array(poses[len(counts) - 1][7:10])]:
                    f, m = wrench(left, origin)
                    g, n = wrench(right, origin)
                    force_error = max(force_error, float(np.linalg.norm(f - g)))
                    moment_error = max(moment_error, float(np.linalg.norm(m - n)))
                centroid_error = max(centroid_error, float(np.linalg.norm(left[:3] - right[:3])))
        run.update(
            max_region_force_difference_N=force_error,
            max_region_moment_difference_Nm=moment_error,
            max_centroid_difference_m=centroid_error,
            region_counts=counts,
        )
        result["runs"].append(run)
    return result


def surface(u, v, r, slope):
    """Homogeneous rational arc times linear height; affine triangle restriction is degree three."""
    h = np.pi / 6
    c, s = np.cos(h), np.sin(h)
    # End poles at (+/- h), middle pole at the two tangents' intersection,
    # with weight cos(h). XY entries below are homogeneous numerators.
    poles = np.array([[c, -s, 1.0], [1.0, 0.0, c], [c, s, 1.0]])
    t = u[:, None]
    raw = (1 - t) ** 2 * poles[0] + 2 * t * (1 - t) * poles[1] + t**2 * poles[2]
    deriv = 2 * (1 - t) * (poles[1] - poles[0]) + 2 * t * (poles[2] - poles[1])
    radial = raw[:, :2] / raw[:, 2:]
    tangent = (deriv[:, :2] - radial * deriv[:, 2:]) / raw[:, 2:]
    z = 10 * v
    radius = r + slope * z
    p = np.column_stack([radial * radius[:, None], z])
    du = np.column_stack([tangent * radius[:, None], np.zeros_like(z)])
    dv = np.column_stack([10 * slope * radial, np.full_like(z, 10.0)])
    return p, du, dv


def triangle_control(order=12):
    t, w = np.polynomial.legendre.leggauss(order)
    t, w = (t + 1) / 2, w / 2
    a, b = np.meshgrid(t, t, indexing="ij")
    a, b = a.ravel(), b.ravel()
    weights = np.outer(w, w).ravel() * (1 - a)
    total = np.zeros(10)
    contraction = np.zeros(10)
    roots, worst_residual = 0, 0.0
    for sign in (1, -1):
        # Two affine triangular restrictions cover the chart; Duffy coordinates
        # only supply a quadrature rule on each reference triangle.
        u, v = a, b * (1 - a)
        if sign < 0:
            u, v = 1 - u, 1 - v
        p, du, dv = surface(u, v, 50.0, 0.0)
        area_vec = np.cross(du, dv)
        metric = np.linalg.norm(area_vec, axis=1)
        normal = area_vec / metric[:, None]
        area = weights * metric
        # Direct local ray/surface intersections with independent chart guesses.
        uv = np.full((len(a), 2), (1 / 3 if sign > 0 else 2 / 3))
        depth = np.zeros(len(a))
        for _ in range(12):
            q, qu, qv = surface(*uv.T, 49.995, -0.0005)
            res = q - p + normal * depth[:, None]
            err = float(np.linalg.norm(res, axis=1).max())
            if err < 2e-13:
                break
            step = np.linalg.solve(np.stack([qu, qv, normal], axis=2), res[:, :, None])[:, :, 0]
            uv -= step[:, :2]
            depth -= step[:, 2]
        assert (
            err < 2e-13
            and np.all(uv >= 0)
            and np.all(uv <= 1)
            and np.all(sign * (1 - uv.sum(axis=1)) >= -1e-12)
        )
        worst_residual = max(worst_residual, err)
        roots += len(depth)
        A = (normal * area[:, None]).sum(axis=0)
        Q = (np.cross(p, normal) * area[:, None]).sum(axis=0)

        def integrate(values):
            return area @ values

        C = integrate((p - normal * depth[:, None] / 2) * depth[:, None])
        total += np.r_[A, Q, integrate(depth), C]
        # Give the triangle the same precomputation. The following arrays
        # depend only on source geometry. Online inputs are intercept and slope.
        z = p[:, 2]
        I = np.array([integrate(z**k) for k in range(2)])
        X = np.array([integrate(p * z[:, None] ** k) for k in range(2)])
        N = np.array([integrate(normal * z[:, None] ** k) for k in range(3)])
        coeff = np.array([0.005, 0.0005])
        cached_C = coeff @ X - 0.5 * (np.convolve(coeff, coeff) @ N)
        contraction += np.r_[A, Q, coeff @ I, cached_C]
    analytical = [500.0, 0, 0, 0, 2500.0, 0, 1.25 * np.pi, 187.48541666666667, 0, 125 * np.pi / 18]
    np.testing.assert_allclose(total, analytical, rtol=0, atol=2e-9)
    np.testing.assert_allclose(contraction, total, rtol=0, atol=2e-9)
    return dict(
        native_units="mm",
        gauss_order=order,
        curved_triangles=2,
        direct_roots=roots,
        affine_contraction_roots=0,
        max_root_residual_mm=worst_residual,
        analytic=analytical,
        direct=total.tolist(),
        contraction=contraction.tolist(),
        fields=["A_xyz", "Q_xyz", "V", "C_xyz"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reducer-parts", type=Path)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    study = {"platform": platform.platform(), "triangle_sector": triangle_control()}
    with TemporaryDirectory() as work:
        parts = [Path(work) / name for name in ("small.ncpart", "large.ncpart")]
        box(parts[0], [1.0, 1.0, 1.0])
        box(parts[1], [1.4, 1.4, 1.0])
        tilts = [0.0, 0.015, -0.03, 0.035, -0.025, 0.0] * 2
        poses = [[0, 0, 0, 0, 0, 1, 0, 0.00008, -0.00007, 0.0019, 0, 1, 0, tilt] for tilt in tilts]
        reference = [box_reference(tilt, 1e7) for tilt in tilts]
        np.testing.assert_allclose(reference[0][0], [0, 0, 1000], atol=1e-8)
        study["boxes"] = replay(args.runner, parts, poses, 0.00018, 1e7, args.repeats, reference)
    if args.reducer_parts:
        source = Path(
            "results/aes/contact-research/industrial-cases/reducer-curved/direct-rays/independent/poses.json"
        )
        study["reducer_pose_file"] = str(source.as_posix())
        for stage in json.loads(source.read_text())["stages"]:
            parts = [args.reducer_parts / (name + ".ncpart") for name in stage["parts"]]
            study[f"stage_{stage['stage']}"] = replay(
                args.runner, parts, stage["poses"], stage["limit_m"], stage["stiffness_N_m"], 2
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(study, indent=2) + "\n")
