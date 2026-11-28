"""Benchmark signed cap integrals against VOFTools 6 half-space clipping and a vectorized chord control."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import flint
from flint import arb
import numpy as np
import voftools

from cap_prism_slices import loops_xy
from cap_twist_integral import cap_form, cap_jump


def det(p, q):
    return p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]


def blocks(ring):
    # Exact signed fan decomposition of a polygon. Batch consecutive triangles with
    # monotone polar angle spanning less than pi to form a simple polygon within NV.
    centre = ring.mean(axis=0)
    offsets = ring - centre
    ends = np.roll(offsets, -1, axis=0)
    angles = np.arctan2(det(offsets, ends), (offsets * ends).sum(axis=1))
    i = 0
    while i < len(ring):
        if angles[i] == 0:
            i += 1
            continue
        j = i + 1
        angle = abs(angles[i])
        while j < len(ring) and j - i < 80 and angles[j] * angles[i] > 0 and angle + abs(angles[j]) < np.pi:
            angle += abs(angles[j])
            j += 1
        path = np.vstack([centre, ring[np.arange(i, j + 1) % len(ring)]])
        sign = 1 if angles[i] > 0 else -1
        yield (path if sign > 0 else path[::-1]), sign
        i = j


def linear_polygon(p, h):
    q = np.roll(p, -1, axis=0)
    area = det(p, q)
    return np.sum(area * (3 * h[0] + (p + q) @ h[1:])) / 6


def native(parts, h):
    value = 0.0
    axis = h[1:]
    for points, sign in parts:
        heights = h[0] + points @ axis
        full = linear_polygon(points, h)
        if heights.min() >= 0:
            value += sign * full
        elif heights.max() <= 0:
            value -= sign * full
        else:
            n = len(points)
            vertices = np.zeros((200, 2), dtype=float, order="F")
            vertices[:n] = points
            ids = np.zeros(200, dtype=np.int32)
            ids[:n] = np.arange(1, n + 1)
            npnt, nvert = np.array(n, dtype="i"), np.array(n, dtype="i")
            scale = np.linalg.norm(axis)
            voftools.voftools_mod.inte2d(h[0] / scale, ids, npnt, nvert, vertices, *(axis / scale))
            inside = vertices[ids[: int(nvert)] - 1]
            positive = linear_polygon(inside, h) if len(inside) >= 3 else 0.0
            value += sign * (2 * positive - full)
    return value


def vectorized(polygons, h):
    total = 0.0
    for p in polygons:
        # Exact integral on each signed affine fan triangle. Only the vertex of minority sign
        # needs clipping; its similar triangle gives the cubic correction.
        centre = p.mean(axis=0)
        q = np.roll(p, -1, axis=0)
        areas = det(p - centre, q - centre) / 2
        hp = h[0] + p @ h[1:]
        hc = h[0] + centre @ h[1:]
        ordered = np.sort(np.stack([np.full(len(p), hc), hp, np.roll(hp, -1)], axis=1), axis=1)
        lo, mid, hi = ordered.T
        sums = lo + mid + hi
        avg = np.where(mid >= 0, sums, -sums)
        mask = (lo < 0) & (mid >= 0)
        avg[mask] += 2 * (-lo[mask]) ** 3 / ((mid[mask] - lo[mask]) * (hi[mask] - lo[mask]))
        mask = (hi > 0) & (mid < 0)
        avg[mask] += 2 * hi[mask] ** 3 / ((hi[mask] - lo[mask]) * (hi[mask] - mid[mask]))
        total += np.sum(areas * avg) / 3
    return total


def run(reference):
    pivot = reference["pivot"]
    # Each family includes a shifted sign cut, a skew axis, and a uniform axial motion.
    motions = [
        (reference["translation"], reference["omega"]),
        ([0, 0, 0.23], [0.6, 0.8, 0]),
        ([0, 0, -0.1], [-0.8, 0.6, 0]),
        ([0, 0, 1], [0, 0, 0]),
    ]
    rows = []
    for cap_id, cap in enumerate(reference["caps"]):
        for v, w in motions:
            form = cap_form(cap, pivot, v, w)
            h = np.array([float(arb(x)) for x in form[2:]])
            times = []
            for r in range(6):
                start = perf_counter_ns()
                value, _ = cap_jump(cap, pivot, v, w)
                if r:
                    times.append(perf_counter_ns() - start)
            goal = float(value)
            comparisons = []
            for n in (1, 4, 16, 64, 256, 1024, 4096):
                start = perf_counter_ns()
                poly = [loop - np.array(pivot)[list(form[:2])] for loop in loops_xy(cap, n, form[:2])]
                decode_ns = perf_counter_ns() - start
                start = perf_counter_ns()
                parts = [part for loop in poly for part in blocks(loop)]
                pack_ns = perf_counter_ns() - start
                elapsed = {"native": [], "vector": []}
                for trial in range(6):
                    for method in ("native", "vector") if trial % 2 else ("vector", "native"):
                        start = perf_counter_ns()
                        if method == "native":
                            compiled = native(parts, h)
                        else:
                            vec = vectorized(poly, h)
                        if trial:
                            elapsed[method].append(perf_counter_ns() - start)
                if abs(compiled - vec) > max(1e-8, 1e-10 * abs(goal)):
                    raise ArithmeticError(f"Polygon controls disagree: {compiled} {vec} target {goal}")
                error = abs(compiled - goal)
                extrapolated = (16 * compiled - comparisons[-1]["native"]) / 15 if comparisons else None
                comparisons.append(
                    dict(
                        subdivisions=n,
                        vertices=sum(map(len, poly)),
                        native=compiled,
                        vector=vec,
                        error=error,
                        curve_sampling_ns=decode_ns,
                        fan_setup_ns=pack_ns,
                        richardson=extrapolated,
                        richardson_error=None if extrapolated is None else abs(extrapolated - goal),
                        query_medians_ns={m: median(t) for m, t in elapsed.items()},
                    )
                )
                if error <= 1e-8:
                    break
            rows.append(
                dict(
                    cap=cap_id,
                    velocity=v,
                    omega=w,
                    reference=goal,
                    certified_radius=float(value.rad().upper()),
                    cad_median_ns=median(times),
                    levels=comparisons,
                )
            )
    return dict(
        case=reference["case"], voftools="6.0", numpy=np.__version__, target_abs_error=1e-8, rows=rows
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    flint.ctx.prec = 192
    args.output.write_text(
        json.dumps(run(json.loads(args.reference.read_bytes())), indent=1, allow_nan=False) + "\n",
        encoding="utf8",
    )
