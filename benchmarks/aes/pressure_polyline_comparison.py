"""Compare Feng's published polygon formulas with the rational CAD boundary integral."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from math import comb
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import flint
import numpy as np
from flint import arb

from conic_pressure_moments import evaluate_hermite
from paper_quadrature_comparison import FIXTURES, TOLERANCES, exact


def polygon_terms(p, q):
    """Feng (2021), Eqs. 64, 67, and 70, with the fan apex at the moment origin."""
    half_cross = np.cross(p, q) / 2
    area = half_cross.sum(axis=0)
    fan = np.cross((p + q) / 3, half_cross).sum(axis=0)
    delta = q - p
    scalar = np.einsum("ij,ij->i", p, q) + np.einsum("ij,ij->i", delta, delta) / 3
    printed_line = -(scalar @ delta) / 3
    return area, fan, printed_line


def disk_deficit(r2, n):
    return r2 * (arb.pi() - n * (2 * arb.pi() / n).sin() / 2)


def disk_controls(pixels):
    rows = []
    budget = arb(TOLERANCES[2]) / 2
    for case in pixels["cases"]:
        r2 = arb(exact(Fraction(case["radius_squared_mm2"])))
        lo, hi = 2, 4
        while disk_deficit(r2, hi) > budget:
            hi *= 2
        while hi - lo > 1:
            mid = (lo + hi) // 2
            deficit = disk_deficit(r2, mid)
            if deficit > budget:
                lo = mid
            elif deficit <= budget:
                hi = mid
            else:
                raise ArithmeticError("Could not certify segment threshold")
        if not (disk_deficit(r2, lo) > budget and disk_deficit(r2, hi) <= budget):
            raise ArithmeticError("Could not certify the two sides of the segment threshold")
        # Ideal endpoints on the true circle with optimal angular spacing, independent of meshing.
        angle = np.arange(hi) * (2 * np.pi / hi)
        r = float(r2.sqrt())
        p = np.column_stack((3 + r * np.cos(angle), 1 + r * np.sin(angle), np.full(hi, -3)))
        a, m67, m70 = polygon_terms(p, np.roll(p, -1, axis=0))
        ideal = float(r2 * arb.pi())
        reference = np.array([ideal, -3 * ideal, 0.0])
        rows.append(
            dict(
                depth_mm=case["depth_mm"],
                minimum_inscribed_segments=hi,
                deficit_at_minimum_mm2=str(disk_deficit(r2, hi)),
                deficit_at_one_fewer_mm2=str(disk_deficit(r2, lo)),
                eq64_area_mm2=float(a[2]),
                eq67_moment_mm3=m67.tolist(),
                eq70_moment_mm3=m70.tolist(),
                analytic_moment_mm3=reference.tolist(),
                cad_area_error_upper_mm2=case["cad_error_upper_mm2"],
            )
        )
    return rows


def polygon_skin(region, divisions):
    """Evaluate Eq. 64 and the accurate Eq. 67 on chord samples of the same supplied CAD arcs."""
    coefficients = Counter()
    for row in region["face_edges"]:
        for i in row:
            coefficients[abs(i)] += 1 if i > 0 else -1
    by_degree = {}
    for edge in region["edges"]:
        weight = coefficients[edge["id"]]
        if weight:
            for span in edge["spans"]:
                by_degree.setdefault(len(span) - 1, []).append((span, weight))
    total = np.zeros(6)
    for degree, entries in by_degree.items():
        t = np.linspace(0, 1, divisions + 1)
        basis = np.stack(
            [comb(degree, j) * t**j * (1 - t) ** (degree - j) for j in range(degree + 1)], axis=1
        )
        control = np.array([s for s, _ in entries])
        coeff = np.array([w for _, w in entries])
        weights = control[:, :, 3:]
        cart = control[:, :, :3] - region["center_mm"]
        points = (basis @ (cart * weights)) / (basis @ weights)
        p, q = points[:, :-1], points[:, 1:]
        areas = np.cross(p, q) / 2
        total[:3] += coeff @ areas.sum(axis=1)
        total[3:] += coeff @ np.cross((p + q) / 3, areas).sum(axis=1)
        # For open exported arcs the two antiderivatives differ by d(|x|²x)/6.
        # Use only the two arc endpoints to put Eq. 67 in the CAD output convention.
        start, end = points[:, 0], points[:, -1]
        total[3:] -= (
            coeff @ ((end**2).sum(axis=1)[:, None] * end - (start**2).sum(axis=1)[:, None] * start) / 6
        )
    return total


def gear_controls(rounds):
    rows = []
    target = np.array([float(arb(t)) for t in TOLERANCES])
    for file in sorted(FIXTURES.glob("stage*.json")):
        if file.stem.endswith("-reference"):
            continue
        for j, region in enumerate(json.loads(file.read_bytes())["regions"]):
            given, _ = evaluate_hermite(region, "hermite-grouped")
            ref = np.array([float(x) for x in given])
            # The nine archived tooth regions have polynomial curves and exact rational integrals.
            errors = {}
            chosen = None
            for power in range(15):
                n = 2**power
                val = polygon_skin(region, n)
                err = np.abs(val - ref)
                errors[n] = err.tolist()
                if np.all(err <= target):
                    chosen = n
                    break
            if chosen is None:
                raise ArithmeticError(f"No chord subdivision reached the target on {file.stem}/{j}")
            timings = {"polygon": [], "cad": []}
            for trial in range(rounds + 1):
                for method in ("cad", "polygon") if trial % 2 else ("polygon", "cad"):
                    start = perf_counter_ns()
                    if method == "cad":
                        evaluate_hermite(region, "hermite-grouped")
                    else:
                        polygon_skin(region, chosen)
                    elapsed = perf_counter_ns() - start
                    if trial:
                        timings[method].append(elapsed)
            rows.append(
                dict(
                    case=f"{file.stem}/{j}",
                    first_passing_power_of_two=chosen,
                    errors_by_subdivision=errors,
                    elapsed_ns=timings,
                    median_ns={k: median(v) for k, v in timings.items()},
                )
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pixel_reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    flint.ctx.prec = 192
    p = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    area, fan, line = polygon_terms(p, np.roll(p, -1, axis=0))
    if not (np.allclose(fan, [0.5, -0.5, 0]) and np.allclose(line, [1 / 3, -1 / 3, 0])):
        raise ArithmeticError("Published formula controls disagree with the square calculation")
    result = dict(
        source="Feng 2021, sections 4.2–4.4, equations 64, 67, 70",
        unit_square=dict(area=area.tolist(), eq67=fan.tolist(), eq70=line.tolist()),
        disks=disk_controls(json.loads(args.pixel_reference.read_bytes())),
        gears=gear_controls(7),
        numpy=np.__version__,
        rounds=7,
    )
    args.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n", encoding="utf8")
