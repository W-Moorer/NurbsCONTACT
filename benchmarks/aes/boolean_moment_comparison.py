"""Matched certified moment tests on Boolean intersections of archived STEP solids."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

import OCP
import flint
from flint import arb

from conic_pressure_moments import evaluate_hermite
from export_pressure_contours import extract, solid
from paper_quadrature_comparison import ROOT, TOLERANCES, boundary_forms, evaluate, exact


METHODS = (
    "arb-per-span",
    "canonical-grouped",
    "hermite-plain",
    "hermite-cached",
    "hermite-grouped",
    "hermite-canonical-cached",
    "hermite-canonical-grouped",
)
ORIGIN = (-1, 2, 3)
DEPTHS = ("0.006", "0.035", "0.110")
RACE_DIRECTIONS = ((1, 0, 0, 1), (3, 4, 0, 5), (-5, 12, 0, 13))
BALL_DIRECTIONS = ((3, 0, 4, 5), (0, 5, 12, 13), (2, 3, 6, 7))
PAIRS = {
    "ball-plate": ("contact_validation/insertion/models/receiver", "hht/models/ball"),
    "ball-ball": ("hht/models/ball", "contact_validation/models/steel-ball"),
    "inner-race": ("gears/bearing/models/inner", "gears/bearing/models/roller"),
    "outer-race": ("gears/bearing/models/outer", "gears/bearing/models/roller"),
}


def geometry(family, index):
    """Nominal geometry in mm and independent ideal surface-integral solution."""
    h = Fraction(DEPTHS[index])
    centre = [Fraction(0)] * 3
    if family == "ball-plate":
        e = [0, 0, 1]
        centre = [Fraction(2 + index), Fraction(3 - index), 0]
        moving = [*centre[:2], 55 - h]
        area = 2 * arb.pi() * arb(exact(h * (110 - h)))
    else:
        directions = BALL_DIRECTIONS if family == "ball-ball" else RACE_DIRECTIONS
        *xyz, scale = directions[index]
        e = [Fraction(v, scale) for v in xyz]
        if family == "ball-ball":
            distance = 90 - h
            chord = (distance**2 + 55**2 - 35**2) / (2 * distance)
            area = 2 * arb.pi() * arb(exact(55**2 - chord**2))
        else:
            inner = family == "inner-race"
            radius = Fraction("27.965" if inner else "36.035")
            distance = radius + 4 - h if inner else radius - 4 + h
            cosine = (radius**2 + distance**2 - 4**2) / (2 * radius * distance)
            area = (1 if inner else -1) * 4 * 15 * arb(exact(radius)) * arb(exact(1 - cosine**2)).sqrt()
        moving = [distance * x for x in e]
    vec = [arb(exact(v)) * area for v in e]
    arm = [arb(exact(v - o)) for v, o in zip(centre, ORIGIN)]
    mom = [arm[(j + 1) % 3] * vec[(j + 2) % 3] - arm[(j + 2) % 3] * vec[(j + 1) % 3] for j in range(3)]
    return [float(x / 1000) for x in moving] + [0, 0, 1, 0], vec + mom


def make_region(paths, moving):
    a = solid(paths[0], [0] * 7)
    b = solid(paths[1], moving)
    start = perf_counter_ns()
    regions = extract(a, b)
    elapsed = perf_counter_ns() - start
    if len(regions) != 1:
        raise ValueError(f"Expected one positive-volume overlap, got {len(regions)}")
    region = regions[0]
    region["center_mm"] = ORIGIN
    return region, elapsed


def run(rounds):
    flint.ctx.prec = 192
    rows = []
    for family, parts in PAIRS.items():
        paths = [ROOT / "results" / (p + ".step") for p in parts]
        for index, depth in enumerate(DEPTHS):
            moving, ideal = geometry(family, index)
            region, export_time = make_region(paths, moving)
            spans = list(boundary_forms(region, False))
            weights = Counter(tuple(w.coeffs()) for w, _ in spans)
            cases = {m: {"elapsed_ns": []} for m in METHODS}
            ref = None
            for trial in range(rounds + 1):
                shift = trial % len(METHODS)
                for method in METHODS[shift:] + METHODS[:shift]:
                    start = perf_counter_ns()
                    if method.startswith("hermite"):
                        values, work = evaluate_hermite(region, method)
                    else:
                        values, calls, poly, _ = evaluate(region, method)
                        work = dict(arb_calls=calls, polynomial_primitives=poly)
                    elapsed = perf_counter_ns() - start
                    if any(
                        not z.is_finite() or z.rad().upper().fmpq() > t for z, t in zip(values, TOLERANCES)
                    ):
                        raise ArithmeticError(f"Output accuracy failure {family}/{depth}/{method}")
                    if ref is None:
                        ref = values
                    if any(not z.overlaps(r) for z, r in zip(values, ref)):
                        raise ArithmeticError(f"Incompatible enclosures {family}/{depth}/{method}")
                    stats = cases[method]
                    if trial:
                        stats["elapsed_ns"].append(elapsed)
                    stats.update(
                        work=work, bounds=[[str(v.lower().fmpq()), str(v.upper().fmpq())] for v in values]
                    )
            for stats in cases.values():
                stats["median_ns"] = median(stats["elapsed_ns"])
            # Compare the stored binary CAD curves to the independent ideal primitives.
            # Use tight Hermite enclosures to keep geometry and integration errors separate.
            tight, _ = evaluate_hermite(region, "hermite-cached")
            diff = [float(abs(v - r).upper()) for v, r in zip(tight, ideal)]
            highest = max((len(w) - 1 for w, _ in spans), default=0)
            rows.append(
                dict(
                    case=f"{family}/{depth}",
                    depth_mm=depth,
                    second_body_pose=moving,
                    region_sha256=sha256(json.dumps(region, sort_keys=True).encode()).hexdigest(),
                    boolean_and_export_ns=export_time,
                    volume_mm3=region["volume_mm3"],
                    spans=len(spans),
                    nonconstant=sum(len(w) > 1 for w, _ in spans),
                    distinct_weights=len(weights),
                    max_weight_degree=highest,
                    ideal_values=[float(x) for x in ideal],
                    ideal_abs_error_upper=diff,
                    methods=cases,
                )
            )
    return dict(
        rounds=rounds,
        origin_mm=ORIGIN,
        tolerance_radii=[str(t) for t in TOLERANCES],
        source_sha256={
            p: sha256((ROOT / "results" / (p + ".step")).read_bytes()).hexdigest()
            for parts in PAIRS.values()
            for p in parts
        },
        flint=flint.__FLINT_VERSION__,
        python_flint=flint.__version__,
        ocp=OCP.__version__,
        python=platform.python_version(),
        processor=platform.processor(),
        precision_bits=flint.ctx.prec,
        cases=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=len(METHODS))
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Expected at least one timed repeat")
    args.output.write_text(json.dumps(run(args.rounds), indent=1, allow_nan=False) + "\n", encoding="utf8")
