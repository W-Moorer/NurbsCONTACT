"""Axis-normal pressure gradient on a spherical cap using the LDI pixel-area rule."""

import argparse
from fractions import Fraction as Q
import json
from math import isqrt, lcm
from pathlib import Path

import flint
from flint import arb

from boolean_moment_comparison import ROOT, ORIGIN, PAIRS, DEPTHS
from conic_pressure_moments import evaluate_hermite
from export_pressure_contours import solid
from paper_quadrature_comparison import exact, TOLERANCES
from pressure_section_chain import section_chain


def pixels(radius_squared, pitch, phase_x, phase_y):
    """Exact integer lattice/strict disk count, including an arbitrary fractional pixel phase."""
    # (i+x)^2+(j+y)^2 < r^2/pitch^2. Scale coordinates to avoid rounding a boundary hit.
    den = lcm(phase_x.denominator, phase_y.denominator)
    cx, cy = int(den * phase_x), int(den * phase_y)
    threshold = radius_squared * den**2 / pitch**2
    limit = (threshold.numerator - 1) // threshold.denominator
    radius = isqrt(limit)
    count = 0
    for j in range((-radius - cy + den - 1) // den, (radius - cy) // den + 1):
        dx = isqrt(limit - (den * j + cy) ** 2)
        first = (-dx - cx + den - 1) // den
        last = (dx - cx) // den
        count += max(0, last - first + 1)
    return count


def run():
    flint.ctx.prec = 192
    paths = [ROOT / "results" / (part + ".step") for part in PAIRS["ball-plate"]]
    cases = []
    for depth in ("0.00015", *DEPTHS):
        h = Q(depth)
        rad2 = h * (110 - h)
        ideal = arb.pi() * arb(exact(rad2))
        a = solid(paths[0], [0] * 7)
        b = solid(paths[1], [0.002, 0.003, float((55 - h) / 1000), 0, 0, 1, 0])
        reg = section_chain(a, b, ORIGIN)
        values, _ = evaluate_hermite(reg, "hermite-grouped")
        candidate = values[2] / 2
        candidate_error = float(abs(candidate - ideal).upper())
        if candidate_error > float(arb(TOLERANCES[2])) / 2:
            raise ArithmeticError("CAD gradient missed the one-owner comparison budget")
        rows = []
        for n in (64, 128, 256, 512, 1024, 2048, 4096):
            pitch = Q(70, n)
            area = arb(exact(pitch**2))
            hits = [pixels(rad2, pitch, Q(x, 8), Q(y, 8)) for x in range(8) for y in range(8)]
            errs = [float(abs(k * area - ideal).upper()) for k in hits]
            # All possible outputs are integer multiples of a. Floor or ceil is nearest.
            ratio = ideal / area
            lower = int(ratio.floor().unique_fmpz())
            minimum = min(abs(ideal - k * area).lower().fmpq() for k in (lower, lower + 1))
            rows.append(
                dict(
                    pixels_per_70mm=n,
                    pitch_mm=str(pitch),
                    hits=hits,
                    missed_phases=hits.count(0),
                    max_abs_error_mm2=max(errs),
                    min_abs_error_mm2=min(errs),
                    phase_independent_error_lower_mm2=str(minimum),
                )
            )
        cases.append(
            dict(
                depth_mm=depth,
                cad_spans=sum(len(edge["spans"]) for edge in reg["edges"]),
                radius_squared_mm2=str(rad2),
                ideal_gradient_mm2=float(ideal),
                bounded_cad=[str(candidate.lower().fmpq()), str(candidate.upper().fmpq())],
                cad_error_upper_mm2=candidate_error,
                resolutions=rows,
            )
        )
    return dict(
        source="Allard et al. SIGGRAPH 2010, Eq. (11) and Sec. 3.2, unit translation of a planar owner.",
        roi_width_mm=70,
        phase_axis=[str(Q(i, 8)) for i in range(8)],
        phases="x-major grid offset relative to the exact circular contact centre",
        absolute_budget_mm2=str(TOLERANCES[2] / 2),
        cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=1, allow_nan=False) + "\n", encoding="utf8")
