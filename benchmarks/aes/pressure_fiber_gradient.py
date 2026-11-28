"""Reproduce the isotropic fiber estimate of the moving plane gradient, in a tight sampling box."""

import argparse
import json
from math import pi
from pathlib import Path

import numpy as np


def run(reference):
    budgets = (1024, 16384, 100000, 800000)
    repeats = {n: [] for n in budgets}
    for seed in range(32):
        rng = np.random.default_rng(seed)
        weights = 0.0
        hits = 0
        drawn = 0
        for budget in budgets:
            while drawn < budget:
                n = min(32768, budget - drawn)
                samples = rng.random((n, 5))
                x, y = (samples[:, :2] * 4 - 2).T
                z = samples[:, 2] * 2 - 1
                dz = 2 * samples[:, 3] - 1
                phi = 2 * pi * samples[:, 4]
                # Units are the disk radius, which also sets the fiber length.
                # A crossing of the plane contributes only inside the true disk.
                t = np.divide(-z, dz, out=np.full(n, np.inf), where=dz != 0)
                active = (t >= 0) & (t <= 1)
                projected = np.sqrt(1 - dz[active] ** 2) * t[active]
                u = x[active] + projected * np.cos(phi[active])
                v = y[active] + projected * np.sin(phi[active])
                inclinations = np.abs(dz[active][u * u + v * v < 1])
                hits += len(inclinations)
                weights += np.sum(1 / inclinations)
                drawn += n
            estimated = 32 * weights / budget
            repeats[budget].append(
                dict(
                    seed=seed,
                    hits=hits,
                    estimated_area_in_radius_units=estimated,
                    relative_error=abs(estimated / pi - 1),
                )
            )
    cases = []
    for case in reference["cases"]:
        area = case["ideal_gradient_mm2"]
        for n, rows in repeats.items():
            absolute = np.array([r["relative_error"] * area for r in rows])
            cases.append(
                dict(
                    depth_mm=case["depth_mm"],
                    fibers=n,
                    exact_area_mm2=area,
                    median_relative_error=float(np.median(absolute) / area),
                    one_percent_passes=int(np.count_nonzero(absolute <= 0.01 * area)),
                    absolute_budget_passes=int(np.count_nonzero(absolute <= 5e-8)),
                    cad_error_upper_mm2=case["cad_error_upper_mm2"],
                )
            )
    return dict(
        source="Wang, Xu & Xue (2026), Eq. 22, Appendices A and B.",
        target="Derivative with respect to a rigid normal translation of the plane.",
        scaled_box=[[-2, 2], [-2, 2], [-1, 1]],
        scaled_fiber_length=1,
        seeds="PCG64 0..31; each larger budget extends its seed's stream. "
        "The four geometrically similar disks share dimensionless samples.",
        numpy=np.__version__,
        repeats=repeats,
        cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pixel_reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = run(json.loads(args.pixel_reference.read_bytes()))
    args.output.write_text(json.dumps(results, indent=1, allow_nan=False) + "\n", encoding="utf8")
