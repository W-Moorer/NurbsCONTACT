"""Attainable range of a scalar load component for independent unilateral springs."""

import argparse
import json
import platform
from dataclasses import dataclass
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns

import numpy as np
import scipy
from scipy.optimize import linprog


@dataclass(frozen=True)
class Patch:
    arm: Q
    kmin: Q
    kmax: Q
    gmin: Q
    gmax: Q

    def __post_init__(self):
        if not 0 < self.kmin <= self.kmax or self.gmin > self.gmax:
            raise ValueError("Expected positive stiffnesses and ordered intervals")

    def force(self, approach):
        return (self.kmin * max(0, approach - self.gmax), self.kmax * max(0, approach - self.gmin))


def equilibrium(springs, load):
    """Invert a continuous sum of unilateral spring forces at a positive load."""
    if not springs or load <= 0:
        raise ValueError("Expected springs and positive total load")
    stiffness = offset = 0
    for gap, k in sorted(springs):
        if stiffness and gap * stiffness - offset >= load:
            break
        stiffness += k
        offset += k * gap
    return Q(load + offset, stiffness)


def extremum(patches, load, maximize):
    ordered = sorted(range(len(patches)), key=lambda i: patches[i].arm, reverse=maximize)
    upper = [(p.gmin, p.kmax) for p in patches]
    lower = [(p.gmax, p.kmin) for p in patches]
    first, last = equilibrium(upper, load), equilibrium(lower, load)
    candidates = {first, last}
    candidates.update(g for p in patches for g in (p.gmin, p.gmax) if first < g < last)
    mixture = lower.copy()
    for i in ordered[:-1]:
        mixture[i] = upper[i]
        candidates.add(equilibrium(mixture, load))

    best = None
    for approach in sorted(candidates):
        bounds = [p.force(approach) for p in patches]
        forces = [lo for lo, _ in bounds]
        rest = load - sum(forces)
        for i in ordered:
            take = min(rest, bounds[i][1] - forces[i])
            forces[i] += take
            rest -= take
        if rest:
            raise ArithmeticError("Candidate outside feasible approaches")
        output = sum(p.arm * f for p, f in zip(patches, forces))
        if best is None or (output > best[0] if maximize else output < best[0]):
            best = (output, approach, forces)
    output, approach, forces = best
    witness = []
    for p, f in zip(patches, forces):
        if f:
            depth = max(approach - p.gmax, Q(f, p.kmax))
            stiffness, gap = Q(f, depth), approach - depth
        else:
            stiffness, gap = p.kmin, p.gmax
        if not (p.kmin <= stiffness <= p.kmax and p.gmin <= gap <= p.gmax):
            raise ArithmeticError("Infeasible endpoint witness")
        if stiffness * max(0, approach - gap) != f:
            raise ArithmeticError("Endpoint witness does not reproduce load")
        witness.append((gap, stiffness))
    if equilibrium(witness, load) != approach:
        raise ArithmeticError("Endpoint witness violates equilibrium")
    return dict(
        value=output,
        approach=approach,
        forces=forces,
        gap_stiffness=witness,
        approaches_evaluated=len(candidates),
    )


def lp_bounds(patches, load):
    """Independent floating-point LP on each gap cell, using HiGHS dual simplex."""
    n = len(patches)
    if len({p.arm for p in patches}) == 1:
        total = float(load * patches[0].arm)
        return [total, total]
    # A loose upper limit makes this reference independent of equilibrium().
    top = min(p.gmax + Q(load, p.kmin) for p in patches)
    cuts = sorted({top, *(g for p in patches for g in (p.gmin, p.gmax) if g < top)})
    target = np.array([float(p.arm) for p in patches] + [0.0])
    lo, hi = float("inf"), -float("inf")
    for left, right in zip(cuts, cuts[1:]):
        if sum(p.force(right)[1] for p in patches) < load or sum(p.force(left)[0] for p in patches) > load:
            continue
        mid = (left + right) / 2
        rows, rhs = [], []
        for i, p in enumerate(patches):
            # On an open cell, each bound is either zero or a fixed affine function.
            l = p.kmin if mid >= p.gmax else 0
            u = p.kmax if mid >= p.gmin else 0
            row = np.zeros(n + 1)
            row[i], row[-1] = -1, float(l)
            rows.append(row)
            rhs.append(float(l * p.gmax))
            row = np.zeros(n + 1)
            row[i], row[-1] = 1, -float(u)
            rows.append(row)
            rhs.append(-float(u * p.gmin))
        options = dict(
            A_ub=rows,
            b_ub=rhs,
            A_eq=[[1] * n + [0]],
            b_eq=[float(load)],
            bounds=[(0, None)] * n + [(float(left), float(right))],
            method="highs-ds",
        )
        minimum = linprog(target, **options)
        if minimum.status == 2:
            continue
        maximum = linprog(-target, **options)
        if not minimum.success or not maximum.success:
            raise ArithmeticError(f"HiGHS failed: {minimum.message}, {maximum.message}")
        lo, hi = min(lo, minimum.fun), max(hi, -maximum.fun)
    if not np.isfinite([lo, hi]).all():
        raise ArithmeticError("HiGHS found no feasible cells")
    return [lo, hi]


ROOT = Path(__file__).resolve().parents[2]
STEP = ROOT / "results/aes/contact-research/shared-load/step-regions.json"
POSES = ROOT / "results/aes/cpu-bezier/boundary/poses.json"


def step_cases(spatial=False):
    stages = {r["stage"]: r for r in json.loads(POSES.read_bytes())["stages"]}
    for row in json.loads(STEP.read_bytes()):
        stage = stages[row["stage"]]
        pose = stage["poses"][stage["steps"].index(row["step"])]
        values = np.array(row["patches"])
        moment = np.cross(values[:, :3] - pose[7:10], values[:, 3:6]) + values[:, 6:9]
        gaps = [Q(round(float(values[:, -1].max() - d) * 1e8), 100) for d in values[:, -1]]
        projections = [("", moment @ pose[10:13], 1000)]
        if spatial:
            projections = [("/F" + axis, values[:, 3 + i], 10**6) for i, axis in enumerate("xyz")]
            projections += [("/M" + axis, moment[:, i], 1000) for i, axis in enumerate("xyz")]
        for label, coeff, divisor in projections:
            # Forces in N and moments in N mm, relative gaps in micrometres.
            arms = [Q(round(x * 1e6), divisor) for x in coeff]
            yield f"stage{row['stage']}-{row['step']}{label}", [
                Patch(h, Q(80), Q(120), g - Q(1, 2), g + Q(1, 2)) for h, g in zip(arms, gaps)
            ], Q(1000)


def cases():
    yield "interior-switch", [
        Patch(Q(h), 1, 1, g0, g1) for h, g0, g1 in ((1, 0, 0), (0, 0, 4), (-3, 4, 4))
    ], Q(6)
    yield from step_cases()
    rng = Random(349817)
    for n in (2, 4, 8, 16):
        for i in range(3):
            patches = []
            for _ in range(n):
                h, k, g = rng.randint(-8, 8), rng.randint(1, 10), rng.randint(-3, 8)
                patches.append(Patch(Q(h), Q(k), Q(k + rng.randint(0, 4)), Q(g), Q(g + rng.randint(0, 4))))
            yield f"generated-{n}-{i}", patches, Q(4 * n)


def run(rounds):
    results = []
    for name, patches, load in cases():
        elapsed = {"exact": [], "lp": []}
        for r in range(rounds + 1):
            for method in ("exact", "lp") if r % 2 == 0 else ("lp", "exact"):
                start = perf_counter_ns()
                if method == "exact":
                    witnesses = [extremum(patches, load, direction) for direction in (False, True)]
                else:
                    reference = lp_bounds(patches, load)
                if r:
                    elapsed[method].append(perf_counter_ns() - start)
        error = max(abs(float(w["value"]) - v) for w, v in zip(witnesses, reference))
        if error > 1e-7:
            raise ArithmeticError(f"LP comparison discrepancy on {name}: {error}")
        if name == "interior-switch":
            assert [w["value"] for w in witnesses] == [Q(8, 3), 4]
        individual = []
        for i, p in enumerate(patches):
            bounds = []
            for maximize in (False, True):
                springs = [
                    (q.gmin, q.kmax) if (j == i) == maximize else (q.gmax, q.kmin)
                    for j, q in enumerate(patches)
                ]
                approach = equilibrium(springs, load)
                gap, k = springs[i]
                bounds.append(k * max(0, approach - gap))
            if len(patches) <= 4:
                indicator = [Patch(Q(j == i), q.kmin, q.kmax, q.gmin, q.gmax) for j, q in enumerate(patches)]
                if bounds != [extremum(indicator, load, m)["value"] for m in (False, True)]:
                    raise ArithmeticError("Individual force range disagrees with signed-output algorithm")
            individual.append(bounds)
        results.append(
            dict(
                case=name,
                load=load,
                patches=[vars(p) for p in patches],
                witnesses=witnesses,
                individual_force_ranges=individual,
                lp=reference,
                lp_abs_difference=error,
                elapsed_ns=elapsed,
                median_ns={m: median(t) for m, t in elapsed.items()},
            )
        )
    spatial = []
    for name, patches, load in step_cases(spatial=True):
        endpoints = [extremum(patches, load, d) for d in (False, True)]
        reference = lp_bounds(patches, load)
        error = max(abs(float(w["value"]) - v) for w, v in zip(endpoints, reference))
        if error > 1e-7:
            raise ArithmeticError(f"Spatial projection discrepancy {name}: {error}")
        spatial.append(
            dict(
                case=name,
                arms=[p.arm for p in patches],
                witnesses=endpoints,
                lp=reference,
                lp_abs_difference=error,
            )
        )
    return dict(
        python=platform.python_version(),
        scipy=scipy.__version__,
        input_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in (STEP, POSES)},
        protocol="One warm-up, alternating order. Times include construction, solves and exact endpoint witness verification. Excludes file IO and comparison.",
        cases=results,
        spatial_projections=spatial,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=6)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Expected at least one measured round")
    args.output.write_text(
        json.dumps(run(args.rounds), indent=1, default=str, allow_nan=False) + "\n", encoding="utf-8"
    )
