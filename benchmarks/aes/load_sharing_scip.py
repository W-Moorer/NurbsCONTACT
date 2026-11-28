"""Compare attainable load bounds with SCIP on the original unilateral equilibrium."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import pyscipopt
from pyscipopt import Model, quicksum

from load_sharing_range import cases, extremum


def solve(patches, load, maximize, time_limit):
    model = Model()
    model.hideOutput()
    model.setParam("limits/time", time_limit)
    model.setParam("numerics/feastol", 1e-9)
    model.setParam("limits/absgap", 1e-8)
    model.setParam("parallel/maxnthreads", 1)
    # Safe bounds depend only on the supplied parameter box and positive load.
    lo = min(p.gmin for p in patches)
    hi = min(p.gmax + load / p.kmin for p in patches)
    approach = model.addVar("approach", lb=float(lo), ub=float(hi))
    forces = []
    for i, p in enumerate(patches):
        k = model.addVar(f"k{i}", lb=float(p.kmin), ub=float(p.kmax))
        gap = model.addVar(f"g{i}", lb=float(p.gmin), ub=float(p.gmax))
        compression = model.addVar(f"d{i}", ub=float(max(0, hi - p.gmin)))
        separation = model.addVar(f"s{i}", ub=float(max(0, p.gmax - lo)))
        force = model.addVar(f"f{i}", ub=float(load))
        model.addCons(compression - separation == approach - gap)
        model.addConsSOS1([compression, separation])
        model.addCons(force == k * compression)
        forces.append(force)
    model.addCons(quicksum(forces) == float(load))
    model.setObjective(
        quicksum(float(p.arm) * f for p, f in zip(patches, forces)), "maximize" if maximize else "minimize"
    )
    model.optimize()
    primal, dual = model.getPrimalbound(), model.getDualbound()
    return dict(
        status=str(model.getStatus()),
        primal=None if model.isInfinity(abs(primal)) else primal,
        dual=None if model.isInfinity(abs(dual)) else dual,
        nodes=model.getNNodes(),
    )


def run(rounds, time_limit):
    data = []
    for name, patches, load in cases():
        exact_time, scip_time, trials = [], [], []
        for r in range(rounds + 1):
            for m in ("exact", "scip") if r % 2 == 0 else ("scip", "exact"):
                start = perf_counter_ns()
                if m == "exact":
                    values = [extremum(patches, load, d)["value"] for d in (False, True)]
                else:
                    bounds = [solve(patches, load, d, time_limit) for d in (False, True)]
                if r:
                    (exact_time if m == "exact" else scip_time).append(perf_counter_ns() - start)
            if r:
                discrepancy = [
                    (
                        None
                        if z["primal"] is None or z["dual"] is None
                        else max(abs(z["primal"] - float(x)), abs(z["dual"] - float(x)))
                    )
                    for x, z in zip(values, bounds)
                ]
                trials.append(dict(scip=bounds, max_endpoint_discrepancy=discrepancy))
        data.append(
            dict(
                case=name,
                exact=[str(x) for x in values],
                trials=trials,
                exact_ns=exact_time,
                scip_ns=scip_time,
                median_exact_ns=median(exact_time),
                median_scip_ns=median(scip_time),
            )
        )
    version = Model()
    return dict(
        pyscipopt=pyscipopt.__version__,
        scip=[version.getMajorVersion(), version.getMinorVersion(), version.getTechVersion()],
        time_limit_per_endpoint_s=time_limit,
        rounds=rounds,
        timing="One warm-up then alternating order. Both endpoints; includes model setup, solve, exact witnesses and backend teardown.",
        cases=data,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=2.0)
    args = parser.parse_args()
    if args.rounds < 1 or args.seconds <= 0:
        parser.error("Expected positive rounds and time limit")
    args.output.write_text(
        json.dumps(run(args.rounds, args.seconds), indent=1, allow_nan=False) + "\n", encoding="utf-8"
    )
