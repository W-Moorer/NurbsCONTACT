"""Compare the mode route with Siconos NSGS on identical FCLIB snapshots."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import scipy
import siconos.numerics as sn
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

from fclib_modes import TOL, contact_errors, law_residual, read_local, recover_loads


def nsgs(problem, W, q, mu, r, u, tol, budgets=(1, 4, 16, 64, 256, 1024, 4096, 16384)):
    sweeps = 0
    # Check both algorithms against the same external maximum residual.
    # These are continuation budgets, so late checkpoints reuse earlier impulses.
    for budget in budgets:
        options = sn.SolverOptions(sn.SICONOS_FRICTION_3D_NSGS)
        options.iparam[0], options.dparam[0] = budget, 1.e-10
        sn.fc3d_nsgs(problem, r, u, options)
        sweeps += int(options.iparam[1])
        if law_residual(W, q, mu, r)[0] <= tol:
            break
    return sweeps


def subproblem(W, q, mu):
    csc = W.tocsc()
    csc.indices = csc.indices.astype(np.int64)
    csc.indptr = csc.indptr.astype(np.int64)
    matrix = sn.NumericsMatrix(csc)
    code, sb = sn.SBM_from_csparse(3, sn.NM_triplet(matrix))
    if code != 0:
        raise ValueError("cannot create Siconos contact blocks")
    return sn.FrictionContactProblem(3, sb, q, mu)


def correct_locally(problem, W, q, mu, r, forecast, tol, local):
    if not local:
        return nsgs(problem, W, q, mu, r, forecast.copy().ravel(), tol), 0
    errors, u = contact_errors(W, q, mu, r)
    active = errors > tol
    work = 0
    for _ in range(2):
        if not active.any() or 2*active.sum() >= len(mu):
            break
        ix = np.flatnonzero(np.repeat(active, 3))
        A = W[ix][:, ix]
        load = r[ix]
        # Keep the original impulses of the other points in the right-hand side.
        bias = (q+W@r)[ix]-A@load
        sub = subproblem(A, bias, mu[active])
        work += nsgs(sub, A, bias, mu[active], load, u[active].ravel(), tol, (4, 16, 64))
        r[ix] = load
        errors, u = contact_errors(W, q, mu, r)
        if errors.max() <= tol:
            return work, 1
        active |= errors > tol
    return work+nsgs(problem, W, q, mu, r, u.ravel().copy(), tol), 0


def solve_islands(problem, W, q, mu, r, forecast, tol, local_correction=False):
    blocks = W.tobsr(blocksize=(3, 3))
    graph = sparse.csr_matrix((np.ones(len(blocks.indices)), blocks.indices, blocks.indptr),
                              shape=(len(mu), len(mu)))
    count, labels = connected_components(graph, directed=False)
    if count == 1:
        work, accepted = correct_locally(problem, W, q, mu, r, forecast, tol, local_correction)
        return 1, 0, work, accepted
    skipped, work, accepted = 0, 0, 0
    for component in range(count):
        sel = labels == component
        coords = np.flatnonzero(np.repeat(sel, 3))
        local = W[coords][:, coords].tocsr()
        load = r[coords]
        if law_residual(local, q[coords], mu[sel], load)[0] <= tol:
            skipped += int(sel.sum())
            continue
        sub = subproblem(local, q[coords], mu[sel])
        if sub.M.storageType != problem.M.storageType:
            raise ValueError("matrix storage differs between the two routes")
        used, done = correct_locally(sub, local, q[coords], mu[sel], load, forecast[sel], tol, local_correction)
        work += used
        accepted += done
        r[coords] = load
    return count, skipped, work, accepted


def one(route, problem, W, q, mu, guess, forecast, tol):
    start = perf_counter()
    r = guess.copy()
    residual, u = law_residual(W, q, mu, r)
    sweeps, branch = 0, "warm"
    extra = {}
    if residual > tol and route in ("islands", "local"):
        count, skipped, sweeps, accepted = solve_islands(problem, W, q, mu, r, forecast, tol, route=="local")
        branch = route
        extra = dict(islands=count, skipped_contacts=skipped, locally_accepted_islands=accepted)
        residual, u = law_residual(W, q, mu, r)
    elif residual > tol:
        solved = False
        if route == "modes":
            trial, _, _ = recover_loads(W, q, mu, guess, forecast)
            if trial is not None:
                residual, u = law_residual(W, q, mu, trial)
                if residual <= tol:
                    r, solved, branch = trial, True, "modes"
        if not solved:
            sweeps = nsgs(problem, W, q, mu, r, forecast.copy().ravel(), tol)
            branch = "fallback" if route == "modes" else "NSGS"
            residual, u = law_residual(W, q, mu, r)
    return dict(seconds=perf_counter()-start, branch=branch, sweeps=sweeps, residual=residual, **extra), u


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--strategy", choices=("modes", "islands", "local"), default="modes")
    parser.add_argument("--family")
    parser.add_argument("--residual-tol", type=float, default=TOL)
    args = parser.parse_args()
    runs = []
    for selected in json.loads(args.selection.read_text())["runs"]:
        if args.family and Path(selected["file"]).parent.name != args.family:
            continue
        path = args.cache/Path(selected["file"]).name
        with h5py.File(path) as f:
            W, q, mu = read_local(f)
            guess, forecast = f["guesses/1/r"][:], f["guesses/1/u"][:].reshape(-1, 3)
            reference = f["solution/u"][:].reshape(-1, 3)
        problem = sn.frictionContact_fclib_read(str(path))
        pair = dict(file=selected["file"], baseline=[], routed=[])
        for rep in range(args.repeats):
            for route in ((False, True) if rep%2 == 0 else (True, False)):
                control = "islands" if args.strategy == "local" else "baseline"
                sample, motion = one(args.strategy if route else control, problem, W, q, mu,
                                     guess, forecast, args.residual_tol)
                sample["velocity_error"] = float(np.max(np.abs(motion-reference)))
                pair["routed" if route else "baseline"].append(sample)
        runs.append(pair)
        print(path.name, [(key, round(np.median([s["seconds"] for s in pair[key]]), 4),
                           pair[key][0]["residual"]) for key in ("baseline", "routed")], flush=True)
    data = dict(siconos_package="Ubuntu 22.04 4.3.1+dfsg-2build3", python=platform.python_version(),
                scipy=scipy.__version__, numpy=np.__version__, external_max_residual=args.residual_tol,
                repeats=args.repeats, strategy=args.strategy, runs=runs)
    args.output.write_text(json.dumps(data, indent=2)+"\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
