"""Audit contact screening and one mode-predicted forward update on FCLIB v3."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import h5py
import numpy as np
from scipy import sparse
from scipy.linalg import svd
from scipy.optimize import least_squares, linprog
from scipy.sparse.linalg import lsmr
from threadpoolctl import threadpool_limits


VERSION = "3e2066ef9ba501cf8872ef60be845776d400c5f1"
REPO = "FrictionalContactLibrary/fclib-library"
FAMILIES = ("BoxesStack", "Capsules", "Chain", "KaplasTower")
TOL = 1.e-6


def read_local(handle):
    group = handle["fclib_local"]
    matrix = group["W"]
    mu = group["vectors/mu"][:]
    if matrix["nz"][0] != -2 or group["spacedim"][0] != 3:
        raise ValueError("expected a three-dimensional CSR local problem")
    size = 3*len(mu)
    W = sparse.csr_matrix((matrix["x"][:], matrix["i"][:], matrix["p"][:]), shape=(size, size))
    W.sum_duplicates()
    W.eliminate_zeros()
    return W, group["vectors/q"][:], mu


def mode_masks(speed, tol):
    open_ = speed[:, 0] > tol
    slip = ~open_ & (np.linalg.norm(speed[:, 1:], axis=1) > tol)
    return open_, slip, ~(open_ | slip)


def contact_errors(W, q, mu, r):
    # The normal min-map and the tangential disk fixed point have exactly
    # the zero set of the non-associated Signorini / circular-Coulomb law.
    u = (W @ r + q).reshape(-1, 3)
    scale = W.diagonal().reshape(-1, 3).max(axis=1)
    if np.any(scale <= 0):
        raise ValueError("unsupported block with no positive diagonal")
    n = r[::3]
    t = r.reshape(-1, 3)[:, 1:]
    rn = np.abs(np.minimum(scale*n, u[:, 0]))
    test = scale[:, None]*t-u[:, 1:]
    length = np.linalg.norm(test, axis=1)
    radius = scale*mu*np.maximum(0., n)
    factor = np.divide(radius, length, out=np.ones_like(length), where=length>0).clip(max=1)
    rt = np.linalg.norm(scale[:, None]*t-factor[:, None]*test, axis=1)
    return np.maximum(rn, rt), u


def law_residual(W, q, mu, r):
    errors, u = contact_errors(W, q, mu, r)
    return float(errors.max()), u


def screen(W, q, mu):
    # Outward-conservative signs for each stored block. Use exact rational
    # arithmetic on the represented doubles; absent entries are exact zeros.
    from fractions import Fraction
    cone = list(map(Fraction, mu))
    rows = W[::3].tobsr(blocksize=(1, 3))
    unknown = []
    for i in range(len(mu)):
        start, end = rows.indptr[i:i+2]
        diagonal_strict = False
        blockers = set()
        for j, block in zip(rows.indices[start:end], rows.data[start:end]):
            n, x, y = map(Fraction, block[0])
            margin = n*n-cone[j]**2*(x*x+y*y)
            if j == i:
                diagonal_strict = n > 0 and margin > 0
            elif n < 0 or margin < 0:
                blockers.add(j)
        unknown.append(blockers if q[3*i] >= 0 and diagonal_strict else None)
    removed = set()
    while True:
        new = {i for i, neighbors in enumerate(unknown)
               if neighbors is not None and i not in removed and neighbors <= removed}
        if not new:
            return len(removed)
        removed.update(new)


def predict(W, q, mu, guess, speed):
    open_, slip, stick = mode_masks(speed, TOL)
    # An open contact has no impulse. At sticking sites retain all three
    # coordinates. Sliding sites retain one normal magnitude and a predicted ray.
    rows, columns, values, equations, initial = [], [], [], [], []
    for i in np.flatnonzero(~open_):
        start = 3*i
        if stick[i]:
            for k in range(3):
                rows.append(start+k)
                columns.append(len(initial))
                values.append(1.)
                equations.append(start+k)
                initial.append(guess[start+k])
        else:
            tangent = speed[i, 1:]
            ray = -mu[i]*tangent/np.linalg.norm(tangent)
            rows.extend([start, start+1, start+2])
            columns.extend([len(initial)]*3)
            values.extend([1., *ray])
            initial.append(guess[start])
            equations.append(start)
    count = dict(open=int(open_.sum()), stick=int(stick.sum()), slip=int(slip.sum()))
    if not initial:
        return np.zeros_like(q), count, 0
    basis = sparse.csc_matrix((values, (rows, columns)), shape=(len(q), len(initial)))
    eq = np.asarray(equations)
    K = (W[eq] @ basis).tocsr()
    rhs = -q[eq]-K@initial
    # Preserve the supplied internal force distribution along unresolved
    # null directions. Do not accept the result unless the full law passes.
    delta, _, iterations, *_ = lsmr(K, rhs, atol=1.e-12, btol=1.e-12, maxiter=500)
    return basis @ (initial+delta), count, iterations


def slip_angles(W, q, mu, guess, speed, stick, slip):
    """Eliminate linear variables; differentiate one constant-rank SVD per iterate."""
    idx = np.flatnonzero(slip)
    a0 = np.arctan2(speed[idx, 2], speed[idx, 1])
    retained = np.flatnonzero(np.repeat(stick, 3))
    normal = 3*idx
    eq = np.r_[retained, normal]
    seed = guess[eq]
    rows = np.r_[eq, normal+1, normal+2]
    base = W[rows][:, retained].toarray()
    wn, wx, wy = [W[rows][:, normal+k].toarray() for k in range(3)]
    last = np.arange(len(retained), len(eq))
    selectors = np.eye(len(eq))[:, last]
    cached = {}
    def evaluate(a):
        if np.array_equal(a, cached.get("angles")):
            return cached["value"]
        c, s = np.cos(a), np.sin(a)
        full = np.column_stack((base, wn-wx*(mu[idx]*c)-wy*(mu[idx]*s)))
        variation = wx*(mu[idx]*s)-wy*(mu[idx]*c)
        K, dK = full[:len(eq)], variation[:len(eq)]
        u, singular, vt = svd(K, check_finite=False)
        rank = singular > singular[0]*1.e-11
        v = vt[rank].T
        H = (v/singular[rank])@u[:, rank].T
        correction = H@(-q[eq]-K@seed)
        z = seed+correction
        velocity = q[rows]+full@z
        ux, uy = np.split(velocity[len(eq):], 2)
        # d(K^+) for a constant-rank matrix; each angular column varies only
        # one column of K. Rank changes are guarded by checking the original law.
        dz = -H@(dK*z[last])
        dz += (H@H[last].T)*(dK.T@(-velocity[:len(eq)]))
        dz += (selectors-v@v[last].T)*(dK.T@(H.T@correction))
        dx, dy = np.split((full@dz+variation*z[last])[len(eq):], 2)
        jac = -s[:, None]*dx+c[:, None]*dy+np.diag(-c*ux-s*uy)
        value = (-s*ux+c*uy, jac)
        cached.update(angles=a.copy(), value=value)
        return value
    with threadpool_limits(limits=1, user_api="blas"):
        ans = least_squares(lambda a: evaluate(a)[0], a0, jac=lambda a: evaluate(a)[1],
                            xtol=1.e-12, ftol=1.e-12, gtol=1.e-12, max_nfev=30)
    return ans.x, int(ans.nfev)


def recover_loads(W, q, mu, guess, speed):
    """Find a full-law witness using an inscribed friction disk at sticking sites."""
    open_, slip, stick = mode_masks(speed, TOL)
    idx = np.flatnonzero(slip)
    angles, evaluations = slip_angles(W, q, mu, guess, speed, stick, slip) if len(idx) else ([], 0)
    dim = len(q)
    P = sparse.eye(dim, format="csr")
    N, X, Y = P[::3], P[1::3], P[2::3]
    width = TOL/100
    scale = max(np.max(abs(guess)), np.max(abs(q))/np.max(W.diagonal()), 1.e-12)
    mats, rhs = [], []
    def upper(matrix, bound):
        mats.append(matrix)
        rhs.append(np.broadcast_to(bound, matrix.shape[0]))
    def close(matrix, bias):
        upper(matrix, (-bias+width)/scale)
        upper(-matrix, (bias+width)/scale)
    static_mu = N[stick].multiply(mu[stick, None]*np.cos(np.pi/8))
    for normal_angle in (np.arange(8)+.5)*np.pi/4:
        upper(np.cos(normal_angle)*X[stick]+np.sin(normal_angle)*Y[stick]-static_mu, 0.)
    active_rows = np.r_[np.flatnonzero(np.repeat(stick, 3)), 3*idx]
    close(W[active_rows], q[active_rows])
    upper(-W[3*np.flatnonzero(open_)], (q[3*np.flatnonzero(open_)]+width)/scale)
    bounds = [(0., None), (None, None), (None, None)]*len(mu)
    for i in np.flatnonzero(open_):
        bounds[3*i:3*i+3] = [(0., 0.)]*3
    equal = None
    if len(idx):
        c, s = np.cos(angles), np.sin(angles)
        equal = sparse.vstack([X[idx]+N[idx].multiply((mu[idx]*c)[:, None]),
                               Y[idx]+N[idx].multiply((mu[idx]*s)[:, None])])
        tangent = W[3*idx+1].multiply(-s[:, None])+W[3*idx+2].multiply(c[:, None])
        close(tangent, -s*q[3*idx+1]+c*q[3*idx+2])
        aligned = W[3*idx+1].multiply(c[:, None])+W[3*idx+2].multiply(s[:, None])
        upper(-aligned, (c*q[3*idx+1]+s*q[3*idx+2]+width)/scale)
    ans = linprog(np.tile([1., 0., 0.], len(mu)), A_ub=sparse.vstack(mats),
                  b_ub=np.concatenate(rhs), A_eq=equal,
                  b_eq=np.zeros(2*len(idx)) if len(idx) else None, bounds=bounds,
                  method="highs-ipm", options={"time_limit":30., "primal_feasibility_tolerance":1.e-8,
                                               "dual_feasibility_tolerance":1.e-8})
    return (scale*ans.x if ans.success else None), f"HiGHS status {ans.status}", evaluations


def audit(path, remote):
    with h5py.File(path) as f:
        W, q, mu = read_local(f)
        guess = f["guesses/1/r"][:]
        forecast_u = f["guesses/1/u"][:].reshape(-1, 3)
        r, modes, iterations = predict(W, q, mu, guess, forecast_u)
        before, ug = law_residual(W, q, mu, guess)
        after, u = law_residual(W, q, mu, r)
        reference = f["solution/u"][:].reshape(-1, 3)
        routed = dict(route="supplied warm start", residual=before,
                      velocity_error=float(np.max(np.abs(ug-reference))))
        if before > TOL:
            force, message, evaluations = recover_loads(W, q, mu, guess, forecast_u)
            routed = dict(route="fallback required", reason=message, angle_evaluations=evaluations)
            if force is not None:
                residual, motion = law_residual(W, q, mu, force)
                routed.update(residual=residual, velocity_error=float(np.max(np.abs(motion-reference))))
                if residual <= TOL:
                    routed["route"] = "mode solve accepted"
        ref_modes = {}
        for tol in (1.e-8, 1.e-6, 1.e-4):
            ref_modes[str(tol)] = dict(zip(("open", "slip", "stick"),
                                           [int(v.sum()) for v in mode_masks(reference, tol)]))
        return dict(file=remote, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    contacts=len(mu), safe_removals=screen(W, q, mu),
                    predicted_modes=modes, archived_velocity_modes=ref_modes,
                    warm_residual=before, candidate_residual=after,
                    warm_velocity_error=float(np.max(np.abs(ug-reference))),
                    candidate_velocity_error=float(np.max(np.abs(u-reference))),
                    linear_iterations=iterations, checked_mode_solve=routed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    index = args.cache/"v3-tree.json"
    if not index.exists():
        url = f"https://api.github.com/repos/{REPO}/git/trees/{VERSION}?recursive=1"
        with urlopen(url, timeout=40) as response:
            index.write_bytes(response.read())
    tree = json.loads(index.read_bytes())
    if tree["truncated"] or tree["sha"] != VERSION:
        raise ValueError("incomplete or mismatched tree")
    runs = []
    for family in FAMILIES:
        names = sorted(e["path"] for e in tree["tree"] if e["path"].endswith(".hdf5")
                       and e["path"].startswith(f"Local/siconos/{family}/"))
        for key in (0, len(names)//2, -1):
            remote = names[key]
            path = args.cache/Path(remote).name
            if not path.exists():
                url = f"https://media.githubusercontent.com/media/{REPO}/{VERSION}/{remote}"
                with urlopen(url, timeout=40) as response:
                    path.write_bytes(response.read())
            runs.append(audit(path, remote))
    args.output.write_text(json.dumps(dict(version=VERSION, runs=runs), indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
