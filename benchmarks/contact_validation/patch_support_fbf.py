"""Test a sparse resultant impulse against the published FBF dynamics time loop."""

import argparse
import contextlib
import csv
import gzip
import importlib.util
import io
import itertools
import json
import math
import platform
import sys
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


REVISION = "b3f3c5ca646b39a1bc4fbd8c3ebfb6810fee4bd0"
# Directory, coefficient, table speed, duration in seconds.
CASES = {
    "incline40": ("cube-on-incline", 0.4, 0, 2),
    "incline50": ("cube-on-incline", 0.5, 0, 2),
    "box50": ("painleve", 0.5, 0, 2),
    "box55": ("painleve", 0.55, 0, 2),
    "table2": ("turntable", 0.5, 2, 6),
    "table5": ("turntable", 0.5, 5, 6),
}
# Reuse the authors' point-mass reference scale for a separate run whose
# outcome was not used when choosing the co-rotation rule.
PUBLIC_CASES = tuple(CASES)
CASES["table_reference"] = ("turntable", 0.5, math.sqrt(0.5 * 9.81 / 1.0), 6)
CASES["table_095_reference"] = ("turntable", 0.5, 0.95 * math.sqrt(0.5 * 9.81 / 1.0), 6)


def supports(moments, target, force):
    """Return a nonnegative, sparse convex combination of moment vectors."""
    size = max(np.max(np.abs(moments)), np.max(np.abs(target)), 1.0e-8)
    eps = 8.0e-7 * size
    delta = moments - target
    n = len(delta)
    best = np.argmin(np.linalg.norm(delta, axis=1))
    if np.linalg.norm(delta[best]) <= eps:
        return [best], np.ones(1)
    # For the common force every moment is in its orthogonal plane. Removing
    # the coordinate of largest |force| leaves a nonsingular plane projection.
    keep = np.arange(3) != np.argmax(np.abs(force))
    points = delta[:, keep]
    if n <= 6:
        ids = list(range(n))
        edges = itertools.combinations(ids, 2)
        triangles = itertools.combinations(ids, 3)
    else:
        centered = points - points[0]
        axis = centered[np.argmax(np.linalg.norm(centered, axis=1))]
        area = centered[:, 0] * axis[1] - centered[:, 1] * axis[0]
        if np.max(np.abs(area)) <= eps * np.linalg.norm(axis):
            distance = points @ axis
            ids = [int(np.argmin(distance)), int(np.argmax(distance))]
        else:
            ids = ConvexHull(points).vertices.tolist()
        edges = zip(ids, ids[1:] + ids[:1])
        triangles = ((ids[0], ids[k], ids[k + 1]) for k in range(1, len(ids) - 1))
    for i, j in edges:
        direction = delta[j] - delta[i]
        length2 = direction @ direction
        if length2 == 0:
            continue
        t = np.clip(-(delta[i] @ direction) / length2, 0.0, 1.0)
        if np.linalg.norm(delta[i] + t * direction) <= eps:
            return [i, j], np.array([1.0 - t, t])
    for i, j, k in triangles:
        A = np.column_stack((points[j] - points[i], points[k] - points[i]))
        if abs(np.linalg.det(A)) <= eps * eps:
            continue
        t, s = np.linalg.solve(A, -points[i])
        weights = np.array([1.0 - t - s, t, s]).clip(min=0.0)
        weights /= weights.sum()
        if np.linalg.norm(weights @ delta[[i, j, k]]) <= eps:
            return [i, j, k], weights
    return None


def propose(ws, nc, rotation_history=None, step_index=0, sticking_only=False):
    """Fit a common force and test the original per-site disk law in velocity units."""
    if nc < 2:
        return None, "single contact"
    a, b = ws.body_a.numpy()[:nc], ws.body_b.numpy()[:nc]
    if np.any(a != a[0]) or np.any(b != b[0]):
        return None, "multiple pairs"
    inverse_mass = ws.inv_mass.numpy()
    mobile = [i for i in (a[0], b[0]) if i >= 0 and inverse_mass[i] > 0]
    if len(mobile) != 1:
        return None, "coupled dynamic bodies"
    body = mobile[0]
    support = a[0] if body == b[0] else b[0]
    im = float(inverse_mass[body])
    free = ws.u_free.numpy().reshape(-1, 6)
    dw = (free[support, 3:] if support >= 0 else np.zeros(3)) - free[body, 3:]
    if rotation_history is not None and support >= 0:
        command = free[support]
        previous = rotation_history.get(support)
        rotation_history[support] = (step_index, command.copy())
        if (
            not np.any(command[3:])
            or previous is None
            or previous[0] != step_index - 1
            or not np.array_equal(command, previous[1])
        ):
            return None, "driven support has not established steady rotation"
    field = ws.J_b if body == b[0] else ws.J_a
    J = field.numpy()[: 18 * nc].astype(float).reshape(nc, 6, 3)
    if rotation_history is not None and support >= 0:
        # Each angular block is a cross-product matrix in an orthonormal
        # frame. Its Frobenius norm is sqrt(2) times the contact arm length.
        reach = np.max(np.linalg.norm(J[:, 3:], axis=(1, 2))) / np.sqrt(2.0)
        if reach * np.linalg.norm(dw) > 1.0e-6:
            return None, "body is not co-rotating"
    mu = ws.mu.numpy()[:nc]
    if np.max(np.abs(J[:, :3] - J[0, :3])) > 2.0e-6 or np.any(mu != mu[0]):
        return None, "different frames or friction"
    q = ws.q.numpy()[: 3 * nc].astype(float).reshape(nc, 3)
    at_common_spin = q + dw @ J[:, 3:]
    if np.max(np.abs(at_common_spin - at_common_spin[0])) > 1.0e-6:
        return None, "different incident velocities or gaps"
    impulse = -at_common_spin[0] / im
    normal = impulse[2]
    if normal <= 0:
        return None, "no compressive resultant"
    slip = np.linalg.norm(impulse[:2])
    # The tangential impulse required to stick must lie inside the friction
    # disk, with enough margin to resolve it at the existing velocity tolerance.
    if sticking_only and support >= 0 and im * (mu[0] * normal - slip) <= 1.0e-6:
        return None, "insufficient friction for sticking"
    if slip > mu[0] * normal:
        impulse[:2] *= mu[0] * normal / slip
    R = Rotation.from_quat(ws.body_q_ref.numpy()[body, 3:]).as_matrix()
    inertia = R @ ws.inertia.numpy()[body] @ R.T
    moments = J[:, 3:] @ impulse
    force = J[0, :3] @ impulse
    fit = supports(moments, inertia @ dw, force)
    if fit is None:
        return None, "required moment outside support"
    ids, weights = fit
    r = np.zeros((nc, 3), dtype=np.float32)
    r[ids] = weights[:, None] * impulse
    total = np.einsum("ijk,ik->j", J, r)
    dv = np.r_[im * total[:3], np.linalg.solve(inertia, total[3:])]
    u = q + dv @ J
    # Zero impulses at omitted points require only nonnegative opening.
    rn = np.abs(np.minimum(im * r[:, 2], u[:, 2]))
    trial = im * r[:, :2] - u[:, :2]
    norm = np.linalg.norm(trial, axis=1)
    radius = im * mu * r[:, 2]
    factor = np.minimum(1.0, np.divide(radius, norm, out=np.ones(nc), where=norm > 0))
    rt = np.linalg.norm(im * r[:, :2] - factor[:, None] * trial, axis=1)
    if max(rn.max(), rt.max()) > 1.0e-6:
        return None, "original velocity law failed"
    return r, f"{np.count_nonzero(r[:, 2])} supporting sites"


def run(source, key, adaptive, duration=None, steady_rotation=False, sticking_only=False):
    import warp as wp
    from fbf_solver import SolverFBFExactCoulomb

    directory, mu, omega, seconds = CASES[key]
    spec = importlib.util.spec_from_file_location(
        "fbf_public_example", source / "paper_examples" / directory / "run.py"
    )
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    states, records = [], []

    class Instrumented(SolverFBFExactCoulomb):
        def __init__(self, model, config):
            super().__init__(model, config)
            if adaptive:
                ordinary = self._warm_cache_ctl.apply
                rotation_history = {} if steady_rotation else None

                def initialize(ws, nc):
                    r, self.path = propose(ws, nc, rotation_history, self._step_counter, sticking_only)
                    if r is None:
                        return ordinary(ws, nc)
                    wp.copy(ws.r, wp.array(r.ravel(), dtype=wp.float32, device=self.device), count=3 * nc)
                    return 0, nc

                self._warm_cache_ctl.apply = initialize

        def step(self, state_in, state_out, control, contacts, dt):
            self.path = "ordinary FBF"
            if not states:
                states.append(np.r_[state_in.body_q.numpy()[-1], state_in.body_qd.numpy()[-1]])
            start = perf_counter()
            super().step(state_in, state_out, control, contacts, dt)
            elapsed = perf_counter() - start
            last = self.history.steps[-1]
            records.append(
                (
                    elapsed,
                    last.num_contacts,
                    self.path,
                    last.outer_iters,
                    last.converged,
                    last.final_residual,
                )
            )
            states.append(np.r_[state_out.body_q.numpy()[-1], state_out.body_qd.numpy()[-1]])

    example.SolverFBFExactCoulomb = Instrumented
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        # The authors' CLI sets these explicitly. The Python function defaults
        # use a different residual, a different gamma cap and, for two scenes,
        # a different initial step size.
        args = dict(
            mu=mu,
            sim_time_total=duration or seconds,
            device="cpu",
            output_dir=tmp,
            usd=False,
            gamma_c=0.5 if directory == "cube-on-incline" else 5.0,
            termination_residual="coulomb_rel",
            termination_tol=1.0e-6,
            warm_start_gamma_cap=1.0e4,
        )
        if directory == "turntable":
            args.update(omega=omega, drop_height=example.DROP_HEIGHT)
        example.run_fbf(**args)
    expected = round((duration or seconds) * 60)
    if len(records) != expected or not np.all(np.isfinite(states)):
        raise ArithmeticError("incomplete trajectory")
    return np.asarray(states, dtype=float), records


def differences(x, y):
    pos, omega, speed = [
        np.max(np.linalg.norm(x[:, part] - y[:, part], axis=1))
        for part in (slice(0, 3), slice(7, 10), slice(10, 13))
    ]
    relative = Rotation.from_quat(x[:, 3:7]).inv() * Rotation.from_quat(y[:, 3:7])
    return dict(
        position_m=pos,
        orientation_deg=np.rad2deg(relative.magnitude()).max(),
        angular_velocity_rad_s=omega,
        linear_velocity_m_s=speed,
    )


def max_material_point_difference(x, y, scene):
    """Exact maximum over the box, at the recorded times, in metres."""
    if scene.startswith("box"):
        half_extents = (0.15, 0.6, 0.3)
    elif scene.startswith("incline"):
        half_extents = (0.5, 0.5, 0.5)
    else:
        half_extents = (0.15, 0.15, 0.15)
    corners = np.array(list(itertools.product((-1, 1), repeat=3))) * half_extents
    rotation_delta = Rotation.from_quat(x[:, 3:7]).as_matrix() - Rotation.from_quat(y[:, 3:7]).as_matrix()
    offset = (x[:, :3] - y[:, :3])[:, None, :]
    point_delta = offset + np.einsum("tij,cj->tci", rotation_delta, corners)
    return float(np.max(np.linalg.norm(point_delta, axis=2)))


def outputs(x, key):
    dx = x[-1, :3] - x[0, :3]
    axis = Rotation.from_quat(x[:, 3:7]).apply([0.0, 0.0, 1.0])
    tilt = np.rad2deg(np.arctan2(np.linalg.norm(axis[:, :2], axis=1), axis[:, 2]))
    result = dict(final_tilt_deg=tilt[-1], max_tilt_deg=tilt.max())
    if key.startswith("incline"):
        result["downslope_m"] = (2 * dx[0] - dx[2]) / math.sqrt(5)
    if key.startswith("table"):
        radial = np.linalg.norm(x[:, :2], axis=1)
        result.update(final_radius_m=radial[-1], ejected=bool(np.any((radial > 2.15) | (x[:, 2] < -0.4))))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="FBF authors' repository at " + REVISION)
    p.add_argument("output", type=Path)
    p.add_argument("--cases", nargs="+", choices=list(CASES), default=PUBLIC_CASES)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--steady-rotation",
        action="store_true",
        help="on a driven support propose impulses only during established co-rotation",
    )
    p.add_argument(
        "--sticking-only",
        action="store_true",
        help="on a driven support also require a positive friction margin for sticking",
    )
    args = p.parse_args()
    if args.sticking_only:
        args.steady_rotation = True
    if args.repeats < 1:
        p.error("--repeats must be at least one")
    sys.path.insert(0, str(args.source.resolve()))
    import warp as wp
    import newton

    wp.set_device("cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    experiment = dict(
        revision=REVISION,
        steady_rotation=args.steady_rotation,
        sticking_only=args.sticking_only,
        python=platform.python_version(),
        numpy=np.__version__,
        warp=wp.__version__,
        newton=newton.__version__,
        runs={},
    )
    trace = []
    for key in args.cases:
        # Warm both paths on the same scene before recording complete trajectories.
        for mode in (False, True):
            run(
                args.source,
                key,
                mode,
                duration=0.25 if key.startswith("table") else 0.1,
                steady_rotation=args.steady_rotation,
                sticking_only=args.sticking_only,
            )
        measured = {}
        for rep in range(args.repeats):
            for mode in ((False, True) if rep % 2 == 0 else (True, False)):
                states, records = run(
                    args.source,
                    key,
                    mode,
                    steady_rotation=args.steady_rotation,
                    sticking_only=args.sticking_only,
                )
                measured.setdefault(mode, []).append((states, records))
        baseline = measured[False][0][0]
        report = {}
        for mode in (False, True):
            path = "adaptive" if mode else "all_points"
            samples = measured[mode]
            states, records = samples[0]
            report[path] = dict(
                seconds=[sum(r[0] for r in rows) for _, rows in samples],
                outputs=outputs(states, key),
                calls=dict(Counter(r[2] for r in records)),
                iterations=sum(r[3] for r in records),
                unconverged=sum(not r[4] for r in records),
                contact_steps=sum(r[1] > 0 for r in records),
                contact_steps_without_iterations=sum(r[1] > 0 and r[3] == 0 for r in records),
                sparse_initializations_accepted=sum(
                    "supporting sites" in r[2] and r[3] == 0 for r in records
                ),
                max_reported_residual=max(r[5] for r in records),
                repeat_max_difference={
                    metric: max(differences(states, s)[metric] for s, _ in samples)
                    for metric in differences(states, states)
                },
            )
            for i, s in enumerate(states):
                rec = records[i - 1] if i else (0, 0, "initial", 0, True, 0)
                trace.append([key, path, i / 60, *s, *rec[1:]])
        report["max_frame_difference"] = differences(baseline, measured[True][0][0])
        report["max_frame_difference"]["material_point_m"] = max_material_point_difference(
            baseline, measured[True][0][0], key
        )
        experiment["runs"][key] = report
        print(key, json.dumps(report), flush=True)
        (args.output / "results.json").write_text(json.dumps(experiment, indent=2) + "\n", encoding="utf-8")
        with gzip.open(args.output / "trajectories.csv.gz", "wt", encoding="utf-8", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(
                "scene variant time_s x y z qx qy qz qw wx wy wz vx vy vz contacts path outer_iters converged residual".split()
            )
            writer.writerows(trace)


if __name__ == "__main__":
    main()
