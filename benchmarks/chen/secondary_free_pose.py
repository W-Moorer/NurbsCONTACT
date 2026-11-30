"""Compare Chen TDIB and a stratified sweep on one exported six-DOF Hermite trial."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import sympy as sp
from scipy.integrate import quad_vec
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aes"))
from rotating_rigid_reference import K, PADS, mechanics, minimum

S = sp.Symbol("s")
Q = sp.Rational
ZERO = sp.Poly(0, S, domain=sp.QQ)
ONE = ZERO + 1
FLOOR = np.array([[-0.12, -0.10, 0.0], [0.12, -0.10, 0.0], [0.12, 0.10, 0.0], [-0.12, 0.10, 0.0]])


def rational(v):
    return Q(*float(v).as_integer_ratio())


def control_pairs():
    return ((0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2))


def triangle_poles(pad):
    center, curvature, polygon, _ = pad
    # Blossom of (u^2+v^2) on a triangular restriction: u_i*u_j+v_i*v_j.
    c = list(map(rational, center))
    points = [list(map(rational, p)) for p in polygon]
    output = []
    for j in range(1, len(points) - 1):
        tri = [points[0], points[j], points[j + 1]]
        poles = []
        for a, b in control_pairs():
            p, q = tri[a], tri[b]
            poles.append(
                [
                    c[0] + (p[0] + q[0]) / 2,
                    c[1] + (p[1] + q[1]) / 2,
                    c[2] + rational(curvature) * (p[0] * q[0] + p[1] * q[1]),
                ]
            )
        output.append(poles)
    return output


def bernstein(p, lo=0, hi=1):
    if p.is_zero:
        return [Q(0)]
    n = int(p.degree())
    local = p.shift(lo)
    power = [local.nth(j) * (hi - lo) ** j for j in range(n + 1)]
    return [sum(power[j] * Q(math.comb(i, j), math.comb(n, j)) for j in range(i + 1)) for i in range(n + 1)]


def poly_bounds(p, lo=0, hi=1):
    """Bernstein convex hull on an exact, rational subinterval."""
    values = bernstein(p, lo, hi)
    return min(values), max(values)


def isolate_roots(p, lo, hi):
    coeff = bernstein(p, lo, hi)
    if coeff[0] == 0 or coeff[-1] == 0:
        raise ArithmeticError("root on slab partition requires a joint endpoint test")
    signs = [a > 0 for a in coeff if a != 0]
    variation = sum(x != y for x, y in zip(signs, signs[1:]))
    if not variation:
        return []
    tol = Q(1, 2**46)
    if variation > 1:
        if hi - lo < tol:
            raise ArithmeticError("unresolved multiple root")
        mid = (lo + hi) / 2
        return isolate_roots(p, lo, mid) + isolate_roots(p, mid, hi)
    # A single Bernstein sign change gives one real root in the interval.
    left = coeff[0] > 0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        val = p.eval(mid)
        if not val:
            return [(mid, mid)]
        if (val > 0) == left:
            lo = mid
        else:
            hi = mid
    return [(lo, hi)]


def absolute(p):
    a, b = poly_bounds(p)
    return max(abs(a), abs(b))


class Trial:
    def __init__(self, data):
        self.t0, self.t1 = data[:, 0]
        self.dt = self.t1 - self.t0
        if self.t0 != 0:
            raise ValueError("replay expects the exported initial trial")
        dt = rational(self.t1) - rational(self.t0)
        curves = []
        for i in range(7):
            first, last = map(rational, data[:, 1 + i])
            a, b = [dt * rational(x) for x in data[:, 8 + i]]
            diff = last - first
            curves.append(
                sp.Poly.from_list([-2 * diff + a + b, 3 * diff - 2 * a - b, a, first], S, domain=sp.QQ)
            )
        self.curves = curves
        self.float_coeff = np.array([[float(p.nth(i)) for p in curves] for i in range(4)])
        w, x, y, z = curves[3:]
        self.d = w * w + x * x + y * y + z * z
        self.r = [
            [self.d - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), self.d - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), self.d - 2 * (x * x + y * y)],
        ]
        self.dlo = poly_bounds(self.d)[0]
        if min(self.dlo, poly_bounds(self.r[2][2])[0]) <= 0:
            raise ValueError("trial requires a regular quaternion and upward convex crowns")

    def pose(self, t):
        q = np.polynomial.polynomial.polyval((t - self.t0) / self.dt, self.float_coeff)
        return q[:3], Rotation.from_quat([*q[4:], q[3]]).as_matrix()

    def positions(self, pole):
        return [
            self.curves[d] * self.d + sum((a * b for a, b in zip(self.r[d], pole)), ZERO) for d in range(3)
        ]

    def chord_bound(self, poles, slabs):
        # p=P/D. Bound p', p'' in normalized time and use h² ||p''||/8.
        d1, d2 = absolute(self.d.diff()), absolute(self.d.diff((S, 2)))
        bound = Q(0)
        for pole in poles:
            acc = []
            for numerator in self.positions(pole):
                x = absolute(numerator) / self.dlo
                dx = (absolute(numerator.diff()) + x * d1) / self.dlo
                acc.append((absolute(numerator.diff((S, 2))) + x * d2 + 2 * dx * d1) / self.dlo)
            bound = max(bound, sum(acc) / (8 * slabs**2))
        return math.nextafter(float(bound), math.inf)


class ExactPad:
    def __init__(self, trial, info, chord=None):
        center, k, points, _ = info
        self.polygon = [list(map(rational, p)) for p in points]
        self.nx, self.ny, nz = trial.r[2]
        self.base = trial.positions(list(map(rational, center)))[2]
        if chord is not None:
            l, r = chord

            def interpolant(p):
                a, b = p.eval(l) / trial.d.eval(l), p.eval(r) / trial.d.eval(r)
                return sp.Poly.from_list([b - a, a], S, domain=sp.QQ)

            self.nx, self.ny, nz, self.base = map(interpolant, (self.nx, self.ny, nz, self.base))
        self.a = nz * rational(k)
        self.events = [4 * self.a * self.base - self.nx**2 - self.ny**2]
        for i, (u, v) in enumerate(self.polygon):
            x, y = self.polygon[(i + 1) % len(self.polygon)]
            dx, dy = x - u, y - v
            c = self.base + self.nx * u + self.ny * v + self.a * (u * u + v * v)
            g = self.nx * dx + self.ny * dy + self.a * (2 * (u * dx + v * dy))
            self.events.extend((c, 4 * self.a * (dx * dx + dy * dy) * c - g * g))
        if any(p.is_zero for p in self.events):
            raise ValueError("persistent feature contact requires a separate degeneracy treatment")

    def active(self, s):
        nx, ny, a, base = [p.eval(s) for p in (self.nx, self.ny, self.a, self.base)]
        u, v = -nx / (2 * a), -ny / (2 * a)
        feasible = True
        points = []
        for i, (x, y) in enumerate(self.polygon):
            xx, yy = self.polygon[(i + 1) % len(self.polygon)]
            dx, dy = xx - x, yy - y
            feasible &= dx * (v - y) - dy * (u - x) >= 0
            t = max(Q(0), min(Q(1), ((u - x) * dx + (v - y) * dy) / (dx * dx + dy * dy)))
            points.append((x + t * dx, y + t * dy))
        if feasible:
            points.append((u, v))
        return min(base + nx * x + ny * y + a * (x * x + y * y) for x, y in points) < 0

    def changes(self, lo, hi):
        """Exact branch-zero isolation and rational active signs in all complementary cells."""
        roots = []
        for p in self.events:
            roots.extend(isolate_roots(p, lo, hi))
        groups = []
        for l, h in sorted(roots):
            if groups and l <= groups[-1][1]:
                # Coinciding features may share a root. Distinct roots closer
                # than the requested isolation width are unresolved.
                if not (l == h == groups[-1][0] == groups[-1][1]):
                    raise ArithmeticError(
                        "overlapping branch isolators require a common-root proof or refinement"
                    )
            else:
                groups.append([l, h])
        if groups and (groups[0][0] <= lo or groups[-1][1] >= hi):
            raise ArithmeticError("boundary root needs a joint two-slab test")
        separators = [lo, *[(g[1] + h[0]) / 2 for g, h in zip(groups, groups[1:])], hi]
        states = [bool(self.active(s)) for s in separators]
        return [
            (float((r[0] + r[1]) / 2), states[i + 1])
            for i, r in enumerate(groups)
            if states[i] != states[i + 1]
        ]


def native_cover(exe, trialfile, info, slabs, budget):
    c, k, points, _ = info
    data = [*c, k, len(points), *points.flat]
    proc = subprocess.run(
        [exe, trialfile, str(slabs), str(budget)],
        input=" ".join(map(str, data)),
        capture_output=True,
        text=True,
        check=True,
    )
    lines = proc.stdout.splitlines()
    if len(lines) != slabs + 1:
        raise ValueError("partial native sweep")
    records = []
    for line in lines[1:]:
        i, sec, visited, boxes, capped, sep, trans, *coords = map(float, line.split())
        times = np.array(coords).reshape(-1, 2).tolist()
        records.append(
            dict(
                possible=bool(times),
                windows_s=times,
                query_s=sec,
                visited=int(visited),
                boxes=int(boxes),
                budget_exhausted=bool(capped),
                plane_separated=int(sep),
                plane_transverse=int(trans),
            )
        )
    return records, float(lines[0])


def chen_cover(exe, trial, exact_pad, triangles, slabs, width, timeout):
    floors = []
    for ids in ((0, 1, 2), (0, 2, 3)):
        tri = FLOOR[list(ids)]
        floors.append(np.array([(tri[a] + tri[b]) / 2 for a, b in control_pairs()]))
    table = []
    fixed = [[trial.positions(pole) for pole in triangle] for triangle in triangles]
    # All geometry calculations until the last conversion use the exact
    # rational pose/control points. Check finite floor, including both pieces.
    floor_margins = []
    d_upper = poly_bounds(trial.d)[1]
    for patch in fixed:
        for pos in patch:
            for axis, extent in ((0, 0.12), (1, 0.10)):
                for sense in (-1, 1):
                    margin = poly_bounds(trial.d * rational(extent) + sense * pos[axis])[0] / d_upper
                    if margin <= 0:
                        raise ValueError("swept curved triangle may miss finite floor")
                    floor_margins.append(margin)
    max_roundoff = Q(0)
    for i in range(slabs):
        begin, end = Q(i, slabs), Q(i + 1, slabs)
        reverse = bool(exact_pad.active(begin)) and not bool(exact_pad.active(end))
        l, r = (end, begin) if reverse else (begin, end)
        out = dict(
            possible=False,
            hits=0,
            calls=0,
            timeouts=0,
            solver_failures=0,
            query_s=0.0,
            reverse=reverse,
            earliest_raw_time_s=None,
        )
        estimates = []
        for patch in fixed:
            endpoints = []
            exact_ends = []
            for s in (l, r):
                den = trial.d.eval(s)
                values = [[p.eval(s) / den for p in point] for point in patch]
                exact_ends.append(values)
                endpoints.append(np.array(values, dtype=float))
            # Upstream forms v = end - start in binary64. Both endpoints of the
            # actual mathematical chord are enclosed, including this subtraction.
            velocity = endpoints[1] - endpoints[0]
            for j in range(6):
                for side in (0, 1):
                    error = sum(
                        abs(
                            exact_ends[side][j][k]
                            - rational(endpoints[0][j, k])
                            - (rational(velocity[j, k]) if side else 0)
                        )
                        for k in range(3)
                    )
                    max_roundoff = max(max_roundoff, error)
            for floor in floors:
                payload = " ".join(
                    format(x, ".17g") for x in np.array([floor, endpoints[0], floor, endpoints[1]]).flat
                )
                out["calls"] += 1
                try:
                    proc = subprocess.run(
                        [exe, str(width)],
                        input=payload,
                        text=True,
                        capture_output=True,
                        timeout=timeout,
                        check=True,
                    )
                    result = json.loads(proc.stdout)
                    out["query_s"] += result["query_s"]
                    if result["candidate"]:
                        out["hits"] += 1
                        estimates.append(float(l + (r - l) * rational(result["fraction"])) * trial.dt)
                except subprocess.TimeoutExpired:
                    out["timeouts"] += 1
                except (subprocess.CalledProcessError, ValueError):
                    out["solver_failures"] += 1
        out["possible"] = bool(estimates or out["timeouts"] or out["solver_failures"])
        if estimates:
            out["earliest_raw_time_s"] = (max if reverse else min)(estimates)
        table.append(out)
    return (
        table,
        math.nextafter(float(max_roundoff), math.inf),
        math.nextafter(float(min(floor_margins)), -math.inf),
    )


def switched_loads(trial, transitions, order):
    active = [p.active(0) for p in transitions["exact"]]
    switches = sorted((x, j, enter) for j, rows in enumerate(transitions["events"]) for x, enter in rows)
    moments = np.zeros(9)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    peaks = np.zeros(9)
    start = 0.0
    for end, idx, status in [*switches, (1.0, None, None)]:

        def load(s):
            xyz, rot = trial.pose(s * trial.dt)
            # Recompute the constrained support witness only on certified active pads.
            arms = np.array([rot @ minimum(rot[2], p) if a else np.zeros(3) for p, a in zip(PADS, active)])
            f = np.array([K * max(0.0, -xyz[2] - v[2]) if a else 0.0 for a, v in zip(active, arms)])
            m = np.array([arms[:, 1] @ f, -arms[:, 0] @ f, 0.0])
            return np.r_[sum(f), m, -m - np.cross(xyz, [0.0, 0.0, sum(f)]), f]

        for t, w in zip(nodes, weights):
            sample = load((start + end) / 2 + t * (end - start) / 2)
            moments += w * (end - start) * trial.dt / 2 * sample
        grid = np.linspace(start, end, 33)
        vals = np.abs([load(s) for s in grid])
        peaks = np.maximum(peaks, np.max(vals, axis=0))
        for j in range(len(peaks)):
            for i in range(1, len(grid) - 1):
                if vals[i - 1, j] < vals[i, j] and vals[i + 1, j] <= vals[i, j]:
                    result = minimize_scalar(
                        lambda t: -abs(load(t)[j]),
                        bounds=(grid[i - 1], grid[i + 1]),
                        method="bounded",
                        options={"xatol": 1e-14},
                    )
                    peaks[j] = max(peaks[j], -result.fun)
        if idx is not None:
            active[idx] = status
        start = end
    return dict(
        force_impulse_Ns=moments[0],
        body_J_Nms=moments[1:4].tolist(),
        floor_J_Nms=moments[4:7].tolist(),
        peak_Fz_N=peaks[0],
        peak_abs_body_M_Nm=peaks[1:4].tolist(),
        peak_abs_floor_M_Nm=peaks[4:7].tolist(),
        pad_impulses_Ns=moments[7:].tolist(),
        peak_pad_forces_N=peaks[7:].tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dynamics", "chen", "strata", "work", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--slabs", type=int, default=16)
    args = parser.parse_args()
    if args.slabs < 1:
        raise ValueError("positive slab count required")
    args.work.mkdir(parents=True, exist_ok=True)
    path = args.work / "trial.txt"
    subprocess.run([args.dynamics, "1", "endpoint", "1e-6", ".00025", path], capture_output=True, check=True)
    data = np.loadtxt(path)
    trial = Trial(data)
    n = args.slabs
    start = perf_counter()
    exact = [ExactPad(trial, p) for p in PADS]
    feature_prepare = perf_counter() - start
    start = perf_counter()
    full = [p.changes(Q(0), Q(1)) for p in exact]
    feature_solve = perf_counter() - start
    if list(map(len, full)) != [0, 2] or not exact[0].active(0):
        raise ValueError("unexpected trial event pattern")
    trig = (
        Rotation.from_quat([*data[1, 5:8], data[1, 4]])
        * Rotation.from_quat([*data[0, 5:8], data[0, 4]]).inv()
    )
    report = dict(
        trial_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        trial_states=data.tolist(),
        translation_delta_m=(data[1, 1:4] - data[0, 1:4]).tolist(),
        relative_rotvec_world_rad=trig.as_rotvec().tolist(),
        reference_event_times_s=[[t * trial.dt for t, _ in rows] for rows in full],
        slabs=n,
        upstream_revision="b70aa3e95ab4f75d2166df7e0cbe52b64515a3cb",
        tdib_width=0.20,
        timeout_s=1.0,
        native_budget_per_slab=600,
        force_law_stiffness_N_m=K,
        raw={},
        methods={},
    )
    report["binary_sha256"] = {
        key: hashlib.sha256(getattr(args, key).read_bytes()).hexdigest()
        for key in ("dynamics", "chen", "strata")
    }
    report["reference_endpoint_sign_changes"] = {
        str(count): [
            sum(bool(p.active(Q(i, count))) != bool(p.active(Q(i + 1, count))) for i in range(count))
            for p in exact
        ]
        for count in (1, n)
    }
    start = perf_counter()
    full_response = switched_loads(trial, dict(exact=exact, events=full), 32)
    report["methods"]["feature_polynomials"] = dict(
        prepare_s=feature_prepare,
        verification_s=feature_solve,
        loads_s=perf_counter() - start,
        polynomial_counts=[len(p.events) for p in exact],
        polynomial_maximum_degrees=[int(max(f.degree() for f in p.events)) for p in exact],
        events_s=report["reference_event_times_s"],
        loads=full_response,
    )
    raw = {name: [] for name in ("chen", "strata")}
    for i, info in enumerate(PADS):
        polys = triangle_poles(info)
        started = perf_counter()
        st, prep = native_cover(args.strata, path, info, n, 600)
        st_wall = perf_counter() - started
        started = perf_counter()
        ch, rounded, floor_margin = chen_cover(args.chen, trial, exact[i], polys, n, 0.20, 1.0)
        ch_wall = perf_counter() - started
        raw["strata"].append(st)
        raw["chen"].append(ch)
        report["raw"][str(i)] = dict(
            chen=ch,
            strata=st,
            native_prepare_s=prep,
            native_process_s=st_wall,
            chen_processes_and_setup_s=ch_wall,
            triangles=len(polys),
            chord_path_L1_deviation_m=trial.chord_bound([p for patch in polys for p in patch], n),
            endpoint_roundoff_L1_m=rounded,
            certified_floor_rim_clearance_m=floor_margin,
        )
    for name, by_pad in raw.items():
        found = [[], []]
        raw_hits = raw_event_slabs = negative_checks = fallback_events = solver_hits = 0
        raw_offsets = []
        verification_slabs = verification_calls = 0
        checked_duration = 0.0
        start = perf_counter()
        for j, table in enumerate(by_pad):
            for i, row in enumerate(table):
                if row["possible"]:
                    raw_hits += 1
                # Native negatives cover the continuous Hermite motion. Chen
                # negatives on linear chords require original-path verification.
                if name == "chen" or row["possible"]:
                    verification_slabs += 1
                    windows = (
                        [
                            (rational(a) / rational(trial.dt), rational(b) / rational(trial.dt))
                            for a, b in row["windows_s"]
                        ]
                        if name == "strata"
                        else [(Q(i, n), Q(i + 1, n))]
                    )
                    events = []
                    for a, b in windows:
                        verification_calls += 1
                        checked_duration += float(b - a) * trial.dt
                        events.extend(exact[j].changes(a, b))
                    if not row["possible"]:
                        negative_checks += 1
                        fallback_events += len(events)
                    if events and row["possible"]:
                        raw_event_slabs += 1
                    if events and name == "chen" and row["hits"]:
                        solver_hits += 1
                        raw_offsets.extend(abs(row["earliest_raw_time_s"] - t * trial.dt) for t, _ in events)
                    if events and name == "strata" and row["boxes"] and not row["budget_exhausted"]:
                        solver_hits += 1
                    found[j].extend(events)
        verify = perf_counter() - start
        if [len(x) for x in found] != [len(x) for x in full] or any(
            abs(a - b) * trial.dt > 1e-13 or sa != sb
            for p, q in zip(found, full)
            for (a, sa), (b, sb) in zip(p, q)
        ):
            raise RuntimeError(name + " recovery missed a true event")
        start = perf_counter()
        load = switched_loads(trial, dict(exact=exact, events=found), 32)
        report["methods"][name] = dict(
            candidate_pad_slabs=raw_hits,
            actual_event_slabs_flagged=raw_event_slabs,
            actual_event_slabs_with_solver_hit=solver_hits,
            verifier_pad_slabs=verification_slabs,
            verifier_intervals=verification_calls,
            verified_pad_time_s=checked_duration,
            earliest_chen_proposal_abs_errors_s=raw_offsets,
            negative_rechecks=negative_checks,
            events_recovered_after_negative=fallback_events,
            verification_s=verify,
            loads_s=perf_counter() - start,
            events_s=[[x * trial.dt for x, _ in rows] for rows in found],
            loads=load,
        )
    chord_events = []
    for info in PADS:
        found = []
        for i in range(n):
            p = ExactPad(trial, info, (Q(i, n), Q(i + 1, n)))
            found.extend((i + s) / n * trial.dt for s, _ in p.changes(Q(0), Q(1)))
        chord_events.append(found)
    report["exact_chord_event_times_s"] = chord_events
    # On a single linear control chord every material point of the secondary
    # pad remains above the plane if its entire pad is above at both ends.
    info = PADS[1]
    coarse, rounded, clearance = chen_cover(args.chen, trial, exact[1], triangle_poles(info), 1, 0.20, 1.0)
    coarse_native, _ = native_cover(args.strata, path, info, 1, 600)
    coarse_chord = ExactPad(trial, info, (Q(0), Q(1)))
    coarse_chord_events = coarse_chord.changes(Q(0), Q(1))
    if coarse_chord_events or coarse_chord.active(Q(0)):
        raise ValueError("single secondary chord unexpectedly loaded")
    omitted = switched_loads(trial, dict(exact=exact, events=[[], []]), 32)
    report["single_20ms_slab"] = dict(
        secondary_chen=coarse[0],
        secondary_strata=coarse_native[0],
        exact_secondary_chord_changes=0,
        original_path_changes=len(full[1]),
        loads_when_secondary_omitted=omitted,
    )

    def direct(t):
        pos, rot = trial.pose(t)
        _, _, _, f, m, floor = mechanics(np.r_[pos, Rotation.from_matrix(rot).as_quat()])
        return np.r_[f[2], m, floor]

    ref, quad_error = quad_vec(
        direct,
        0,
        trial.dt,
        epsabs=1e-11,
        epsrel=1e-11,
        points=[x * trial.dt for rows in full for x, _ in rows],
    )
    for record in report["methods"].values():
        m = record["loads"]
        delta = np.r_[m["force_impulse_Ns"], m["body_J_Nms"], m["floor_J_Nms"]] - ref
        record["impulse_errors"] = [
            float(abs(delta[0])),
            float(np.linalg.norm(delta[1:4])),
            float(np.linalg.norm(delta[4:])),
        ]
        if max(record["impulse_errors"]) > 5e-5:
            raise RuntimeError("load quadrature insufficient")
    report["independent_impulses"] = ref.tolist()
    report["adaptive_quadrature_error_estimate"] = float(quad_error)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
