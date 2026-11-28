"""Replay prescribed-force capacities against the 2024 authors' steady Coulomb solver."""

import argparse
import json
import subprocess
import sys
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import least_squares

from friction_torque_capacity import approximate, capacity, classify, fast_boundary, prepare, rational


CASES = {
    "square": [(-10, -10, 10, 10, 1)],
    "strip": [(-10, -0.25, 10, 0.25, 1)],
    "square-frame": [(-10, -10, 10, -4, 1), (-10, 4, 10, 10, 1), (-10, -4, -4, 4, 1), (4, -4, 10, 4, 1)],
    "two-pads": [(-10, -4, -5, 4, 1), (5, -4, 10, 4, 1)],
    "unequal-pads": [(-9, -3, -5, 1, 2), (2, 3, 8, 6, 1)],
}
REVISION = "f4c23f2fa882bd85c1a7c443cd03e51cb6ad35db"


def patches(name):
    rectangles = CASES[name]
    total = sum((x1 - x0) * (y1 - y0) * p for x0, y0, x1, y1, p in rectangles)
    return [
        dict(vertices=[(a, b), (c, b), (c, d), (a, d)], density=str(Fraction(10 * p) / Fraction(total)))
        for a, b, c, d, p in rectangles
    ]


def author_solver(name, n, backend="python", *, rectangles=None):
    # Coordinates inside the author code are metres. Supply exact cell masses for
    # the same continuous rectangular patches, including partially covered cells.
    h = 20 / n
    lo = np.arange(n) * h - 10
    rectangles = CASES[name] if rectangles is None else rectangles

    def pressure(shape, fn):
        values = np.zeros(shape)
        for a, b, c, d, p in rectangles:
            dx = np.maximum(0, np.minimum(lo + h, c) - np.maximum(lo, a))
            dy = np.maximum(0, np.minimum(lo + h, d) - np.maximum(lo, b))
            values += p * dy[::-1, None] * dx[None, :]
        return values

    size = h / 1000
    if backend == "cached":
        mass = pressure((n, n), 10)
        mass *= 10 / mass.sum()
        x, y = np.meshgrid(lo + h / 2, (lo + h / 2)[::-1])
        active = mass > 0
        x, y, mass = x[active], y[active], mass[active]

        def field(cx, cy):
            vx, vy = cy - y, x - cx
            r = np.hypot(vx, vy)
            scale = np.divide(mass, r, out=np.zeros_like(r), where=r > 0)
            return np.array([scale @ vx, scale @ vy, scale @ (x * vy - y * vx)])

        @lru_cache(maxsize=None)
        def corner(ix, iy):
            return field(ix * h - 10, iy * h - 10)

        def evaluate(lam):
            cx, cy = -lam[1], lam[0]
            rx, ry = (cx + 10) / h, (cy + 10) / h
            ix, iy = int(rx), int(ry)
            if 0 <= ix < n and 0 <= iy < n:
                a, b = rx - ix, ry - iy
                v = (1 - b) * ((1 - a) * corner(ix, iy) + a * corner(ix + 1, iy)) + b * (
                    (1 - a) * corner(ix, iy + 1) + a * corner(ix + 1, iy + 1)
                )
            else:
                v = field(cx, cy)
            return v[:2], v[2]

        return evaluate
    if backend == "native":
        from FrictionModelCPPClass import DistributedFrictionModel

        model = DistributedFrictionModel()
        model.init([n, n, size, 1, 1, 1e-3, 2, 1e6, 800, 0, 1e-4, 0.9, False, False, True], "Square", 10)
        model.update_surface(pressure((n, n), 10).ravel().tolist(), "matched", 10)

        def evaluate(lam):
            r = model.step([lam[0] / 1000, lam[1] / 1000, 1.0])
            return -np.array(r[:2]), -1000 * r[2]

        return evaluate
    from frictionModels.frictionModel import DistributedFrictionModel
    from surfaces.surfaces import PObject

    model = DistributedFrictionModel(
        dict(
            grid_shape=(n, n),
            grid_size=size,
            mu_c=1,
            mu_s=1,
            v_s=1e-3,
            alpha=2,
            s0=1e6,
            s1=800,
            s2=0,
            dt=1e-4,
            stability=False,
            elasto_plastic=False,
            z_ba_ratio=0.9,
            steady_state=True,
        )
    )
    model.update_p_x_y(PObject(size, (n, n), pressure, fn=10))

    def evaluate(lam):
        r = model.step(dict(x=lam[0] / 1000, y=lam[1] / 1000, tau=1))
        return -np.array([r["x"], r["y"]]), -1000 * r["tau"]

    return evaluate


def inverse(evaluate, target, initial):
    def residual(lam):
        return (evaluate(lam)[0] - target) / 10

    root = least_squares(residual, initial, gtol=1e-14, xtol=1e-14, ftol=1e-14)
    f, m = evaluate(root.x)
    return dict(moment=float(m), force_error=float(np.linalg.norm(f - target)), multiplier=root.x.tolist())


def polar_check(prepared, lam):
    # Signed triangles from the instantaneous centre to each edge. The radial
    # integrals are elementary; integrate angular contributions independently.
    cx, cy = -lam[1], lam[0]
    result = np.zeros(3)
    for row in prepared[0]:
        x, y, dx, dy, density = map(approximate, row)
        rx, ry = x - cx, y - cy
        jac = rx * dy - ry * dx
        if jac == 0:
            continue

        def integrand(t):
            a, b = rx + t * dx, ry + t * dy
            r = np.hypot(a, b)
            return jac * density * np.array([-b / (2 * r), a / (2 * r), r / 3])

        t = -(rx * dx + ry * dy) / (dx * dx + dy * dy)
        result += quad_vec(integrand, 0, 1, epsabs=1e-12, epsrel=2e-13, points=[t] if 0 < t < 1 else [])[0]
    return result[:2], result[2] + cx * result[1] - cy * result[0]


def timed(call, repeats):
    samples = []
    for _ in range(repeats):
        t = perf_counter_ns()
        value = call()
        samples.append(perf_counter_ns() - t)
    return value, samples


def run(name, grids, repeats):
    geometry = patches(name)
    prepared = prepare(geometry)
    loads = [(0, 0), (0, 5), (5, 0), (0, 8), (8, 0), (4.8, 6.4), (-4.8, 6.4), (0, 9.5), (9.5, 0)]
    centre = list(map(approximate, prepared[2]))
    initial = [centre[1], -centre[0]]
    solvers = {}
    setups = {}
    for n in grids:
        solvers[n], setups[n] = timed(lambda: author_solver(name, n), 1)
    nominal = fast_boundary(prepared)
    rows = []
    for force in loads:
        target = np.array(force)
        certified, t = timed(lambda: capacity(prepared, force), repeats)
        assert certified["status"] == "certified"
        lo, hi = map(lambda x: float(Fraction(x)), certified["maximum"])
        lam = np.asarray([float(Fraction(x)) for x in certified["multiplier"]])
        check_f, check_m = polar_check(prepared, lam)
        assert np.linalg.norm(check_f - target) < 1e-8 and abs(check_m - (lo + hi) / 2) < 1e-8
        direct, direct_time = timed(lambda: inverse(nominal, target, initial), repeats)
        controls = {}
        for n, solver in solvers.items():
            value, elapsed = timed(lambda: inverse(solver, target, initial), repeats)
            controls[n] = dict(**value, times_ns=elapsed)
        rows.append(
            dict(
                force=force,
                certificate=certified,
                times_ns=t,
                polar_force=check_f.tolist(),
                polar_moment=check_m,
                floating_boundary=dict(**direct, times_ns=direct_time),
                author_grid=controls,
            )
        )
    # The ellipsoid calibration receives the continuum pure-spin moment. This is
    # a valid principal torque calibration for the centrally symmetric examples.
    if name != "unequal-pads":
        pure = rows[0]["polar_moment"]
        for row in rows:
            row["axis_calibrated_ellipsoid"] = pure * np.sqrt(1 - np.dot(row["force"], row["force"]) / 100)
    decisions = []
    if name == "strip":
        for f in [(0, 8), (8, 0)]:
            for m in [25, 32]:
                decisions.append(dict(force=f, moment=m, **classify(prepared, f, m)))
    return dict(
        case=name,
        components=geometry,
        units=["mm", "N", "N mm"],
        author_revision=REVISION,
        author_setup_ns=setups,
        rows=rows,
        decisions=decisions,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("authors", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grids", type=int, nargs="+", default=[21, 51, 101])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--native", action="store_true", help="Time the compiled authors' solver against existing rows"
    )
    parser.add_argument(
        "--cached", action="store_true", help="Replay steady Coulomb Eq. (21) with cached corners"
    )
    args = parser.parse_args()
    if (
        subprocess.check_output(["git", "-C", str(args.authors), "rev-parse", "HEAD"], text=True).strip()
        != REVISION
    ):
        raise ValueError("Unexpected author revision")
    sys.path.insert(0, str(args.authors.resolve()))
    if args.native or args.cached:
        result = json.loads(args.output.read_text(encoding="utf-8"))
        if result["case"] != args.case or result["author_revision"] != REVISION:
            raise ValueError("Mismatched archived pressure problem")
        centre = list(map(approximate, prepare(patches(args.case))[2]))
        backend = "native" if args.native else "cached"
        key = "author_cpp" if args.native else "cached_grid"
        result[backend + "_setup_ns"] = {}
        for n in args.grids:
            solver, setup = timed(lambda: author_solver(args.case, n, backend), 1)
            result[backend + "_setup_ns"][n] = setup
            for row in result["rows"]:
                target = np.array(row["force"])
                value, elapsed = timed(lambda: inverse(solver, target, [centre[1], -centre[0]]), args.repeats)
                row.setdefault(key, {})[n] = dict(**value, times_ns=elapsed)
    else:
        result = run(args.case, args.grids, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
