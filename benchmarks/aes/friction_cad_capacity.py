"""Torque certificate on one horizontal planar contact patch with rational boundary."""

import argparse
import json
from pathlib import Path

import numpy as np
from flint import acb, acb_poly, arb, arb_poly, ctx, fmpq
from scipy.optimize import least_squares

from cap_twist_integral import rational_integral, sign_intervals
from friction_torque_capacity import approximate, bounds_from_field, rational
from paper_quadrature_comparison import exact, power


def curve_data(cap):
    if tuple(map(rational, cap["plane"][:2])) != (0, 0):
        raise ValueError("Expected a planar patch in a horizontal Cartesian frame")
    origin = [exact(v) for v in cap["centroid_mm"][:2]]
    spans = []
    a = mx = my = arb(0)
    for arc in cap["spans"]:
        weights = [exact(v[3]) for v in arc]
        if min(weights) <= 0:
            raise ValueError("Positive rational weights required")
        w = power(weights)
        x, y = [power([(exact(v[k]) - origin[k]) * h for v, h in zip(arc, weights)]) for k in range(2)]
        dx, dy = [g.derivative() * w - g * w.derivative() for g in (x, y)]
        a += rational_integral((x * y.derivative() - y * x.derivative()) / 2, w, 2, 0, 1)
        mx += rational_integral(x * x * dy / 2, w, 4, 0, 1)
        my -= rational_integral(y * y * dx / 2, w, 4, 0, 1)
        spans.append((x, y, w, dx, dy, min(weights)))
    if not a > 0:
        raise ValueError("Expected a positively oriented patch")
    return spans, origin, a, (mx / a, my / a)


def forward(data, lam):
    spans, _, area, _ = data
    totals = [arb(0) for _ in range(3)]
    for x, y, w, dx, dy, minw in spans:
        u, v = x + lam[1] * w, y - lam[0] * w
        g = u.gcd(v)
        if not g:
            continue
        u1, v1 = u // g, v // g
        rad = u1 * u1 + v1 * v1
        rr, den = acb_poly(rad), acb_poly(w**3)
        # Remove shared polynomial zeros before taking a complex square root.
        # A zero-radius edge speed then only changes the sign of g(t).
        windows, _ = sign_intervals(g, [-1, 1]) if len(g) > 1 else ([], 0)
        segs = []
        start = fmpq(0)
        for lo, hi in [*windows, (fmpq(1), fmpq(1))]:
            if start < lo:
                segs.append((start, lo, 1 if g((start + lo) / 2) > 0 else -1))
            if lo < hi:
                segs.append((lo, hi, 0))
            start = hi
        for i, poly in enumerate((dx, dy, (u * v.derivative() - v * u.derivative()) / 3)):
            if not poly:
                continue
            num = acb_poly(g * poly)
            for lo, hi, sign in segs:
                if sign:

                    def integrand(t, analytic):
                        return num(t) * rr(t).sqrt(analytic=analytic) / den(t)

                    val = acb.integral(
                        integrand, arb(lo), arb(hi), abs_tol=arb("1e-24"), rel_tol=arb("1e-22")
                    )
                    if not val.is_finite() or not val.imag.contains(0):
                        raise ArithmeticError("Unresolved curved-edge integral")
                    totals[i] += sign * val.real
                else:
                    t = arb(lo).union(arb(hi))
                    bound = abs(arb_poly(g * poly)(t)) * abs(arb_poly(rad)(t)).upper().sqrt() / minw**3
                    totals[i] += arb(0, bound.upper() * (hi - lo))
    # Normalized to unit Coulomb force budget.
    return [v / area for v in totals]


def floating(data, order):
    spans, _, area, _ = data
    t, weight = np.polynomial.legendre.leggauss(order)
    t, weight = (t + 1) / 2, weight / (2 * float(area))
    rows = []
    for x, y, w, dx, dy, _ in spans:

        def vals(poly):
            return np.polynomial.polynomial.polyval(t, [approximate(v) for v in poly.coeffs()] or [0])

        den = vals(w)
        rows.append([vals(x) / den, vals(y) / den, weight * vals(dx) / den**2, weight * vals(dy) / den**2])
    x, y, dx, dy = np.concatenate(rows, axis=1)

    def evaluate(lam):
        a, b = x + lam[1], y - lam[0]
        d = np.hypot(a, b)
        return np.array([d @ dx, d @ dy]), (d @ (a * dy - b * dx)) / 3

    return evaluate


def solve(data, force, tolerance="1e-8"):
    force = tuple(map(rational, force))
    target = np.array(list(map(approximate, force)))
    if sum(v * v for v in force) >= 1:
        raise ValueError("This curved-patch benchmark uses interior normalized forces")
    initial = [float(data[3][1]), -float(data[3][0])]
    for order in (32, 96, 256):
        evaluate = floating(data, order)
        root = least_squares(lambda l: evaluate(l)[0] - target, initial, gtol=1e-15, ftol=1e-15, xtol=1e-15)
        lam = [rational(v) for v in root.x]
        fx, fy, s = forward(data, lam)
        lo, hi, eta = bounds_from_field(fmpq(1), data[3], force, lam, fx, fy, s)
        if hi - lo <= rational(tolerance):
            break
        initial = root.x
    if hi < lo:
        raise ArithmeticError("Inconsistent interval")
    return dict(
        status="certified" if hi - lo <= rational(tolerance) else "wide-enclosure",
        force=list(map(str, force)),
        maximum=list(map(str, (lo, hi))),
        multiplier=list(map(str, lam)),
        blend=str(eta),
        seed_gauss_order=order,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    d = json.loads(args.input.read_text(encoding="utf-8"))
    cap = max(d["caps"], key=lambda c: c["native_area_mm2"])
    with ctx.workprec(192):
        data = curve_data(cap)
        rows = [solve(data, f) for f in ((0, 0), (0, "4/5"), ("4/5", 0), ("12/25", "16/25"))]
    args.output.write_text(
        json.dumps(
            dict(
                case=d["case"],
                cap=d["caps"].index(cap),
                origin=list(map(str, data[1])),
                area_mm2=str(data[2]),
                normalized_force_N=1,
                rows=rows,
            ),
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
