"""Enclose planar static torque capacity at a prescribed tangential force.

Each component is a simple CCW rational polygon with constant positive mu*p.
Components add their pressure where they overlap. Coordinates and forces must
use consistent units. The moment is about the origin of the input coordinates.
"""

from fractions import Fraction

import numpy as np
from flint import acb, arb, ctx, fmpq
from scipy.optimize import least_squares


def rational(value):
    q = Fraction(str(value))
    return fmpq(q.numerator, q.denominator)


def norm(x, y):
    return abs(acb(arb(x), arb(y)))


def approximate(q):
    return int(q.numerator) / int(q.denominator)


def check_simple(vertices):
    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def contains(a, b, c):
        return all(min(x, y) <= z <= max(x, y) for x, y, z in zip(a, b, c))

    pairs = list(zip(vertices, vertices[1:] + vertices[:1]))
    for i, (a, b) in enumerate(pairs):
        c = vertices[(i + 2) % len(vertices)]
        if a == b or (not turn(a, b, c) and (contains(a, b, c) or contains(b, c, a))):
            raise ValueError("Degenerate or backtracking polygon edge")
        for j in range(i + 2, len(pairs)):
            if i == 0 and j == len(pairs) - 1:
                continue
            c, d = pairs[j]
            s, t, u, v = turn(a, b, c), turn(a, b, d), turn(c, d, a), turn(c, d, b)
            if (s * t < 0 and u * v < 0) or any(
                not w and contains(x, y, z)
                for w, x, y, z in ((s, a, b, c), (t, a, b, d), (u, c, d, a), (v, c, d, b))
            ):
                raise ValueError("Self-intersecting polygon")


def prepare(components):
    edges = []
    mass = mx = my = fmpq(0)
    for part in components:
        vertices = [(rational(x), rational(y)) for x, y in part["vertices"]]
        density = rational(part["density"])
        if len(vertices) < 3 or density <= 0:
            raise ValueError("Expected a positive density and at least three polygon vertices")
        check_simple(vertices)
        area2 = 0
        for (x, y), (xx, yy) in zip(vertices, vertices[1:] + vertices[:1], strict=True):
            dx, dy = xx - x, yy - y
            if not (dx or dy):
                raise ValueError("Repeated polygon vertex")
            k = x * yy - y * xx
            area2 += k
            mx += density * (x + xx) * k / 6
            my += density * (y + yy) * k / 6
            edges.append((x, y, dx, dy, density))
        if area2 <= 0:
            raise ValueError("Expected simple counterclockwise polygons")
        mass += density * area2 / 2
    if not mass:
        raise ValueError("Empty contact")
    return edges, mass, (mx / mass, my / mass)


def edge_integral(z, b):
    """Mean distance to the origin along a unit edge with axial offset z."""

    def primitive(u):
        if not b:
            return arb(u * abs(u)) / 2
        return (u * norm(u, b) + b * b * arb(u / b).asinh()) / 2

    return primitive(z + 1) - primitive(z)


def boundary_result(prepared, lam):
    # J(x,y)=(-y,x). The rotation centre is c=J*lambda.
    cx, cy = -lam[1], lam[0]
    fx = fy = support = arb(0)
    for x, y, dx, dy, density in prepared[0]:
        rx, ry = x - cx, y - cy
        area = rx * dy - ry * dx
        length2 = dx * dx + dy * dy
        z = (rx * dx + ry * dy) / length2
        b = abs(area) / length2
        integral = density * arb(length2).sqrt() * edge_integral(z, b)
        fx += dx * integral
        fy += dy * integral
        support += area * integral / 3
    return fx, fy, support


def torque_bound(prepared, force, lam):
    """Feasible field and dual inequality, valid for any supplied multiplier."""
    _, mass, centre = prepared
    fx, fy, support = boundary_result(prepared, lam)
    return bounds_from_field(mass, centre, force, lam, fx, fy, support)


def bounds_from_field(mass, centre, force, lam, fx, fy, support):
    cx, cy = centre
    x, y = force
    if any(not v.is_finite() for v in (fx, fy, support)):
        raise ArithmeticError("The forward field integral is unresolved")
    defect = norm(fx - x, fy - y)
    margin = mass - norm(x, y)
    if not margin > 0:
        raise ArithmeticError("Increase precision to resolve the force margin")
    eta = min(fmpq(1), (defect / (defect + margin)).upper().fmpq())
    moment = support - lam[0] * fx - lam[1] * fy
    # Add a uniform traction to the shrunk slip traction to match force exactly.
    lower = (1 - eta) * moment + cx * (y - (1 - eta) * fy) - cy * (x - (1 - eta) * fx)
    upper = support - lam[0] * x - lam[1] * y
    return lower.lower().fmpq(), upper.upper().fmpq(), eta


def fast_boundary(prepared):
    edges, _, _ = prepared
    ox, oy, dx, dy, p = np.asarray([[approximate(v) for v in row] for row in edges]).T
    length2 = dx * dx + dy * dy
    length = np.sqrt(length2)

    def evaluate(lam):
        rx, ry = ox + lam[1], oy - lam[0]
        z = (rx * dx + ry * dy) / length2
        b = np.abs(rx * dy - ry * dx) / length2
        active = b > 0

        def primitive(t):
            value = t * np.hypot(t, b)
            value[active] += b[active] ** 2 * np.arcsinh(t[active] / b[active])
            return value / 2

        integ = p * length * (primitive(z + 1) - primitive(z))
        force = np.array([dx @ integ, dy @ integ])
        support = ((rx * dy - ry * dx) @ integ) / 3
        return force, support - lam @ force

    return evaluate


def approximate_multiplier(prepared, force):
    _, mass, centre = prepared
    evaluate = fast_boundary(prepared)
    target = np.asarray([approximate(v) for v in force])

    def residual(lam):
        return (evaluate(lam)[0] - target) / approximate(mass)

    initial = [approximate(centre[1]), -approximate(centre[0])]
    root = least_squares(residual, initial, gtol=1e-15, ftol=1e-15, xtol=1e-15)
    return [rational(v) for v in root.x]


def capacity(prepared, force, tolerance="1e-8"):
    force = tuple(map(rational, force))
    tol = rational(tolerance)
    if len(force) != 2 or tol <= 0:
        raise ValueError("Expected two force components and a positive torque tolerance")
    _, mass, (cx, cy) = prepared
    f2 = sum(v * v for v in force)
    if f2 > mass * mass:
        return {"status": "infeasible-force"}
    if f2 == mass * mass:
        moment = str(cx * force[1] - cy * force[0])
        return {"status": "certified", "maximum": [moment, moment]}
    lam = approximate_multiplier(prepared, force)
    with ctx.workprec(192):
        lo, hi, eta = torque_bound(prepared, force, lam)
    if hi < lo:
        raise ArithmeticError("Inconsistent torque certificate")
    return dict(
        status="certified" if hi - lo <= tol else "wide-enclosure",
        maximum=[str(lo), str(hi)],
        multiplier=list(map(str, lam)),
        blend=str(eta),
    )


def classify(prepared, force, applied_torque, tolerance="1e-8"):
    force = tuple(map(rational, force))
    upper = capacity(prepared, force, tolerance)
    if upper["status"] == "infeasible-force":
        return {"decision": "outside", "positive": upper}
    reverse = capacity(prepared, [-v for v in force], tolerance)
    t = rational(applied_torque)
    u0, u1 = map(rational, upper["maximum"])
    r0, r1 = map(rational, reverse["maximum"])
    if -r0 <= t <= u0:
        decision = "admissible"
    elif t < -r1 or t > u1:
        decision = "outside"
    else:
        decision = "unresolved"
    return dict(decision=decision, positive=upper, negative_force=reverse)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    config = json.loads(args.input.read_text(encoding="utf-8"), parse_float=str)
    prepared = prepare(config["components"])
    tolerance = config.get("tolerance", "1e-8")
    if "torque" in config:
        result = classify(prepared, config["force"], config["torque"], tolerance)
    else:
        result = capacity(prepared, config["force"], tolerance)
    print(json.dumps(result, indent=2))
