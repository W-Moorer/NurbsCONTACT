"""Analytic tilt rates of the nominal three-hole QuaHOG bracket at first contact."""

import argparse
import hashlib
from fractions import Fraction
from pathlib import Path

from flint import acb, acb_poly, arb, ctx, fmpq, fmpq_poly


SOURCE_SHA256 = "d8c603c5bbf653a5e42ea31e4b61a1496f236a34ec5129d247074ec6d70571a0"


def bezier_polynomial(values):
    start, middle, end = values
    return fmpq_poly([start, 2 * (middle - start), start - 2 * middle + end])


def integrate_ratio(numerator, denominator):
    num, den = acb_poly(numerator), acb_poly(denominator)
    return acb.integral(lambda t, analytic: num(t) / den(t), 0, 1,
                        abs_tol=arb("1e-32")).real


def outer_controls(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected the published l_bracket.spline file from QuaHOG.")
    outer = raw.decode("ascii").split("CONTROL POINTS", 1)[1].split("KNOT VECTOR", 1)[0]
    points = []
    for row in outer.strip().splitlines():
        xyz = [Fraction(s) for s in row.split()]
        points.append([fmpq(c.numerator, c.denominator) for c in xyz])
    return points


def bracket_moments(points):
    # Independent Green primitives for area and the first moment integral of y.
    area_y, moment_y, area_x, moment_x = (arb(0) for _ in range(4))
    for start in range(0, len(points) - 2, 2):
        span = points[start:start + 3]
        x = bezier_polynomial([px * w for px, py, w in span])
        y = bezier_polynomial([py * w for px, py, w in span])
        w = bezier_polynomial([w for px, py, w in span])
        dx = x.derivative() * w - x * w.derivative()
        dy = y.derivative() * w - y * w.derivative()
        area_y += integrate_ratio(x * dy, w**3)
        moment_y += integrate_ratio(x * y * dy, w**4)
        area_x -= integrate_ratio(y * dx, w**3)
        moment_x -= integrate_ratio(y**2 * dx, w**4) / 2
    # The rounded outer endpoints differ in x at y=-2; close with a straight edge.
    closing_dx = arb(points[0][0] - points[-1][0])
    area_x += 2 * closing_dx
    moment_x -= 2 * closing_dx
    if not area_x.overlaps(area_y) or not moment_x.overlaps(moment_y):
        raise ArithmeticError("Independent boundary primitives disagree.")
    hole_area = arb.pi() / 16
    return area_y - 3 * hole_area, moment_y - arb(3) / 2 * hole_area


def positive_rate(h):
    radius, offset = arb(1) / 4, h - arb(3) / 2
    if offset <= -radius:
        disk = -arb.pi() * radius**2 * offset
    elif offset >= radius:
        disk = arb(0)
    else:
        chord = (radius**2 - offset**2).sqrt()
        cap = radius**2 * (offset / radius).acos() - offset * chord
        disk = 2 * chord**3 / 3 - offset * cap
    return 3 * (2 - h)**2 / 2 - 2 * disk


def save_figure(path, points, area, moment):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Circle

    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
    fig, (geometry, rates) = plt.subplots(
        1, 2, figsize=(8.1, 3.6), width_ratios=(1, 1.6), layout="constrained"
    )
    t = np.linspace(0, 1, 81)
    bernstein = np.column_stack(((1 - t)**2, 2 * t * (1 - t), t**2))
    coords = np.array([[float(arb(v)) for v in row] for row in points])
    boundary = []
    for start in range(0, len(points) - 2, 2):
        span = coords[start:start + 3]
        weights = bernstein * span[:, 2]
        boundary.extend((weights @ span[:, :2]) / weights.sum(axis=1)[:, None])
    xs, ys = np.array(boundary).T
    geometry.fill(xs, ys, color="#dbe6e9")
    geometry.fill_between([-1, 2], 1.5, 2, color="#f3d6ac")
    geometry.plot(xs, ys, color="#253e49", lw=1.2)
    for center in ((-.5, 1.5), (1.5, 1.5), (-.5, -1.5)):
        geometry.add_patch(Circle(center, .25, ec="#253e49", fc="white", lw=1))
    geometry.axhline(1.5, color="#77441e", ls="--", lw=1)
    geometry.set(aspect="equal", xlabel="x", ylabel="y", title="Tilt axis at h = 1.5",
                 xticks=[-1, 0, 1, 2], yticks=[-2, -1, 0, 1, 2])

    heights = np.linspace(1, 2, 241)
    right = np.array([float(positive_rate(arb(float(h)))) for h in heights])
    left = float(moment) - heights * float(area) - right
    rates.plot(heights, right, label="Right derivative", color="#965414", lw=2)
    rates.plot(heights, left, label="Left derivative", color="#235774", lw=2)
    rates.plot(heights, (right + left) / 2, label="Best shared slope", color="#50585c",
               lw=1.5, ls="--")
    rates.axvline(1.5, color="#9ea4a7", lw=0.8)
    rates.set(xlabel="Tilt-axis height h", ylabel="Overlap-volume rate (length³/rad)",
              title="Two rates at the same contact pose", xlim=(1, 2))
    rates.legend(loc="lower left", frameon=False, fontsize=9)
    for ax in (geometry, rates):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spline", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    ctx.prec = 160
    points = outer_controls(args.spline)
    area, moment = bracket_moments(points)
    print(f"Area = {area}\nFirst moment of y = {moment}")
    for h in (arb(1), arb(9) / 8, arb(3) / 2, arb(13) / 8, arb(447) / 256, arb(2)):
        right = positive_rate(h)
        left = moment - h * area - right
        loss = (right - left) / 2
        if not all(value.is_finite() and value.rad() < arb("1e-24")
                   for value in (area, moment, left, right, loss)):
            raise ArithmeticError("The result lacks a sufficiently narrow enclosure.")
        print(f"h={h}, left={left}, right={right}, single-slope loss={loss}")
    # Independent cap enclosure from cross-sectional widths near the upper tangency.
    delta = arb(1) / 256
    h = arb(7) / 4 - delta
    factor = arb(16) / 15 * delta**2 * delta.sqrt()
    lower = factor * (arb(1) / 2 - delta).sqrt()
    upper = factor * (arb(1) / 2).sqrt()
    cap_error = 3 * (2 - h)**2 / 2 - positive_rate(h)
    if not lower < cap_error < upper < arb("1e-6"):
        raise ArithmeticError("The independent two-cap error bound failed.")
    print(f"Two omitted cap moments at h=447/256: {cap_error}; upper bound: {upper}")
    if args.figure:
        save_figure(args.figure, points, area, moment)


if __name__ == "__main__":
    main()
