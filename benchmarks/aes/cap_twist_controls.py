"""Analytic, rational-polygon, and frame-covariance checks for the directional cap formula."""

import argparse
from fractions import Fraction as Q
import json
from pathlib import Path

import flint
from flint import arb

from cap_twist_integral import cap_jump, cross, dot
from paper_quadrature_comparison import exact


def ring(r):
    pts = [(r, 0, 1), (r, r, 1), (0, r, 2)]
    arcs = []
    for _ in range(4):
        arcs.append([[x, y, 0, w] for x, y, w in pts])
        pts = [(-y, x, w) for x, y, w in pts]
    return arcs


def polygon(points):
    return [[[x, y, 0, 1], [u, v, 0, 1]] for (x, y), (u, v) in zip(points, points[1:] + points[:1])]


def affine_moment(points, field):
    if not points:
        return Q(0)
    c = field((0, 0))
    return sum(
        Q(p[0] * q[1] - p[1] * q[0], 6) * (c + field(p) + field(q))
        for p, q in zip(points, points[1:] + points[:1])
    )


def exact_clip(points, field):
    clipped = []
    for p, q in zip(points, points[1:] + points[:1]):
        u, v = field(p), field(q)
        if (u < 0 < v) or (v < 0 < u):
            t = Q(u, u - v)
            clipped.append(tuple(x + t * (y - x) for x, y in zip(p, q)))
        if v >= 0:
            clipped.append(q)
    return 2 * affine_moment(clipped, field) - affine_moment(points, field)


def run():
    shell = [(0, 0), (6, 0), (6, 5), (4, 5), (4, 2), (2, 2), (2, 5), (0, 5)]
    hole = [(Q(1, 2), 1), (Q(1, 2), 2), (1, 2), (1, 1)]
    separate = [(8, 0), (10, 0), (10, 3), (8, 3)]
    rings = [shell, hole, separate]
    p0 = [Q(1, 3), Q(1, 5), Q(2)]
    rows = []
    for w in ([1, 0, 0], [0, -1, 0], [Q(4, 5), Q(3, 5), Q(1, 7)], [0, 0, 0]):
        for v in ([0, 0, 0], [1, 2, Q(7, 3)]):

            def field(x):
                return v[2] + w[0] * (x[1] - p0[1]) - w[1] * (x[0] - p0[0])

            ref = sum(exact_clip(loop, field) for loop in rings)
            rows.append(
                (
                    "concave-holed-and-disconnected",
                    sum((polygon(r) for r in rings), []),
                    p0,
                    v,
                    w,
                    arb(exact(ref)),
                )
            )
    ann = ring(2) + [a[::-1] for a in ring(1)[::-1]]
    rows.extend(
        [
            ("rational-annulus", ann, [0, 0, 0], [0, 0, 0], [1, 0, 0], arb(28) / 3),
            ("tangent-at-endpoints", ring(1), [0, 0, 0], [0, 0, 1], [1, 0, 0], arb.pi()),
            ("constant", ann, [0, 0, 0], [0, 0, -2], [0, 0, 1], 6 * arb.pi()),
        ]
    )
    report = []
    for axis in ((1, 0), (Q(3, 5), Q(4, 5)), (Q(5, 13), Q(-12, 13))):
        co, si = axis

        def rotate(x):
            return [co * x[0] + si * x[2], x[1], -si * x[0] + co * x[2]]

        shift = [-2, 4, Q(1, 3)]

        def point(x):
            return [a + b for a, b in zip(rotate(x), shift)]

        n = rotate([0, 0, 1])
        k = max(range(3), key=lambda j: abs(n[j]))
        for name, arcs, p, v, w, ref in rows:
            spans = [[[*point(c[:3]), c[3]] for c in arc] for arc in arcs]
            if n[k] < 0:
                spans = [a[::-1] for a in spans]
            cap = dict(plane=[str(x) for x in [*n, -dot(n, shift)]], spans=spans)
            value, roots = cap_jump(cap, point(p), rotate(v), rotate(w))
            if not value.overlaps(ref):
                raise ArithmeticError(f"Lost exact reference {name}, {axis}: {value}, {ref}")
            report.append(
                dict(
                    case=name,
                    rotation=[str(x) for x in axis],
                    translation=[str(x) for x in v],
                    omega=[str(x) for x in w],
                    roots=roots,
                    reference=str(ref),
                    enclosure=[str(value.lower().fmpq()), str(value.upper().fmpq())],
                )
            )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    flint.ctx.prec = 192
    args.output.write_text(json.dumps(run(), indent=1, allow_nan=False) + "\n", encoding="utf8")
