"""Analytical and invariance controls for the prescribed-force torque certificate."""

import argparse
import json
from fractions import Fraction as Q
from pathlib import Path

from flint import arb, ctx
from friction_cad_capacity import curve_data, forward
from friction_torque_capacity import capacity, classify, prepare, rational


def box(a, b, c, d):
    return dict(vertices=[(a, b), (c, b), (c, d), (a, d)], density=1)


def interval(d):
    return tuple(map(Q, d["maximum"]))


def run():
    rows = []
    p = prepare([box(-10, Q(-1, 4), 10, Q(1, 4))])
    for f in (Q(0), Q(1, 5), Q(1, 2), Q(4, 5), Q(19, 20), Q(99, 100)):
        d = capacity(p, [0, 10 * f])
        a, b = interval(d)
        # Exact line-traction witness and a uniform finite-width error bound.
        lower = 50 * (1 - f * f)
        assert lower <= b and a <= lower + Q(5, 4) and d["status"] == "certified"
        rows.append(
            dict(
                test="finite-strip",
                force=str(10 * f),
                independent_range=[str(lower), str(lower + Q(5, 4))],
                **d,
            )
        )
    shape = [box(-2, -1, 3, 2)]
    base = capacity(prepare(shape), [3, 4])
    lb, ub = interval(base)
    c, s = Q(3, 5), Q(4, 5)
    shifted = [
        dict(density=1, vertices=[(c * x - s * y + 7, s * x + c * y - 2) for x, y in shape[0]["vertices"]])
    ]
    f = (3 * c - 4 * s, 3 * s + 4 * c)
    m = 7 * f[1] + 2 * f[0]
    r = capacity(prepare(shifted), f)
    lo, hi = interval(r)
    assert max(lb + m, lo) <= min(ub + m, hi)
    rows.append(dict(test="rotated-translated", base=base, shift=str(m), transformed=r))
    # A linear traction is forced when the total force equals the Coulomb capacity.
    q = prepare([box(0, 0, 2, 1)])
    assert interval(capacity(q, [0, 2])) == (2, 2)
    for t, decision in ((2, "admissible"), (-2, "outside"), (2 + Q(1, 10**40), "outside")):
        assert classify(q, [0, 2], t)["decision"] == decision
    assert capacity(q, [0, 2 + Q(1, 10**40)])["status"] == "infeasible-force"
    rows.append(dict(test="saturation", force=[0, 2], unique_torque=2))
    pieces = prepare([box(-2, -1, 0, 2), box(0, -1, 3, 2)])
    l, h = interval(capacity(pieces, [3, 4]))
    assert max(l, lb) <= min(h, ub)
    rows.append(dict(test="subdivision", interval=list(map(str, (l, h)))))
    try:
        prepare([dict(density=1, vertices=[(0, 0), (3, 0), (1, 2), (1, -1)])])
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid contour was accepted")
    # Four exactly rational quadratic arcs for the unit circle.
    arc = [(1, 0, 1), (1, 1, 1), (0, 1, 2)]
    spans = []
    for _ in range(4):
        spans.append([(x, y, 0, w) for x, y, w in arc])
        arc = [(-y, x, w) for x, y, w in arc]
    data = curve_data(dict(plane=["0", "0", "1", "0"], centroid_mm=[0, 0, 0], spans=spans))
    assert data[2].overlaps(arb.pi())
    for cx, cy in [(Q(0), Q(0)), (Q(1), Q(0)), (Q(3, 5), Q(4, 5)), (Q(-4, 5), Q(3, 5))]:
        fx, fy, support = forward(data, [rational(cy), rational(-cx)])
        if not (cx or cy):
            ref = (arb(0), arb(0), arb(2) / 3)
        else:
            k = 8 / (3 * arb.pi())
            ref = (rational(cy) * k, -rational(cx) * k, 32 / (9 * arb.pi()))
        for value, true in zip((fx, fy, support), ref):
            assert value.overlaps(true) and value.rad() < arb("1e-15")
        rows.append(
            dict(
                test="exact-disk-forward",
                centre=list(map(str, (cx, cy))),
                computed=list(map(str, (fx, fy, support))),
                analytic=list(map(str, ref)),
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with ctx.workprec(192):
        rows = run()
    args.output.write_text(json.dumps(rows, indent=1) + "\n")
