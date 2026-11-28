"""Enclose signed pressure area and moment integrals of supplied rational Bézier arcs."""

from collections import Counter
from fractions import Fraction as Q
from math import comb, inf, isqrt, nextafter
from statistics import mean


def mul(a, b):
    """Product in the Bernstein basis on [0,1]."""
    m, n = len(a) - 1, len(b) - 1
    return [sum(comb(m, i) * comb(n, k-i) * a[i] * b[k-i]
                for i in range(max(0, k-n), min(m, k)+1)) / comb(m+n, k)
            for k in range(m+n+1)]


def diff(a, b):
    return [x-y for x, y in zip(a, b, strict=True)]


def derivative(a):
    return [(len(a)-1)*(y-x) for x, y in zip(a, a[1:])]


def bisect(coeff):
    levels = [coeff]
    while len(levels[-1]) > 1:
        row = levels[-1]
        levels.append([(x+y)/2 for x, y in zip(row, row[1:])])
    return [r[0] for r in levels], [r[-1] for r in reversed(levels)]


def rational_integral(num, den, tol, depth):
    """Exact rational endpoints. Returning at the depth cap preserves enclosure."""
    low, high = min(den), max(den)
    if low <= 0:
        raise ValueError("Expected strictly positive denominator coefficients")
    if low == high:
        val = mean(num)/low
        return val, val, 1
    basis = [comb(len(den)-1, j) for j in range(len(den))]
    mid = sum(c*v for c, v in zip(basis, num))/sum(c*v for c, v in zip(basis, den))
    start, end = num[0]/den[0], num[-1]/den[-1]
    fit = [start, 2*mid-(start+end)/2, end]
    residual = diff(mul(num, [Q(1)]*3), mul(den, fit))
    center = mean(fit) + mean(residual)*(1/low+1/high)/2
    error = mean([abs(c) for c in residual])*(1/low-1/high)/2
    if error <= tol or depth == 0:
        return center-error, center+error, 1
    nl, nr = bisect(num)
    dl, dr = bisect(den)
    left = rational_integral(nl, dl, tol, depth-1)
    right = rational_integral(nr, dr, tol, depth-1)
    return (left[0]+right[0])/2, (left[1]+right[1])/2, left[2]+right[2]


def arc_integrals(poles, origin, tolerances, depth):
    if len(poles) < 2 or len(origin) != 3 or len(tolerances) != 6 or depth < 0:
        raise ValueError("Invalid arc or integration settings")
    if any(len(p) != 4 or p[3] <= 0 for p in poles) or any(t < 0 for t in tolerances):
        raise ValueError("Expected positive weights and nonnegative tolerances")
    weights = [Q(p[3]) for p in poles]
    xyz = [[(Q(p[j])-Q(origin[j]))*w for p, w in zip(poles, weights)] for j in range(3)]
    dx = [derivative(x) for x in xyz]
    dw = derivative(weights)
    w2 = mul(weights, weights)
    w4 = mul(w2, w2)
    squared = [sum(terms) for terms in zip(*(mul(x, x) for x in xyz))]
    area = [diff(mul(xyz[(j+1)%3], dx[(j+2)%3]), mul(xyz[(j+2)%3], dx[(j+1)%3])) for j in range(3)]
    moment = [mul(squared, diff(mul(x, dw), mul(d, weights))) for x, d in zip(xyz, dx)]
    result = []
    for num, den, tol in zip(area+moment, [w2]*3+[w4]*3, tolerances):
        # Multiply by the degree-one representation of 1 to match denominator degree.
        elevated = mul(num, [Q(1), Q(1)])
        lo, hi, leaves = rational_integral(elevated, den, 2*tol, depth)
        result.append((lo/2, hi/2, leaves))
    return result


def root_bound(x, bits=96):
    """Bracket a nonnegative rational square root on a binary grid."""
    if x < 0:
        raise ValueError("Negative squared norm")
    if x == 0:
        return Q(0), Q(0)
    if x < Q(1, 1 << (2*bits)):
        # Keep a positive lower bound even when the input length unit is very small.
        bits += (x.denominator.bit_length()-x.numerator.bit_length()+2)//2
    scale = 1 << bits
    q = isqrt((x.numerator*scale*scale)//x.denominator)
    lo = Q(q, scale)
    return lo, lo if lo*lo == x else Q(q+1, scale)


def normalized(area_moment):
    area = area_moment[:3]
    low2 = sum((min(abs(lo), abs(hi)) if lo*hi > 0 else Q(0))**2 for lo, hi in area)
    high2 = sum(max(abs(lo), abs(hi))**2 for lo, hi in area)
    low, high = root_bound(low2)[0], root_bound(high2)[1]
    if low == 0:
        return None
    result = []
    for lo, hi in area_moment:
        choices = [v/n for v in (lo, hi) for n in (low, high)]
        result.append((min(choices), max(choices)))
    return result


def float_enclosure(lo, hi):
    def directed(q, sign):
        v = float(q)
        return nextafter(v, sign*inf) if sign*(Q(v)-q) < 0 else v
    return [directed(lo, -1), directed(hi, 1)]


def integrate_region(region, area_tol, moment_tol, depth=10):
    """Tolerances are absolute component radii in squared and cubed input length units."""
    if area_tol < 0 or moment_tol < 0 or depth < 0:
        raise ValueError("Invalid integration settings")
    multiplicities = Counter()
    for face in region["face_edges"]:
        for edge in face:
            if edge == 0:
                raise ValueError("Expected a signed, one-based edge index")
            multiplicities[abs(edge)] += 1 if edge > 0 else -1
    edges = region["edges"]
    ids = {edge["id"] for edge in edges}
    if len(ids) != len(edges) or ids != set(multiplicities):
        raise ValueError("Edge incidence does not match edge table")
    count = sum(abs(multiplicities[e["id"]])*len(e["spans"]) for e in edges)
    totals = [[Q(0), Q(0)] for _ in range(6)]
    leaves = 0
    for edge in edges:
        coefficient = multiplicities[edge["id"]]
        if not coefficient:
            continue
        if not edge["spans"]:
            raise ValueError("Missing curve geometry")
        tolerances = [Q(area_tol)/count]*3+[Q(moment_tol)/count]*3
        for poles in edge["spans"]:
            bounds = arc_integrals(poles, region["center_mm"], tolerances, depth)
            for total, (lo, hi, work) in zip(totals, bounds):
                x, y = coefficient*lo, coefficient*hi
                total[0] += min(x, y)
                total[1] += max(x, y)
                leaves += work
    return totals, normalized(totals), leaves


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("contours", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--area-radius-mm2", type=Q, default=Q(1,10**7))
    p.add_argument("--moment-radius-mm3", type=Q, default=Q(1,10**6))
    p.add_argument("--max-depth", type=int, default=10)
    args = p.parse_args()
    results = []
    for region in json.loads(args.contours.read_text(encoding="utf-8"))["regions"]:
        raw, unit, leaves = integrate_region(region, args.area_radius_mm2, args.moment_radius_mm3, args.max_depth)
        budget = [args.area_radius_mm2]*3+[args.moment_radius_mm3]*3
        results.append(dict(area_mm2=[float_enclosure(*box) for box in raw[:3]],
                            moment_mm3=[float_enclosure(*box) for box in raw[3:]],
                            raw_budget_met=all(hi-lo <= 2*t for (lo,hi),t in zip(raw,budget)),
                            direction_resolved=unit is not None,
                            normal=None if unit is None else [float_enclosure(*box) for box in unit[:3]],
                            arm_mm=None if unit is None else [float_enclosure(*box) for box in unit[3:]],
                            scalar_leaves=leaves))
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n", encoding="utf-8")
