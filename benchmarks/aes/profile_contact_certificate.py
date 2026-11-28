"""Certify all loaded profile arcs and their peak plane penetration at a fixed pose."""

from math import comb

import sympy as sp


T = sp.Symbol("t")
Q = sp.Rational


def polynomial(coefficients):
    degree = len(coefficients) - 1
    return sp.Poly(
        sum(c * comb(degree, j) * T**j * (1 - T) ** (degree - j) for j, c in enumerate(coefficients)),
        T,
        domain=sp.QQ,
    )


def split(values, t):
    row = list(values)
    left, right = [row[0]], [row[-1]]
    while len(row) > 1:
        row = [(1 - t) * a + t * b for a, b in zip(row, row[1:])]
        left.append(row[0])
        right.append(row[-1])
    return left, right[::-1]


def restrict(values, lo, hi):
    prefix, _ = split(values, hi)
    if hi == 0:
        return prefix
    _, window = split(prefix, lo / hi)
    return window


def peak_at(gap, weights, bracket):
    g, w = (restrict(c, *bracket) for c in (gap, weights))
    ratios = [x / y for x, y in zip(g, w)]
    return min(ratios), max(ratios)


def interior_roots(poly, precision):
    if poly.degree() < 1:
        return []
    while True:
        roots = [r for r, _ in poly.intervals(eps=precision, inf=0, sup=1) if r not in ((0, 0), (1, 1))]
        nodes = [(Q(0), Q(0)), *roots, (Q(1), Q(1))]
        if all(a[1] < b[0] for a, b in zip(nodes, nodes[1:])):
            return roots
        precision /= 2


def span_cells(span, planes, target_width):
    weights = [v[2] for v in span]
    coeff = [[w * (nx * x + ny * y - h) for x, y, w in span] for nx, ny, h in planes]
    # A zero or nonpositive guard removes the entire open parametric span.
    if any(max(c) <= 0 for c in coeff):
        return [dict(active=False)]
    guards = [polynomial(c) for c in coeff]
    gap = guards[0]
    weight = polynomial(weights)
    derivative = gap.diff() * weight - gap * weight.diff()
    product = sp.Poly(1, T, domain=sp.QQ)
    for g, c in zip(guards, coeff):
        if min(c) < 0:
            product *= g
    if not derivative.is_zero:
        product *= derivative
    product = product.sqf_part()
    precision = Q(1, 2**32)
    while True:
        roots = interior_roots(product, precision)
        nodes = [(Q(0), Q(0)), *roots, (Q(1), Q(1))]
        peaks = [peak_at(coeff[0], weights, r) for r in nodes]
        if all(b - a <= target_width for a, b in peaks):
            break
        precision /= 16
    cells = []
    for j, (left, right) in enumerate(zip(nodes, nodes[1:])):
        witness = (left[1] + right[0]) / 2
        active = all(g.eval(witness) > 0 for g in guards)
        cell = dict(active=active)
        if active:
            # The sign is positive at the left boundary unless a guard vanishes there.
            joined = all(
                g.eval(left[0]) != 0 if left[0] == left[1] else g.count_roots(*left) == 0 for g in guards
            )
            lo, hi = zip(peaks[j], peaks[j + 1])
            cell.update(joined=joined, peak=(max(lo), max(hi)), witness=witness, left=left, right=right)
        cells.append(cell)
    return cells


def certify(profile, planes, target_width):
    """Planes encode strict nx*x+ny*y>h. First residual specifies the load coordinate."""
    profile = [[tuple(map(Q, pt)) for pt in span] for span in profile]
    planes = [tuple(map(Q, p)) for p in planes]
    if not profile or not planes or any(len(p) != 3 or p[:2] == (0, 0) for p in planes):
        raise ValueError("Supply a closed profile and oriented nonzero plane normals")
    if Q(target_width) <= 0:
        raise ValueError("A positive residual-width tolerance is required")
    for span in profile:
        if len(span) < 2 or any(len(pt) != 3 or pt[2] <= 0 for pt in span):
            raise ValueError("Each span needs at least two positive-weight planar controls")
    for i, span in enumerate(profile):
        if span[0][:2] != profile[i - 1][-1][:2]:
            raise ValueError("Nonmatching endpoints in the oriented profile")
    cells = []
    for idx, span in enumerate(profile):
        for cell in span_cells(span, planes, Q(target_width)):
            cells.append(dict(span=idx, **cell))
    groups = []
    for idx, c in enumerate(cells):
        if not c["active"]:
            continue
        if idx and cells[idx - 1]["active"] and c["joined"]:
            groups[-1].append(c)
        else:
            groups.append([c])
    if len(groups) > 1 and cells[0]["active"] and cells[-1]["active"] and cells[0]["joined"]:
        groups[0] = groups.pop() + groups[0]
    return [
        dict(
            peak=(max(c["peak"][0] for c in group), max(c["peak"][1] for c in group)),
            cells=[{k: c[k] for k in ("span", "left", "right", "witness")} for c in group],
        )
        for group in groups
    ]


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"), parse_float=str)
    arcs = certify(data["profile"], data["planes"], data["target_width"])
    args.output.write_text(json.dumps(arcs, default=str, indent=2) + "\n", encoding="utf-8")
