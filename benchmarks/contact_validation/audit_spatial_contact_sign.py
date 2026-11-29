"""Exact sign queries versus complete single-contact quartic enumeration (SI units)."""

import argparse
import csv
import itertools
import json
import platform
import random
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns

import sympy as sp


R = sp.Rational
K = sp.Symbol("k")


def frame_from_quaternion(w, x, y, z):
    # Columns are the world normal and two world tangent vectors.
    vector = sp.Matrix([x, y, z])
    cross = sp.Matrix([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return sp.eye(3) + 2 * (w * cross + cross * cross) / (w*w + vector.dot(vector))


def query_direction(D, w, response, free_readout, threshold, mu):
    """Strict sign for every solution, or None if the friction disk is inconclusive."""
    offset = free_readout - threshold
    constant = offset * D[0, 0] - w[0] * response[0]
    linear = [offset * D[0, i] - w[0] * response[i] for i in (1, 2)]
    spread_squared = mu**2 * sum(x*x for x in linear)
    if constant**2 > spread_squared:
        return int(sp.sign(constant))
    return None


@lru_cache(maxsize=None)
def arc_box(quadrant, depth, index):
    def point(i):
        t = Fraction(i, 2**depth)
        x, y = (1-t*t)/(1+t*t), 2*t/(1+t*t)
        return ((x, y), (-y, x), (-x, -y), (y, -x))[quadrant]
    # Both coordinates are monotone inside a quadrant.
    return tuple((min(p), max(p)) for p in zip(point(index), point(index+1)))


def linear_range(coefficients, box):
    lo = hi = coefficients[0]
    for a, (left, right) in zip(coefficients[1:], box):
        v, w = a * left, a * right
        lo += min(v, w)
        hi += max(v, w)
    return lo, hi


def product_range(x, y):
    corners = [a*b for a in x for b in y]
    return min(corners), max(corners)


def arc_query(D, w, response, spin, threshold, mu, max_depth=4):
    """Reject slip arcs by the original parallel/opposition law, with rational endpoints."""
    stick = -D.inv() * w
    stick_sign = None
    if stick[0] >= 0 and stick[1]**2+stick[2]**2 <= (mu*stick[0])**2:
        stick_sign = int(sp.sign(spin-threshold+response.dot(stick)))
    d, z = D[0, 0], -w[0]
    # Ratio t/n = mu*(x,y). The positive normal denominator scales slip and readout.
    def coefficients(value, change):
        return tuple(map(Fraction, [value*d+z*change[0],
                                    *(mu*(value*D[0, i]+z*change[i]) for i in (1, 2))]))
    readout = coefficients(spin-threshold, response)
    hx, hy = (coefficients(w[i], D[i, :]) for i in (1, 2))
    boxes = 0
    preferred = 1 if readout[0] >= 0 else -1
    for sign in (preferred, -preferred):
        if stick_sign is not None and stick_sign != sign:
            continue
        remaining = [(q, 0, 0) for q in range(4)]
        while remaining:
            quadrant, depth, i = remaining.pop()
            box = arc_box(quadrant, depth, i)
            boxes += 1
            low, high = linear_range(readout, box)
            if (sign > 0 and low > 0) or (sign < 0 and high < 0):
                continue
            ux, uy = linear_range(hx, box), linear_range(hy, box)
            xy, yx = product_range(box[0], uy), product_range(box[1], ux)
            if xy[0] > yx[1] or yx[0] > xy[1]:
                continue
            if product_range(box[0], ux)[0] + product_range(box[1], uy)[0] > 0:
                continue
            if depth == max_depth:
                break
            remaining.extend((quadrant, depth+1, j) for j in (2*i, 2*i+1))
        else:
            return sign, boxes
    return None, boxes


def sliding_polynomials(D, w, stick, mu):
    # Cramer's numerators of D + diag(0,k,k), assembled by coefficients.
    d, a, b = D[0, :]
    trace = D[1, 1]+D[2, 2]
    det = D.det()
    den = sp.Poly.from_list([d, d*trace-a*a-b*b, det], K)
    impulse = [sp.Poly.from_list([-w[0], -w[0]*trace+a*w[1]+b*w[2], det*stick[0]], K),
               sp.Poly.from_list([a*w[0]-d*w[1], det*stick[1]], K),
               sp.Poly.from_list([b*w[0]-d*w[2], det*stick[2]], K)]
    n, t1, t2 = impulse
    friction = t1*t1 + t2*t2 - mu**2 * n*n
    assert not friction.is_zero and friction.degree() <= 4
    return den, impulse, friction


def readout_polynomial(den, impulse, response, offset):
    return den*offset + sum((p*a for p, a in zip(impulse, response)), sp.Poly(0, K))


def variations(values):
    nonzero = [int(sp.sign(v)) for v in values if v != 0]
    return sum(a != b for a, b in zip(nonzero, nonzero[1:]))


def tarski_positive(poly, value):
    """Sum of signs of value at distinct positive real roots, using Sturm--Tarski."""
    # Remove any root at zero; only strictly sliding k>0 is admissible.
    linear = sp.Poly(K, K)
    while poly.TC() == 0:
        poly = poly.exquo(linear)
    seq = [poly]
    term = (poly.diff()*value).rem(poly)
    while not term.is_zero:
        following = -seq[-1].rem(term)
        seq.append(term)
        term = following
    at_zero = (p.terms()[-1][1] for p in seq)
    return variations(at_zero) - variations(p.LC() for p in seq)


def algebraic_signs(data, threshold):
    """Sign set without locating a slip root, on the closing/dominant panel."""
    D, w, response, spin, mu = data
    stick = -D.inv()*w
    result = set()
    if stick[0] >= 0 and stick[1]**2+stick[2]**2 <= (mu*stick[0])**2:
        result.add(int(sp.sign(spin-threshold+response.dot(stick))))
    den, impulse, p = sliding_polynomials(D, w, stick, mu)
    changes = variations(p.all_coeffs())
    if not changes:
        return result
    q = readout_polynomial(den, impulse, response, spin-threshold)
    n = impulse[0]
    if changes == 1:
        # Descartes gives exactly one positive root. If there is no sticking
        # solution the positive normal denominator and existence make it admissible.
        if not result or tarski_positive(p, n) > 0:
            result.add(tarski_positive(p, q))
        return result
    # sign(n)^2 + sign(n) is twice the indicator of a positive normal impulse.
    def positive_load_sum(value):
        return (tarski_positive(p, n*n*value) + tarski_positive(p, n*value)) // 2
    total = positive_load_sum(1)
    signed = positive_load_sum(q)
    nonzero = positive_load_sum(q*q)
    if total > nonzero:
        result.add(0)
    if nonzero > signed:
        result.add(-1)
    if nonzero > -signed:
        result.add(1)
    return result


def reference(D, w, response, free_readout, thresholds, mu):
    """All sticking and sliding solutions; common rational isolators handle sign ties."""
    assert w[0] < 0
    stick = -D.inv() * w
    signs = [set() for _ in thresholds]
    modes = []
    if stick[0] >= 0 and stick[1]**2 + stick[2]**2 <= (mu * stick[0])**2:
        modes.append("stick")
        for values, t in zip(signs, thresholds):
            values.add(int(sp.sign(free_readout + response.dot(stick) - t)))
    den, impulse, friction = sliding_polynomials(D, w, stick, mu)
    n = impulse[0]
    values = [readout_polynomial(den, impulse, response, free_readout-t) for t in thresholds]
    polynomials = [friction, sp.Poly(K, K), n, *values]
    # Zero polynomials represent exact equality at every root.
    active = [i for i, poly in enumerate(polynomials) if not poly.is_zero]
    for (lo, hi), shared in sp.intervals([polynomials[i] for i in active], inf=0, strict=True):
        vanishing = {active[i] for i in shared}
        if 0 not in vanishing:
            continue
        midpoint = (lo + hi) / 2

        def sign_at_root(i):
            poly = polynomials[i]
            return 0 if poly.is_zero or i in vanishing else int(sp.sign(poly.eval(midpoint)))

        if sign_at_root(1) > 0 and sign_at_root(2) > 0:
            modes.append("slide")
            for i, subset in enumerate(signs):
                subset.add(sign_at_root(i + 3))
    assert modes and all(signs)
    return signs, modes


def grid():
    positions = [(7, -11, 5), (-14, 6, 9), (4, 13, -8)]
    inertias = [(2, 3, 4), (4, 2, 3)]
    slips = [(1, -2), (9, 3), (-6, 11)]
    frames = [sp.eye(3), frame_from_quaternion(2, 1, -2, 2), frame_from_quaternion(3, -1, 2, 1)]
    for frame_id, frame in enumerate(frames):
        for arm_id, coordinates in enumerate(positions):
            arm = sp.Matrix(coordinates) / 100
            J = sp.Matrix.vstack(*(frame[:, i].col_join(arm.cross(frame[:, i])).T for i in range(3)))
            for inertia_id, diag in enumerate(inertias):
                inverse = sp.diag(1, 1, 1, *(R(100, j) for j in diag))
                D = J * inverse * J.T
                # The readout is world yaw. Each listed local free velocity is realised
                # by choosing the COM translation for the prescribed world spin.
                response = (J * inverse)[:, 5]
                for mu, slip, spin in itertools.product((R(1, 4), R(3, 4)), slips,
                                                         (R(-1, 2), R(0), R(1, 2))):
                    w = sp.Matrix([-4, *slip]) / 20
                    assert D[0, 0]**2 > mu**2 * (D[0, 1]**2 + D[0, 2]**2)
                    label = f"{frame_id}-{arm_id}-{inertia_id}-{mu}-{slip[0]}-{slip[1]}-{spin}"
                    yield ("grid", label), (D, w, response, spin, mu)


def holdout():
    rng = random.Random(20261129)
    for i in range(144):
        frame = frame_from_quaternion(rng.randint(2, 9), *(rng.randint(-5, 5) for _ in range(3)))
        arm = sp.Matrix([rng.randint(-30, 30) for _ in range(3)])/100
        J = sp.Matrix.vstack(*(frame[:, j].col_join(arm.cross(frame[:, j])).T for j in range(3)))
        # Principal inertias respect the rigid-body triangle inequalities.
        moments = [R(rng.randint(2, 8), 100) for _ in range(3)]
        inertia = [sum(moments)-x for x in moments]
        mass = R(rng.randint(5, 20), 10)
        inverse = sp.diag(*([1/mass]*3), *(1/x for x in inertia))
        D, response = J*inverse*J.T, (J*inverse)[:, 5]
        mu = R(rng.randint(1, 8), 10)
        assert D[0, 0]**2 > mu**2*(D[0, 1]**2+D[0, 2]**2)
        if i < 120:
            w = sp.Matrix([-rng.randint(1, 15), rng.randint(-30, 30), rng.randint(-30, 30)])/40
            spin = R(rng.randint(-20, 20), 25)
            yield ("random", str(i)), (D, w, response, spin, mu)
        else:
            e = sp.Matrix([3, (-1)**i * 4])/5
            load = R(rng.randint(1, 10), 40)
            impulse = sp.Matrix([load, *(-mu*load*e)])
            w = sp.Matrix([0, *(R(i-118, 17)*e)]) - D*impulse
            for target in (R(-1, 10**6), R(0), R(1, 10**6)):
                spin = target-response.dot(impulse)
                yield ("boundary", f"{i}:{target}"), (D, w, response, spin, mu)


def solve_sign(data, threshold):
    D, w, response, spin, mu = data
    first = query_direction(D, w, response, spin, threshold, mu)
    if first is not None:
        return first, first, 0
    answer, boxes = arc_query(D, w, response, spin, threshold, mu)
    return answer, first, boxes


def run(problems):
    rows = []
    for (panel, label), data in problems:
        D, w, response, spin, mu = data
        assert w[0] < 0 and D.is_positive_definite
        assert D[0, 0]**2 > mu**2*(D[0, 1]**2+D[0, 2]**2)
        # Both sign references use Cramer's coefficients. Check them independently
        # against the original 3x3 system at four points (identity of degree <=3).
        den, impulse, _ = sliding_polynomials(D, w, -D.inv()*w, mu)
        for k in (0, 1, 2, 3):
            matrix = D + sp.diag(0, k, k)
            assert matrix.det() == den.eval(k)
            assert matrix*sp.Matrix([p.eval(k) for p in impulse]) == -den.eval(k)*w
        thresholds = (0, spin) if panel == "grid" else (0,)
        truth, modes = reference(D, w, response, spin, thresholds, mu)
        if panel == "boundary":
            assert int(sp.sign(R(label.split(":")[1]))) in truth[0]
        for name, threshold, answers in zip(("yaw", "yaw_change"), thresholds, truth):
            decision, first, boxes = solve_sign(data, threshold)
            if decision is not None and answers != {decision}:
                raise ArithmeticError("certificate contradicts the complete root set")
            direct = algebraic_signs(data, threshold)
            if answers != direct:
                raise ArithmeticError("signed root count contradicts the isolating intervals")
            prediction = spin - w[0] * response[0] / D[0, 0]
            rows.append(dict(panel=panel, case=label, mu=str(mu), free_yaw=str(spin), query=name,
                             arc_or_disk="" if decision is None else decision,
                             disk_only="" if first is None else first, arc_boxes=boxes,
                             truth="|".join(map(str, sorted(answers))),
                             signed_query="|".join(map(str, sorted(direct))),
                             frictionless_sign=int(sp.sign(prediction-threshold)), modes="|".join(modes)))
    return rows


def timed(problems):
    # Fixed preassembled contacts, one full yaw-sign set per call, cyclic order.
    panels = {}
    rng = random.Random(314159)
    for panel in ("random", "boundary"):
        cases = [data for (label, _), data in problems if label == panel]
        totals = []
        for repeat in range(3):
            rng.shuffle(cases)
            ticks = [0, 0, 0]
            for i, data in enumerate(cases):
                D, w, response, spin, mu = data
                answers = []
                for shift in range(3):
                    method = (i + repeat + shift) % 3
                    start = perf_counter_ns()
                    if method == 0:
                        signs = reference(D, w, response, spin, [0], mu)[0][0]
                    elif method == 1:
                        signs = algebraic_signs(data, 0)
                    else:
                        quick = query_direction(D, w, response, spin, 0, mu)
                        signs = algebraic_signs(data, 0) if quick is None else {quick}
                    ticks[method] += perf_counter_ns()-start
                    answers.append(signs)
                assert answers[0] == answers[1] == answers[2]
            totals.append(dict(root_isolation_ms=ticks[0]/1e6, signed_count_ms=ticks[1]/1e6,
                               disk_and_signed_count_ms=ticks[2]/1e6))
        panels[panel] = dict(cases=len(cases), repeats=totals)
    return dict(python=platform.python_version(), sympy=sp.__version__, panels=panels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--timings", type=Path)
    args = parser.parse_args()
    problems = list(itertools.chain(grid(), holdout()))
    rows = run(problems)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), Counter((r["panel"], r["query"], r["arc_or_disk"] != "") for r in rows), flush=True)
    if args.timings:
        args.timings.write_text(json.dumps(timed(problems), indent=2)+"\n", encoding="utf-8")
