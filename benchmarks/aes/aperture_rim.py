"""Bernstein enclosure of sphere-to-circle incidence on the exported Hermite trial."""

from fractions import Fraction
from math import comb, inf, nextafter, sqrt


def outward(x, lower):
    value = float(x)
    rounded = Fraction.from_float(value)
    if lower and rounded > x:
        return nextafter(value, -inf)
    if not lower and rounded < x:
        return nextafter(value, inf)
    return value


def product(a, b):
    m, n = len(a) - 1, len(b) - 1
    p = [Fraction()] * (m + n + 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            p[i + j] += x * y * Fraction(comb(m, i) * comb(n, j), comb(m + n, i + j))
    return p


def split(coefficients):
    row = coefficients
    left = [row[0]]
    right = [row[-1]]
    while len(row) > 1:
        row = [(x + y) / 2 for x, y in zip(row, row[1:])]
        left.append(row[0])
        right.append(row[-1])
    return left, list(reversed(right))


def cover(sphere, rim, states, duration, time_tol, gap_tol):
    """Only geometric radii, frames and pose data enter the polynomial.

    With s^2=x^2+y^2 in the circle frame and axial coordinate z, the nearest
    rim distance D satisfies D^2-r^2=B-2 R s, B=s^2+z^2+R^2-r^2. Its sign
    agrees with F=B^2-4R^2s^2 on the certified positive-B branch.
    """
    Q = Fraction.from_float
    dt = Q(duration)
    q0, v0, q1, v1 = [list(map(Q, states[i : i + 7])) for i in range(0, 28, 7)]
    if q0[3:] != [1, 0, 0, 0] or q1[3:] != q0[3:] or any(v0[3:] + v1[3:]):
        raise ValueError("this benchmark requires a fixed sphere orientation")
    # The plate is stationary. Its circle frame is an exact Cartesian
    # permutation in the reread asset; require this before projecting.
    frame = [list(map(Q, rim[k])) for k in ("x_axis", "y_axis", "axis")]
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    if any(dot(a, b) != int(i == j) for i, a in enumerate(frame) for j, b in enumerate(frame)):
        raise ValueError("circle frame is not exactly orthonormal in stored coordinates")
    origin = [Q(x) - Q(y) for x, y in zip(sphere["center"], rim["center"])]
    polynomials = []
    for axis in frame:
        a, b = dot(axis, q0[:3]) + dot(axis, origin), dot(axis, q1[:3]) + dot(axis, origin)
        polynomials.append([a, a + dt * dot(axis, v0[:3]) / 3, b - dt * dot(axis, v1[:3]) / 3, b])
    x, y, z = polynomials
    radial = [a + b for a, b in zip(product(x, x), product(y, y))]
    z2 = product(z, z)
    R = Q(rim["radius"])
    r = Q(sphere["radius"])
    eps = Q(gap_tol)
    if max(radial) >= R * R or min(z) <= 0:
        raise ValueError("the sphere centre must remain above the plate, inside the bore projection")
    elevated = product(radial, [Fraction(1)] * 7)

    def implicit(radius):
        B = [a + b + R * R - radius * radius for a, b in zip(radial, z2)]
        if min(B) <= 0:
            raise ValueError("nearest-rim sign branch is unresolved")
        return [a - 4 * R * R * b for a, b in zip(product(B, B), elevated)]

    enlarged, reduced = implicit(r + eps), implicit(r - eps)
    midpoint = lambda c: split(c)[0][-1]
    fmid = midpoint(implicit(r))
    smid = sqrt(float(midpoint(radial)))
    zmid = float(midpoint(z))
    Bmid = smid**2 + zmid**2 + float(R * R - r * r)
    Dmid = sqrt((smid - float(R)) ** 2 + zmid * zmid)
    gapmid = float(fmid) / ((Bmid + 2 * float(R) * smid) * (Dmid + float(r)))
    pending = [(Fraction(0), Fraction(1), enlarged, reduced)]
    boxes = []
    unique = []
    visits = 0
    while pending:
        lo, hi, outside, inside = pending.pop()
        visits += 1
        if min(outside) > 0 or max(inside) < 0:
            continue
        if dt * (hi - lo) <= Q(time_tol):
            boxes.append((outward(dt * lo, True), outward(dt * hi, False)))
            if not eps and outside[0] * outside[-1] < 0:
                differences = [b-a for a,b in zip(outside,outside[1:])]
                if min(differences)>=0 or max(differences)<=0:
                    # A one-signed derivative net and opposite endpoint
                    # signs prove exactly one zero in the leaf interior.
                    unique.append(list(boxes[-1]))
        else:
            mid = (lo + hi) / 2
            ol, orr = split(outside)
            il, ir = split(inside)
            pending.extend([(mid, hi, orr, ir), (lo, mid, ol, il)])
    union = []
    for lo, hi in boxes:
        if union and lo <= union[-1][1]:
            union[-1][1] = max(hi, union[-1][1])
        else:
            union.append([lo, hi])
    return dict(
        binary_geometry=True,
        gap_band_mm=gap_tol,
        time_tolerance_s=time_tol,
        range_tests=visits,
        midpoint_gap_mm=gapmid,
        retained_boxes=len(boxes),
        certified_unique_zero_boxes=unique,
        time_union_s=union,
        covered_duration_s=sum(hi - lo for lo, hi in union),
    )
