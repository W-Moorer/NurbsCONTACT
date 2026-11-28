"""Certified integral of absolute affine normal speed on a directed planar CAD cap."""

from fractions import Fraction

from flint import acb, acb_poly, arb, arb_poly, fmpq, fmpq_poly

from conic_pressure_moments import integrate, primitives
from paper_quadrature_comparison import exact, power


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def cross(a, b):
    return [a[(k + 1) % 3] * b[(k + 2) % 3] - a[(k + 2) % 3] * b[(k + 1) % 3] for k in range(3)]


def cap_form(cap, pivot, translation, omega):
    """Projected coordinates are measured from the pivot; projected loops are CCW."""
    plane = [exact(Fraction(x)) for x in cap["plane"]]
    p, v, w = ([exact(x) for x in vec] for vec in (pivot, translation, omega))
    k = max(range(3), key=lambda j: abs(plane[j]))
    i, j = (k + 1) % 3, (k + 2) % 3
    normal = [q / plane[k] for q in plane[:3]]
    # w cross (x-pivot) dotted with normal = (normal cross w) dotted with (x-pivot).
    linear = cross(normal, w)
    offset = -(dot(normal, p) + plane[3] / plane[k])
    a = dot(normal, v) + linear[k] * offset
    return i, j, a, linear[i] - linear[k] * normal[i], linear[j] - linear[k] * normal[j]


def rational_integral(num, den, order, lo, hi):
    if lo == hi or not num:
        return arb(0)
    if len(den) == 1:
        antiderivative = num.integral()
        return arb((antiderivative(hi) - antiderivative(lo)) / den[0] ** order)
    if len(den) <= 3:
        param = fmpq_poly([lo, hi - lo])
        q = den(param)
        return (hi - lo) * integrate(num(param), q, order, primitives(q, order) if len(q) > 1 else None)
    n, d = acb_poly(num), acb_poly(den**order)
    result = acb.integral(lambda t, analytic: n(t) / d(t), arb(lo), arb(hi), abs_tol=arb("1e-28"))
    if not result.imag.contains(0):
        raise ArithmeticError("Nonreal line integral")
    return result.real


def sign_intervals(height, controls):
    """Cover every possible zero by exact rational endpoints of validated complex-root balls."""
    if min(controls) >= 0 or max(controls) <= 0:
        return [], 0
    windows = []
    count = 0
    for root, multiplicity in height.complex_roots():
        if not root.imag.contains(0):
            continue
        lo = max(fmpq(0), root.real.lower().fmpq())
        hi = min(fmpq(1), root.real.upper().fmpq())
        if lo <= hi:
            windows.append((lo, hi))
            count += multiplicity
    unique = []
    for lo, hi in sorted(windows):
        if unique and lo <= unique[-1][1]:
            unique[-1] = (unique[-1][0], max(hi, unique[-1][1]))
        else:
            unique.append((lo, hi))
    return unique, count


def cap_jump(cap, pivot, translation, omega, tol=fmpq(1, 10**9)):
    i, j, a, b, c = cap_form(cap, pivot, translation, omega)
    total = arb(0)
    roots = 0
    for arc in cap["spans"]:
        weights = [exact(p[3]) for p in arc]
        if min(weights) <= 0:
            raise ValueError("Expected positive rational weights")
        den = power(weights)
        u = [exact(p[i]) - exact(pivot[i]) for p in arc]
        v = [exact(p[j]) - exact(pivot[j]) for p in arc]
        if not b and not c:
            U = power([q * s for q, s in zip(weights, u)])
            V = power([q * s for q, s in zip(weights, v)])
            total += rational_integral(abs(a) * (U * V.derivative() - V * U.derivative()) / 2, den, 2, 0, 1)
            continue
        controls = [a + b * x + c * y for x, y in zip(u, v)]
        if not any(controls):
            continue
        height = power([q * s for q, s in zip(weights, controls)])
        other, scale = (v, 2 * b) if abs(b) >= abs(c) else (u, -2 * c)
        Y = power([q * s for q, s in zip(weights, other)])
        num = height**2 * (Y.derivative() * den - Y * den.derivative()) / scale
        if not num:
            continue
        windows, n = sign_intervals(height, controls)
        roots += n
        start = fmpq(0)
        for lo, hi in [*windows, (fmpq(1), fmpq(1))]:
            if start < lo:
                s = height((start + lo) / 2)
                if not s:
                    raise ArithmeticError("Unresolved interior sign")
                total += (1 if s > 0 else -1) * rational_integral(num, den, 4, start, lo)
            if lo < hi:
                t = arb(lo).union(arb(hi))
                # The Bernstein weights bound the denominator even close to a multiple zero.
                radius = abs(arb_poly(num)(t)).upper() * (hi - lo) / min(weights) ** 4
                total += arb(0, radius)
            start = hi
    if not total.is_finite() or total.rad().upper().fmpq() > tol or total.upper() < 0:
        raise ArithmeticError(f"Invalid jump enclosure {total}")
    return total, roots


def signed_flux(cap, pivot, translation, omega):
    """Integral of the moving solid's signed affine normal speed over a planar cap."""
    i, j, a, b, c = cap_form(cap, pivot, translation, omega)
    flux = arb(0)
    for arc in cap["spans"]:
        w = [exact(p[3]) for p in arc]
        den = power(w)
        u = power([q * (exact(p[i]) - exact(pivot[i])) for p, q in zip(arc, w)])
        v = power([q * (exact(p[j]) - exact(pivot[j])) for p, q in zip(arc, w)])
        num = (u * v.derivative() - v * u.derivative()) * (den * a / 2 + (u * b + v * c) / 3)
        flux += rational_integral(num, den, 3, 0, 1)
    return cap["moving_sign"] * flux


def one_sided_rates(prepared, pivot, translation, omega, tolerance=fmpq(1, 10**8)):
    """Return left/right rate balls for A fixed and B moving; prepare shapes via cap_twist_cad.prepare."""
    caps, skin = prepared
    v, w, p = ([exact(x) for x in vector] for vector in (translation, omega, pivot))
    origin_speed = [x - y for x, y in zip(v, cross(w, p), strict=True)]
    midpoint = dot(skin[:3], origin_speed) + dot(skin[3:], w)
    jump = arb(0)
    roots = []
    for cap in caps:
        value, count = cap_jump(cap, pivot, translation, omega, tolerance / max(1, len(caps)))
        if cap["opposite"]:
            jump -= value
            midpoint += signed_flux(cap, pivot, translation, omega) / 2
        else:
            jump += value
        roots.append(count)
    left, right = midpoint + jump / 2, midpoint - jump / 2
    if any(not x.is_finite() or x.rad().upper().fmpq() > tolerance for x in (left, right, midpoint, jump)):
        raise ArithmeticError("One-sided volume rate exceeded the requested absolute radius")
    return left, right, midpoint, jump, roots
