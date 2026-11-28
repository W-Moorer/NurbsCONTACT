"""Certified line moments with a low-degree specialization of Hermite reduction."""

from flint import acb, acb_poly, arb, fmpq, fmpq_poly

from paper_quadrature_comparison import TOLERANCES, boundary_forms


def primitives(weight, order):
    """Integrals of 1/q^k and q'/q^k on [0,1] for a positive linear or quadratic q."""
    start, end = weight(0), weight(1)
    delta = (arb(end) / arb(start)).log()
    slopes = [None, delta]
    for k in range(2, order + 1):
        slopes.append((end ** (1 - k) - start ** (1 - k)) / (1 - k))
    b = weight[1]
    if len(weight) == 2:
        return [None] + [v / b for v in slopes[1:]], slopes
    a, c = weight[0], weight[2]
    discriminant = 4 * a * c - b * b
    u, v = b, b + 2 * c
    if discriminant == 0:
        # q=c(t+b/(2c))^2; positive weights exclude a pole on [0,1].
        t0, t1 = u / (2 * c), v / (2 * c)
        scalars = [None] + [
            (t1 ** (1 - 2 * k) - t0 ** (1 - 2 * k)) / ((1 - 2 * k) * c**k) for k in range(1, order + 1)
        ]
        return scalars, slopes
    root = arb(abs(discriminant)).sqrt()
    if discriminant > 0:
        first = 2 * ((arb(v) / root).atan() - (arb(u) / root).atan()) / root
    else:
        ratio = ((arb(v) - root) * (arb(u) + root)) / ((arb(v) + root) * (arb(u) - root))
        first = abs(ratio).log() / root
    scalars = [None, first]
    for k in range(2, order + 1):
        edge = v / end ** (k - 1) - u / start ** (k - 1)
        scalars.append((edge + 2 * c * (2 * k - 3) * scalars[-1]) / ((k - 1) * discriminant))
    return scalars, slopes


def integrate(num, q, order, basis):
    if len(q) == 1:
        return arb(num.integral()(1) / q[0] ** order)
    scalar, slope = basis
    value = arb(0)
    for k in range(order, 0, -1):
        num, rem = divmod(num, q)
        if not rem:
            continue
        coefficient = rem[1] / (2 * q[2]) if len(rem) > 1 else fmpq(0)
        constant = rem[0] - coefficient * q[1]
        value += coefficient * slope[k] + constant * scalar[k]
    return value + arb(num.integral()(1))


def evaluate_hermite(region, mode):
    canonical = "canonical" in mode
    grouped = mode.endswith("grouped")
    cache = {} if not mode.endswith("plain") else None
    spans = list(boundary_forms(region, canonical))
    if grouped:
        sums = {}
        for weight, row in spans:
            key = tuple(weight.coeffs())
            if key in sums:
                target = sums[key][1]
                for j, n in enumerate(row):
                    target[j] += n
            else:
                sums[key] = weight, row.copy()
        spans = list(sums.values())
    totals = [arb(0) for _ in TOLERANCES]
    reduced = bases = fallback = 0
    for weight, row in spans:
        key = tuple(weight.coeffs())
        for i, num in enumerate(row):
            if not num:
                continue
            order = 2 if i < 3 else 4
            basis = None
            if 1 < len(weight) <= 3:
                lookup = (key, order)
                if cache is not None and lookup in cache:
                    basis = cache[lookup]
                else:
                    basis = primitives(weight, order)
                    bases += 1
                    if cache is not None:
                        cache[lookup] = basis
            if len(weight) <= 3:
                totals[i] += integrate(num, weight, order, basis)
                reduced += 1
            else:
                n, d = acb_poly(num), acb_poly(weight**order)
                tol = arb(TOLERANCES[i] / (16 * max(1, len(spans))))
                totals[i] += acb.integral(lambda t, analytic: n(t) / d(t), 0, 1, abs_tol=tol).real
                fallback += 1
    if any(not x.is_finite() or x.rad().upper().fmpq() > tol for x, tol in zip(totals, TOLERANCES)):
        raise ArithmeticError("Hermite evaluation did not meet the required output radius")
    return totals, dict(numerators_integrated=reduced, bases_formed=bases, arb_fallbacks=fallback)
