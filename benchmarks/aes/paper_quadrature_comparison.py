"""Matched comparison with the published Petras/Arb certified integration algorithm."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

import flint
from flint import acb, acb_poly, arb, fmpq, fmpq_poly


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "results/aes/contact-research/contour-bounds/fixtures"
MODES = (
    "arb-per-span",
    "arb-collected",
    "hybrid-per-span",
    "hybrid-collected",
    "canonical-per-span",
    "canonical-grouped",
    "archived-bernstein",
)
TOLERANCES = (fmpq(1, 10**7),) * 3 + (fmpq(1, 10**6),) * 3


def exact(value):
    q = Fraction(value)
    return fmpq(q.numerator, q.denominator)


def power(coeff):
    """Bernstein to monomials using forward differences in exact arithmetic."""
    n = len(coeff) - 1
    out = []
    for i in range(n + 1):
        out.append(comb(n, i) * coeff[0])
        coeff = [b - a for a, b in zip(coeff, coeff[1:])]
    return fmpq_poly(out)


def boundary_forms(region, canonical):
    incidence = Counter()
    for face in region["face_edges"]:
        for edge in face:
            incidence[abs(edge)] += 1 if edge > 0 else -1
    origin = [exact(x) for x in region["center_mm"]]
    for edge in region["edges"]:
        sign = incidence[edge["id"]]
        if not sign:
            continue
        for poles in edge["spans"]:
            weights = [exact(p[3]) / exact(poles[0][3]) for p in poles]
            if canonical and weights[1] != 1:
                factor = 1 / weights[1]
                weights = [v * factor**j for j, v in enumerate(weights)]
            w = power(weights)
            x = [power([(exact(p[j]) - origin[j]) * v for p, v in zip(poles, weights)]) for j in range(3)]
            dx = [p.derivative() for p in x]
            squared = sum(p * p for p in x)
            area = [x[(i + 1) % 3] * dx[(i + 2) % 3] - x[(i + 2) % 3] * dx[(i + 1) % 3] for i in range(3)]
            moment = [squared * (p * w.derivative() - d * w) for p, d in zip(x, dx)]
            yield w, [n * sign / 2 for n in area + moment]


def terms(region, canonical):
    for weight, numerators in boundary_forms(region, canonical):
        denominators = [weight**2] * 3 + [weight**4] * 3
        yield list(zip(numerators, denominators, strict=True))


def evaluate(region, mode):
    if mode == "archived-bernstein":
        from pressure_contour_bounds import integrate_region

        raw, _, leaves = integrate_region(region, Fraction(1, 10**7), Fraction(1, 10**6))
        values = []
        for (lo, hi), tol in zip(raw, TOLERANCES):
            if exact(hi - lo) > 2 * tol:
                raise ArithmeticError("Archived depth cap exceeded requested radius")
            values.append(arb(exact(lo)).union(arb(exact(hi))))
        return values, 0, 0, leaves
    spans = list(terms(region, mode.startswith("canonical")))
    totals = []
    calls = polynomials = 0
    for i, tol in enumerate(TOLERANCES):
        pairs = [span[i] for span in spans]
        if mode.endswith(("-collected", "-grouped")):
            merged = {}
            simple = []
            for num, den in pairs:
                if mode == "canonical-grouped" and len(den) == 1:
                    simple.append((num, den))
                    continue
                key = tuple(den.coeffs())
                merged[key] = merged.get(key, fmpq_poly()) + num
            pairs = simple + [(num, fmpq_poly(list(key))) for key, num in merged.items()]
        absolute = arb(tol / (4 * max(1, len(pairs))))
        total = arb(0)
        for num, den in pairs:
            if not num:
                continue
            if not mode.startswith("arb-") and len(den) == 1:
                total += arb(num.integral()(1) / den[0])
                polynomials += 1
            else:
                n, d = acb_poly(num), acb_poly(den)

                def integrand(t, analytic):
                    # The rational function is meromorphic; dividing by a ball containing
                    # zero returns a nonfinite enclosure for the integrator to subdivide.
                    return n(t) / d(t)

                requested = absolute
                for _ in range(4):
                    value = acb.integral(integrand, 0, 1, abs_tol=requested)
                    calls += 1
                    if value.is_finite() and value.real.rad() <= absolute:
                        break
                    requested /= 256
                if not value.imag.contains(0):
                    raise ArithmeticError("Real integral outside imaginary enclosure")
                total += value.real
        if not total.is_finite() or total.rad().upper().fmpq() > tol:
            raise ArithmeticError(f"Unmet component {i} budget {tol} in {mode}: {total}")
        totals.append(total)
    return totals, calls, polynomials, 0


def disk(reparameterize):
    arc = [(1, 0, 1), (1, 1, 1), (0, 1, 2)]
    edges = []
    for j in range(4):
        # Positive projective parameter changes preserve the same geometric quarter circle.
        factor = j + 1 if reparameterize else 1
        poles = [[x + 1, y + 2, 0, w * factor**i] for i, (x, y, w) in enumerate(arc)]
        edges.append(dict(id=j + 1, spans=[poles]))
        arc = [(-y, x, w) for x, y, w in arc]
    return dict(center_mm=[0, 0, 0], face_edges=[[1, 2, 3, 4]], edges=edges)


def cases():
    from pressure_contour_bounds import integrate_region

    for path in sorted(FIXTURES.glob("stage*.json")):
        if path.stem.endswith("-reference"):
            continue
        data = json.loads(path.read_bytes())
        for i, region in enumerate(data["regions"]):
            raw, _, _ = integrate_region(region, Fraction(1, 10**7), Fraction(1, 10**6))
            if any(lo != hi for lo, hi in raw):
                raise ValueError("Expected exact reference on archived polynomial edges")
            yield f"{path.stem}/{i}", region, [exact(lo) for lo, _ in raw], sha256(
                path.read_bytes()
            ).hexdigest(), None
    pi = arb.pi()
    for variant in (False, True):
        yield ("circle-mixed-weights" if variant else "circle-shared-weights"), disk(variant), [
            0,
            0,
            pi,
            2 * pi,
            -pi,
            0,
        ], None, None
    path = FIXTURES / "insertion-ring.json"
    data = json.loads(path.read_bytes())
    source = ROOT / "results/contact_validation/insertion/models/ring.step"
    if sha256(source.read_bytes()).hexdigest() != data["step_sha256"]:
        raise ValueError("Annulus source STEP fingerprint mismatch")
    region = data["region"]
    # The exported binary coordinates have their own formal line integral.
    # Independently enclose that input in a higher precision, tighter Arb run.
    with flint.ctx.workprec(320):
        target = []
        for component in zip(*terms(region, False)):
            total = acb(0)
            for num, den in component:
                if num:
                    n, d = acb_poly(num), acb_poly(den)
                    total += acb.integral(lambda t, analytic: n(t) / d(t), 0, 1, abs_tol=arb("1e-40"))
            if not total.real.is_finite() or total.real.rad() > arb("1e-35"):
                raise ArithmeticError("Annular reference unresolved")
            target.append(total.real)
    yield "step-annular-end-face", region, target, sha256(path.read_bytes()).hexdigest(), [
        0,
        0,
        36 * pi,
        72 * pi,
        -36 * pi,
        0,
    ]


def run(rounds):
    flint.ctx.prec = 192
    data = list(cases())
    results = []
    for name, region, reference, source, ideal in data:
        metrics = {mode: [] for mode in MODES}
        boxes = {}
        for trial in range(rounds + 1):
            offset = trial % len(MODES)
            order = MODES[offset:] + MODES[:offset]
            for mode in order:
                start = perf_counter_ns()
                values, calls, poly, leaves = evaluate(region, mode)
                elapsed = perf_counter_ns() - start
                if not all(
                    abs(z.mid().fmpq() - v) <= z.rad().fmpq() if isinstance(v, fmpq) else z.overlaps(arb(v))
                    for z, v in zip(values, reference)
                ):
                    raise ArithmeticError(f"Independent reference mismatch {name}/{mode}")
                if any(z.rad().upper().fmpq() > tol for z, tol in zip(values, TOLERANCES)):
                    raise ArithmeticError(f"Returned radius exceeds budget {name}/{mode}")
                if trial:
                    metrics[mode].append(elapsed)
                boxes[mode] = dict(
                    arb_calls=calls,
                    polynomial_primitives=poly,
                    bernstein_leaves=leaves,
                    bounds=[[str(z.lower().fmpq()), str(z.upper().fmpq())] for z in values],
                )
        geom_error = [float(abs(z - v).upper()) for z, v in zip(reference, ideal)] if ideal else None
        if geom_error and max(geom_error) > 1e-10:
            raise ArithmeticError("Exported ring disagrees with STEP radii and axis")
        results.append(
            dict(
                case=name,
                input_sha256=source,
                ideal_geometry_abs_difference=geom_error,
                methods={
                    m: dict(**boxes[m], elapsed_ns=metrics[m], median_ns=median(metrics[m])) for m in MODES
                },
            )
        )
    return dict(
        python_flint=flint.__version__,
        flint=flint.__FLINT_VERSION__,
        precision_bits=flint.ctx.prec,
        python=platform.python_version(),
        platform=platform.platform(),
        processor=platform.processor(),
        rounds=rounds,
        absolute_radii=[str(x) for x in TOLERANCES],
        timing="One warm-up, then cyclic method order. Includes boundary algebra and integration. The archived path also propagates normalized bounds. Excludes reference, file IO and final common validation.",
        cases=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--rounds", type=int, default=len(MODES))
    args = p.parse_args()
    if args.rounds < 1:
        p.error("Use a positive number of paired rounds")
    args.output.write_text(json.dumps(run(args.rounds), indent=1, allow_nan=False) + "\n", encoding="utf-8")
