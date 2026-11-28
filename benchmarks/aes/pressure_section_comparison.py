"""Time both CAD pipelines with the same OCCT interference data and moment kernel."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import OCP
import flint
from flint import arb

from boolean_moment_comparison import DEPTHS, ORIGIN, PAIRS, geometry
from conic_pressure_moments import evaluate_hermite
from export_pressure_contours import extract, native_common_chains, solid
from paper_quadrature_comparison import FIXTURES, ROOT, TOLERANCES
from pressure_section_chain import pave, section_chain


def signed_spans(chains):
    signature = Counter()
    for region in chains:
        index = Counter()
        for row in region["face_edges"]:
            for token in row:
                index[abs(token)] += 1 if token > 0 else -1
        for edge in region["edges"]:
            count = index[edge["id"]]
            if not count:
                continue
            for arc in edge["spans"]:
                seq = tuple(tuple(p) for p in arc)
                if seq[::-1] < seq:
                    signature[seq[::-1]] -= count
                else:
                    signature[seq] += count
    return {curve: n for curve, n in signature.items() if n}


def moments(chains):
    total = [arb(0) for _ in TOLERANCES]
    for region in chains:
        values, _ = evaluate_hermite(region, "hermite-grouped")
        total = [x + y for x, y in zip(total, values, strict=True)]
    return total


def boundary_controls():
    receiver = ROOT / "results/contact_validation/insertion/models/receiver.step"
    ball = ROOT / "results/hht/models/ball.step"
    ring = ROOT / "results/contact_validation/insertion/models/ring.step"
    zero = [arb(0)] * 6
    area = 72 * arb.pi()
    annulus = [arb(0), arb(0), area, -2 * area, -area, arb(0)]
    probes = [
        ("separated", receiver, ball, [0, 0, 0.056, 0, 0, 1, 0], zero),
        ("point-tangency", receiver, ball, [0, 0, 0.055, 0, 0, 1, 0], zero),
        ("coincident-solids", receiver, receiver, [0] * 7, zero),
        ("opposite-face-touch", receiver, receiver, [0, 0, 0.004, 0, 0, 1, 0], zero),
        ("annular-overlap", receiver, ring, [0, 0, 0.00148, 0, 0, 1, 0], annulus),
    ]
    results = []
    for name, p1, p2, pose, expected in probes:
        a, b = solid(p1, [0] * 7), solid(p2, pose)
        pf = pave(a, b)
        fallback = None
        try:
            regions = [section_chain(a, b, ORIGIN, pf)]
        except ValueError as error:
            fallback = str(error)
            regions = extract(a, b, moment_origin=ORIGIN, filler=pf)
        computed = moments(regions)
        errors = [float(abs(u - v).upper()) for u, v in zip(computed, expected)]
        if any(error > float(arb(tol)) for error, tol in zip(errors, TOLERANCES)):
            raise ArithmeticError(f"Boundary control failed {name}: {errors}")
        if name == "annular-overlap" and fallback is not None:
            raise ArithmeticError("Annular crossing unexpectedly unresolved")
        results.append(dict(case=name, fallback=fallback, analytic_abs_error_upper=errors))
    return results


def cases(holdout=False):
    if holdout:
        poses_path = ROOT / "results/aes/cpu-bezier/boundary/poses.json"
        initial = {(1, 6251), (2, 16), (2, 43751)}
        for stage in json.loads(poses_path.read_bytes())["stages"]:
            number = stage["stage"]
            eligible = [k for k in stage["steps"] if (number, k) not in initial]
            chosen = sorted(
                eligible, key=lambda k: sha256(f"0d2e93c/section/{number}/{k}".encode()).digest()
            )[:2]
            for step in chosen:
                pose = stage["poses"][stage["steps"].index(step)]
                paths = [ROOT / "results/gears/models" / (n + ".step") for n in stage["parts"]]
                yield f"held-stage{number}-{step}", paths, [pose[:7], pose[7:]], None, None
        return
    for family, parts in PAIRS.items():
        paths = [ROOT / "results" / (p + ".step") for p in parts]
        for i, depth in enumerate(DEPTHS):
            moving, ideal = geometry(family, i)
            yield f"{family}/{depth}", paths, [[0] * 7, moving], ideal, None
    for path in sorted(FIXTURES.glob("stage*.json")):
        if path.stem.endswith("-reference"):
            continue
        data = json.loads(path.read_bytes())
        paths = [ROOT / "results/gears/models" / name for name in data["solids"]]
        if any(sha256(p.read_bytes()).hexdigest() != data["solids"][p.name] for p in paths):
            raise ValueError("Reducer STEP input fingerprint mismatch")
        for r in data["regions"]:
            r["center_mm"] = ORIGIN
        yield path.stem, paths, [data["pose"][:7], data["pose"][7:]], None, data["regions"]


def run(rounds, holdout=False, native_control=False):
    flint.ctx.prec = 192
    rows = []
    inputs = chain(cases(), cases(True)) if native_control else cases(holdout)
    for name, paths, poses, ideal, archive in inputs:
        a, b = [solid(p, pose) for p, pose in zip(paths, poses, strict=True)]
        trials = []
        for trial in range(rounds + 1):
            # Prepare intersections once per pair. The same cost is charged to each path.
            # Alternate consumers to expose any dependence on a previously used filler.
            start = perf_counter_ns()
            pf = pave(a, b)
            prepare_time = perf_counter_ns() - start
            runs = {}
            chains = {}
            values = {}
            for method in ("common", "section") if trial % 2 == 0 else ("section", "common"):
                start = perf_counter_ns()
                fallback = None
                if method == "section":
                    try:
                        regions = [section_chain(a, b, ORIGIN, pf)]
                    except ValueError as error:
                        fallback = str(error)
                        regions = extract(a, b, moment_origin=ORIGIN, filler=pf)
                else:
                    regions = (
                        native_common_chains(a, b, ORIGIN, pf)
                        if native_control
                        else extract(a, b, moment_origin=ORIGIN, filler=pf)
                    )
                built = perf_counter_ns()
                value = moments(regions)
                elapsed = perf_counter_ns() - start
                if any(not x.is_finite() or x.rad().upper().fmpq() > t for x, t in zip(value, TOLERANCES)):
                    raise ArithmeticError("Returned aggregate exceeds required radius")
                chains[method] = regions
                values[method] = value
                runs[method] = dict(
                    post_ns=elapsed,
                    chain_ns=built - start,
                    total_ns=prepare_time + elapsed,
                    chains=len(regions),
                    fallback=fallback,
                )
            lhs, rhs = (signed_spans(chains[m]) for m in ("common", "section"))
            diff = [float(abs(x - y).upper()) for x, y in zip(values["common"], values["section"])]
            same = all(x.overlaps(y) for x, y in zip(values["common"], values["section"]))
            if lhs != rhs or not same:
                raise ArithmeticError(f"Section and complete Boolean disagree on {name}, trial {trial}")
            record = dict(
                prepare_ns=prepare_time,
                runs=runs,
                identical_oriented_spans=lhs == rhs,
                intersecting_output_intervals=same,
                abs_difference_upper=diff,
            )
            if trial:
                trials.append(record)
        held = name.startswith("held-")
        if held:
            # Independently reconstruct with a fresh default Boolean and fresh posed shapes.
            fresh = [solid(p, pose) for p, pose in zip(paths, poses, strict=True)]
            archive = extract(*fresh, moment_origin=ORIGIN)
        ref = ideal if archive is None else moments(archive)
        refdiff = [float(abs(x - y).upper()) for x, y in zip(values["section"], ref)]
        if archive is not None and signed_spans(archive) != rhs:
            raise ArithmeticError(f"Section differs from independently reconstructed curves on {name}")
        if any(error > float(arb(tol)) for error, tol in zip(refdiff, TOLERANCES)):
            raise ArithmeticError(f"Geometry exceeded the independent reference tolerance on {name}")
        counters = Counter(abs(v) for v in rhs.values())
        rows.append(
            dict(
                case=name,
                step_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in paths},
                poses=poses,
                reference_kind=(
                    "fresh default Boolean"
                    if held
                    else ("closed-form surfaces" if ideal else "archived Boolean curves")
                ),
                reference_abs_difference_upper=refdiff,
                signed_span_magnitudes=dict(sorted(counters.items())),
                archive_matches_spans=None if archive is None else signed_spans(archive) == rhs,
                bounds=[[str(x.lower().fmpq()), str(x.upper().fmpq())] for x in values["section"]],
                trials=trials,
                medians={
                    m: {
                        k: median(r["runs"][m][k] for r in trials)
                        for k in ("post_ns", "chain_ns", "total_ns")
                    }
                    for m in ("common", "section")
                },
            )
        )
        print(
            name,
            rows[-1]["medians"],
            "same chain",
            lhs == rhs,
            "fallback",
            runs["section"]["fallback"],
            flush=True,
        )
    return dict(
        rounds=rounds,
        boolean_baseline=(
            "BOPAlgo_BOP native Origins reverse map"
            if native_control
            else "BRepAlgoAPI_Common Modified history"
        ),
        ocp=OCP.__version__,
        flint=flint.__FLINT_VERSION__,
        origin_mm=ORIGIN,
        boundary_controls=boundary_controls() if holdout or native_control else None,
        holdout_selection=(
            "Lowest two SHA-256 keys 0d2e93c/section/{stage}/{step} per stage after excluding original three fixtures."
            if holdout or native_control
            else None
        ),
        output="Whole-pair aggregate signed area vector and geometric moment about a prescribed origin",
        timing="STEP read and pose excluded. One warm-up then alternating downstream builder order; per paired trial a fresh common intersection cost is counted identically for both routes.",
        cases=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument(
        "--native-control", action="store_true", help="Use the native reverse owner map on all nineteen poses"
    )
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Expected at least one timed repeat")
    args.output.write_text(
        json.dumps(run(args.rounds, args.holdout, args.native_control), indent=1, allow_nan=False) + "\n",
        encoding="utf8",
    )
