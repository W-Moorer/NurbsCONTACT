"""Validate the contour enclosure with independent surface integrals and the archived STEP oracle."""

import argparse
from fractions import Fraction as Q
from itertools import permutations
import json
import math
from pathlib import Path

from pressure_contour_bounds import float_enclosure, integrate_region


def analytic():
    def region(arcs):
        return dict(center_mm=[0, 0, 0], face_edges=[list(range(1, len(arcs)+1))],
                    edges=[dict(id=i, spans=[arc]) for i, arc in enumerate(arcs, 1)])

    # The bilinear graph (u,v,2uv) has dS*n=(-2v,-2u,1) du dv.
    vertices = [(0,0,0,1), (1,0,0,1), (1,1,2,1), (0,1,0,1)]
    patch = region([[p, q] for p, q in zip(vertices, vertices[1:]+vertices[:1])])
    exact = [-1, -1, 1, Q(7,6), -Q(7,6), 0]
    values, unit, _ = integrate_region(patch, 0, 0)
    assert values == [[v, v] for v in exact] and unit is not None
    tiny = Q(1, 2**120)
    square = [(0,0,0,1), (tiny,0,0,1), (tiny,tiny,0,1), (0,tiny,0,1)]
    scaled = region([[p,q] for p,q in zip(square, square[1:]+square[:1])])
    _, normal, _ = integrate_region(scaled, 0, 0)
    assert normal is not None and normal[2] == (1,1)

    # A rational quadratic quarter circle has controls (1,0),(1,1),(0,1)
    # and weights (1,1,2). Rotation supplies the other three quarters.
    # Integrate the offset planar disk directly: A_z=pi, M=(2pi,-pi,0).
    arc = [(1,0,1), (1,1,1), (0,1,2)]
    circles = []
    for _ in range(4):
        circles.append([(x+1,y+2,0,w) for x,y,w in arc])
        arc = [(-y,x,w) for x,y,w in arc]
    disk = region(circles)
    tol = Q(1, 10**6)
    bounds, unit, leaves = integrate_region(disk, tol, tol)

    def arctan_bounds(x):
        terms = [(-1)**j*x**(2*j+1)/(2*j+1) for j in range(22)]
        return sum(terms), sum(terms[:-1])

    a, b = arctan_bounds(Q(1,5)), arctan_bounds(Q(1,239))
    pi = (16*a[0]-4*b[1], 16*a[1]-4*b[0])
    expected = [(0,0), (0,0), pi, (2*pi[0],2*pi[1]), (-pi[1],-pi[0]), (0,0)]
    for (lo, hi), (x, y) in zip(bounds, expected, strict=True):
        assert lo <= x <= y <= hi and hi-lo <= 2*tol
    assert unit is not None
    disk["face_edges"].append([-e for e in disk["face_edges"][0]])
    zero, invalid, _ = integrate_region(disk, tol, tol)
    assert invalid is None and all(a == b == 0 for a, b in zero)
    return dict(bilinear_surface_six_integrals=list(map(str,exact)), disk_component_radius_limit=float(tol),
                disk_actual_max_radius=max(float((hi-lo)/2) for lo, hi in bounds),
                disk_scalar_leaves=leaves, cancelled_chain="exact zero; normalized direction unresolved")


def evaluate(fixture, reference):
    reg = fixture["regions"]
    oracle = reference["patches"]
    if not reference["resolved"] or len(reg) != len(oracle):
        raise ValueError("Different or incomplete overlap components")
    centers = [r["center_mm"] for r in reg]
    # These reducer poses have at most four regions; match without ordering assumptions.
    if len(reg) > 7:
        raise ValueError("Use a polynomial-time assignment for larger fixtures")
    def center_error(i, j):
        return math.dist(centers[i], [1000*x for x in oracle[j][:3]])
    matching = min(permutations(range(len(reg))), key=lambda p: sum(center_error(i,j) for i,j in enumerate(p)))
    rows = []
    for i, (r, j) in enumerate(zip(reg, matching, strict=True)):
        raw, unit, leaves = integrate_region(r, Q(1, 10**7), Q(1, 10**6))
        if unit is None:
            raise ValueError("A normalized contact direction was not resolved")
        native = oracle[j]
        unit_intervals = [float_enclosure(lo, hi) for lo,hi in unit]
        center = [sum(box)/2 for box in unit_intervals]
        incidences = [abs(k) for face in r["face_edges"] for k in face]
        kept = [e for e in r["edges"] if e["coefficient"]]
        spans = {e["id"]:len(e["spans"]) for e in r["edges"]}
        rows.append(dict(region=i, reference_region=j, center_difference_mm=center_error(i,j),
                         face_edge_visits=len(incidences), surviving_edges=len(kept),
                         spans_before=sum(spans[k] for k in incidences), spans_after=sum(len(e["spans"]) for e in kept),
                         nonconstant_weight_spans=sum(any(p[3] != arc[0][3] for p in arc)
                                                      for e in kept for arc in e["spans"]),
                         area_moment_exact=all(a==b for a,b in raw), component_leaves=leaves,
                         area_moment_boxes=[float_enclosure(lo,hi) for lo,hi in raw],
                         unit_normal_and_arm_mm=unit_intervals, normal_difference=math.dist(center[:3],native[3:6]),
                         arm_difference_mm=math.dist(center[3:], [1000*x for x in native[6:9]])))
    return dict(stage=fixture["stage"], step=fixture["step"], rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixtures", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    cases = []
    for path in sorted(a.fixtures.glob("stage*.json")):
        if path.stem.endswith("-reference"):
            continue
        ref = path.with_name(path.stem+"-reference.json")
        cases.append(evaluate(json.loads(path.read_text()), json.loads(ref.read_text())))
    if not cases:
        raise ValueError("No STEP fixture pairs")
    a.output.write_text(json.dumps(dict(analytic=analytic(), cases=cases), indent=1, allow_nan=False)+"\n",
                        encoding="utf-8")
