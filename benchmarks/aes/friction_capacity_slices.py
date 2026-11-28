"""Independent area-slice calculation for archived curved friction capacity queries."""

import argparse
import json
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


def segments(cap, origin, subdivisions):
    edges = []
    for arc in cap["spans"]:
        points = np.asarray(arc)
        if len(arc) == 2:
            xy = points[:, :2] - origin
        else:
            t = np.linspace(0, 1, subdivisions + 1)
            n = len(arc) - 1
            basis = (
                np.stack([comb(n, j) * (1 - t) ** (n - j) * t**j for j in range(n + 1)], axis=1)
                * points[:, 3]
            )
            xy = (basis @ (points[:, :2] - origin)) / np.sum(basis, axis=1)[:, None]
            xy[0], xy[-1] = points[0, :2] - origin, points[-1, :2] - origin
        edges.extend(zip(xy[:-1], xy[1:]))
    return np.asarray(edges)


def slice_oracle(edges, cy, order):
    # Even-odd fill at horizontal slices, including holes and disconnected parts.
    # Split at every endpoint height and the reference centre's height.
    y0, y1 = edges[:, 0, 1], edges[:, 1, 1]
    xmin = edges[:, 0, 0]
    low, high = np.minimum(y0, y1), np.maximum(y0, y1)
    heights = np.unique(np.r_[y0, y1, cy])
    z, w = np.polynomial.legendre.leggauss(order)
    windows = []
    for a, b in zip(heights[:-1], heights[1:]):
        active = (low <= a) & (high >= b) & (low < high)
        if not np.any(active):
            continue
        y = a + (b - a) * (z + 1) / 2
        d = (edges[active, 1, 0] - xmin[active]) / (y1[active] - y0[active])
        xx = xmin[active] + (y[:, None] - y0[active]) * d
        xx.sort(axis=1)
        if xx.shape[1] % 2:
            raise ValueError("Unpaired horizontal crossing")
        for j in range(0, xx.shape[1], 2):
            windows.append(np.array([y, w * (b - a) / 2, xx[:, j], xx[:, j + 1]]))
    y, weight, a, b = np.concatenate(windows, axis=1)
    area = weight @ (b - a)

    def evaluate(lam):
        cx, cy = -lam[1], lam[0]
        v = y - cy
        aa, bb = a - cx, b - cx
        ra, rb = np.hypot(aa, v), np.hypot(bb, v)
        active = v != 0
        dv = np.zeros_like(v)
        dv[active] = v[active] * (
            np.arcsinh(bb[active] / abs(v[active])) - np.arcsinh(aa[active] / abs(v[active]))
        )
        fx = -(weight @ dv) / area
        fy = weight @ (rb - ra) / area
        support = weight @ (bb * rb - aa * ra + v * dv) / (2 * area)
        return np.array([fx, fy]), support + cx * fy - cy * fx

    return evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("certificate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    geom = json.loads(args.geometry.read_text())
    cert = json.loads(args.certificate.read_text())
    cap = geom["caps"][cert["cap"]]
    origin = np.array([float(Fraction(x)) for x in cert["origin"]])
    result = []
    for n in (8, 32, 128):
        e = segments(cap, origin, n)
        for row in cert["rows"]:
            force = np.array([float(Fraction(x)) for x in row["force"]])
            oracle = slice_oracle(e, float(Fraction(row["multiplier"][0])), 12)
            # Query the target force independently, starting at the reference origin.
            fit = least_squares(
                lambda v: oracle(v)[0] - force, np.zeros(2), gtol=1e-15, xtol=1e-15, ftol=1e-15
            )
            f, m = oracle(fit.x)
            ref = float(Fraction(row["maximum"][0]))
            result.append(
                dict(
                    subdivisions=n,
                    force=row["force"],
                    force_error=float(np.linalg.norm(f - force)),
                    torque=m,
                    absolute_difference=abs(m - ref),
                    multiplier=fit.x.tolist(),
                )
            )
    args.output.write_text(json.dumps(dict(case=cert["case"], rows=result), indent=1) + "\n")
