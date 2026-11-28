"""Directional extension of Wang et al.'s 2026 isotropic fibers for two touching planar faces."""

import argparse
import json
from pathlib import Path

import numpy as np


def run():
    budgets = (1024, 16384, 100000, 800000)
    rows = []
    for seed in range(32):
        rng = np.random.default_rng(seed)
        drawn = 0
        left = right = 0.0
        for count in budgets:
            while drawn < count:
                batch = min(32768, count - drawn)
                s = rng.random((batch, 5))
                x, y, z = (s[:, :3] * 2 - 1).T
                dz = 2 * s[:, 3] - 1
                azimuth = 2 * np.pi * s[:, 4]
                t = np.divide(-z, dz, out=np.full(batch, np.inf), where=dz != 0)
                crossing = (t >= 0) & (t <= 1)
                horiz = t[crossing] * np.sqrt(1 - dz[crossing] ** 2)
                X = 2 * x[crossing] + horiz * np.cos(azimuth[crossing])
                Y = 2.75 * y[crossing] + horiz * np.sin(azimuth[crossing])
                hit = (np.abs(X) < 1) & (np.abs(Y) < 1.75)
                flux = -(0.75 + Y[hit]) / np.abs(dz[crossing][hit])
                left += np.minimum(0, flux).sum()
                right += np.maximum(0, flux).sum()
                drawn += batch
            rows.append(dict(seed=seed, fibers=count, left=44 * left / count, right=44 * right / count))
    return dict(
        target="Touching boxes, 1-mm fibers in a centered 4 by 5.5 by 2 mm box",
        exact=[-6.25, 1.0],
        algorithm="Wang, Xu and Xue (2026) Eq. 22 and App. A-B, applying positive and negative "
        "parts of normal speed separately at coincident root events.",
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(), indent=1, allow_nan=False) + "\n", encoding="utf8")
