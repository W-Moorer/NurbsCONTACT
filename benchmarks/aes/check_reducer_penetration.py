"""Verify depth, pressure moment and rigid covariance for an analytic overlapping box pair."""

import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


def check(exe):
    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype="<f8"
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype="<u4",
    )
    with TemporaryDirectory() as folder:
        asset = Path(folder) / "box.raymesh"
        angle = 0.37
        origin = np.array([2.0, -1.0, 0.4])
        normal = np.array([np.cos(angle), np.sin(angle), 0])
        across = np.array([-normal[1], normal[0], 0])
        first = [*origin, 0, 0, 1, angle]
        poses = [[*first, *(origin + gap * normal), 0, 0, 1, angle] for gap in (0.9, 1.1)]
        payload = "".join(" ".join(map(str, pose)) + "\n" for pose in poses)
        for count in (1, 2):
            points = np.vstack([vertices + [0, 3 * j, 0] for j in range(count)])
            tris = np.vstack([faces + 8 * j for j in range(count)])
            asset.write_bytes(
                struct.pack("<8sII", b"NCRAY001", len(points), len(tris))
                + points.astype("<f8").tobytes()
                + tris.astype("<u4").tobytes()
            )
            for q in (1, 2, 4):
                result = subprocess.run(
                    [exe, asset, asset, ".2", str(q)],
                    text=True,
                    input=payload,
                    capture_output=True,
                    check=True,
                )
                overlap, clear = map(json.loads, result.stdout.splitlines())
                assert overlap["resolved"] and len(overlap["regions"]) == count
                ordered = sorted(overlap["regions"], key=lambda r: r[:3] @ across)
                for j, region in enumerate(ordered):
                    center = origin + 0.95 * normal + (0.5 + 3 * j) * across + [0, 0, 0.5]
                    np.testing.assert_allclose(region, [*center, *normal, 0, 0, 0, 0.1], rtol=0, atol=3e-13)
                assert clear["resolved"] and not clear["regions"]


if __name__ == "__main__":
    check(sys.argv[1])
