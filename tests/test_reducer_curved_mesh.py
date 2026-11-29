"""Analytic checks for the pressure integration used by the reducer mesh audit."""

from pathlib import Path
import sys

import numpy as np
import pytest

mf = pytest.importorskip("manifold3d")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "aes"))
from reducer_curved_mesh import region_data


def test_eccentric_overlap_and_swapped_owners():
    # A 0.01 mm overlap, two coincident axial caps and a 3 mm lateral moment arm.
    a = mf.Manifold.cube((1.01, 2, 2)).translate((-1, 2, -1)).as_original()
    b = mf.Manifold.cube((1, 6, 2)).translate((0, 0, -1)).as_original()
    cap_z = np.array([-1.0, 1.0])
    for bodies, sign in [((a, b), 1), ((b, a), -1)]:
        first, second = bodies
        patch = region_data(first ^ second, first.original_id(), second.original_id(), cap_z, bodies, 0.1)
        np.testing.assert_allclose(patch[:3], [5e-6, 3e-3, 0], rtol=0, atol=1e-14)
        np.testing.assert_allclose(patch[3:6], [sign, 0, 0], rtol=0, atol=1e-14)
        np.testing.assert_allclose(patch[6:9], 0, atol=1e-14)
        np.testing.assert_allclose(patch[-1], 1e-5, rtol=0, atol=1e-14)
        moment = 1e6 * patch[-1] * (np.cross(patch[:3], patch[3:6]) + patch[6:9])
        np.testing.assert_allclose(moment, [0, 0, -sign * 0.03], rtol=0, atol=1e-12)


def test_pressure_line_offset_from_volume_centroid():
    triangle = mf.CrossSection([[(-1, 0), (1, 0), (1, 2)]])
    a = triangle.extrude(2).translate((0, 0, -1)).as_original()
    b = mf.Manifold.cube((2, 4, 2)).translate((-2, -1, -1)).as_original()
    patch = region_data(a ^ b, a.original_id(), b.original_id(), np.array([-1.0, 1.0]), (a, b), 2.0)
    # B truncates the prism at x=0. The pressure resultant acts at y=1/2 mm,
    # whereas the triangular overlap has its centroid at y=1/3 mm.
    np.testing.assert_allclose(patch[:3], [-1e-3 / 3, 1e-3 / 3, 0], atol=1e-12)
    np.testing.assert_allclose(patch[3:6], [-1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(patch[6:9], [0, 0, 1e-3 / 6], atol=1e-12)
    np.testing.assert_allclose(patch[-1], 2e-3 / 3, atol=1e-12)
