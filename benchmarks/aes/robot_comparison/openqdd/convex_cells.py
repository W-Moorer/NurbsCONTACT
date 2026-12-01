"""Recover convex unions of the registered OpenQDD tetrahedra for MuJoCo."""
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull


def convex_cells(path: Path, axial_intervals: int):
    lines = path.read_text().splitlines()
    point_line = next(i for i, line in enumerate(lines) if line.startswith("POINTS "))
    cell_line = next(i for i, line in enumerate(lines) if line.startswith("CELLS "))
    xyz = np.loadtxt(lines[point_line + 1:cell_line]).reshape(-1, 3)
    count = int(lines[cell_line].split()[1])
    rows = np.loadtxt(lines[cell_line + 1:cell_line + 1 + count], dtype=int)
    if not np.all(rows[:, 0] == 4):
        raise ValueError("Expected tetrahedra from tooth_mesh.py")
    tet = rows[:, 1:]
    points = xyz[tet]
    volumes = abs(np.linalg.det(points[:, 1:] - points[:, :1])) / 6
    if np.any(volumes <= 0):
        raise ValueError("Degenerate registered tetrahedron")
    # The exporter emits twelve tetrahedra per axial/azimuthal cell.
    blocks = np.arange(count).reshape(axial_intervals, -1, 12)
    pieces = []
    added_volume = 0.

    def partition(block):
        nonlocal added_volume
        ids = block.ravel()
        pts = xyz[np.unique(tet[ids])]
        hull = ConvexHull(pts)
        volume = volumes[ids].sum()
        extra = hull.volume - volume
        if abs(extra) <= volume * 1e-8:
            pieces.append(pts[hull.vertices])
            added_volume += abs(extra)
            return
        # Split the proposed union until its convex hull matches the source
        # volume. A single positive-volume tetrahedron is already convex.
        axis = next(i for i, n in enumerate(block.shape) if n > 1)
        for half in np.array_split(block, 2, axis=axis):
            partition(half)

    for sector in range(blocks.shape[1]):
        partition(blocks[:, sector])
    return pieces, dict(tetrahedra=count, convex_cells=len(pieces),
                        convex_volume_relative_residual=added_volume / volumes.sum())
