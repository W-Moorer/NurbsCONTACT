"""Compare NIST nominal hole spacings with independent pre-release wrist distances."""

import argparse
import io
from itertools import combinations, permutations
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import trimesh


def nominal_centers(archive):
    with ZipFile(archive) as z:
        plate = trimesh.load(
            io.BytesIO(z.read("GMC_Laser_Plate_Virtual.STL")), file_type="stl"
        )
    vertices = plate.vertices
    heights = vertices[:, 2]
    faces = plate.faces[np.isclose(heights[plate.faces], heights.max()).all(axis=1)]
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = edges[counts == 1]
    graph = coo_matrix((np.ones(len(boundary)), boundary.T), shape=(len(vertices),) * 2)
    _, tags = connected_components(graph, directed=False)
    centers = {}
    for component in np.unique(tags[boundary]):
        xy = vertices[tags == component, :2]
        if len(xy) < 16:
            continue
        center = np.linalg.lstsq(
            np.c_[2 * xy, np.ones(len(xy))], np.sum(xy**2, axis=1), rcond=None
        )[0][:2]
        radii = np.linalg.norm(xy - center, axis=1)
        for peg in [4, 8, 12, 16]:
            if abs(2 * radii.mean() - (peg + 0.2)) < 0.05 and np.ptp(radii) < 0.04:
                if peg in centers:
                    raise ValueError("Ambiguous nominal hole")
                centers[peg] = center
    if len(centers) != 4:
        raise ValueError("Expected four nominal round-peg holes")
    return centers


def compare(archive, out):
    centers = nominal_centers(archive)
    data = json.loads((out / "insertion-summary.json").read_text())
    distances = data["pre_release_wrist_distances_mm"]
    pairs = list(combinations(range(4), 2))
    ordered = [f"{i+1}-{j+1}" for i, j in pairs]
    rankings = {}
    for record, measured in distances.items():
        options = []
        for assignment in permutations(sorted(centers)):
            nominal = np.array(
                [
                    np.linalg.norm(centers[assignment[i]] - centers[assignment[j]])
                    for i, j in pairs
                ]
            )
            residual = np.array([measured[k] for k in ordered]) - nominal
            options.append(
                dict(
                    peg_diameters_mm=assignment,
                    distance_rmse_mm=float(np.sqrt(np.mean(residual**2))),
                    wrist_minus_nominal_mm=dict(zip(ordered, residual.tolist())),
                )
            )
        rankings[record] = sorted(options, key=lambda a: a["distance_rmse_mm"])[:2]
    # The assignment below is a geometric inference. The training record contains
    # unsuccessful insertions. Wrist-to-peg offsets can change between grasps.
    result = dict(
        centers_mm={str(k): v.tolist() for k, v in centers.items()},
        best_and_second_by_record=rankings,
    )
    (out / "insertion-registration.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(
        [
            (k, v[0]["peg_diameters_mm"], v[0]["distance_rmse_mm"])
            for k, v in rankings.items()
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    compare(args.archive, args.out)
