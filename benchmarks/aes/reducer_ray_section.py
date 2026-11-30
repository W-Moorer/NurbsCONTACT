"""Plot the smallest straight-tooth mesh overlap and the actual ray origins at step 501."""

import argparse
import json
from pathlib import Path

import manifold3d as mf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reducer_curved_mesh import linearized_mesh, placement
from reducer_ray_coverage import sites


def draw(poses, assets, output):
    stage = json.loads(poses.read_text())["stages"][0]
    pose = stage["poses"][stage["steps"].index(501)]
    solids, triangles = [], []
    for name, body in zip(stage["parts"], (pose[:7], pose[7:]), strict=True):
        pts, faces = linearized_mesh(assets / (name + ".npz"), 6)
        tr = placement(body)
        solids.append(mf.Manifold(mf.Mesh64(pts, faces.astype(np.uint64))).transform(tr))
        triangles.append((pts @ tr[:, :3].T + tr[:, 3])[faces])
    common = solids[0] ^ solids[1]
    if common.status() != mf.Error.NoError:
        raise ValueError("invalid mesh intersection")
    piece = min(common.decompose(), key=lambda p: p.volume())
    (ring,) = piece.slice(0).to_polygons()
    origin = ring.mean(axis=0)
    _, basis = np.linalg.eigh(np.cov((ring - origin).T))
    basis = basis[:, ::-1]
    project = lambda xy: (xy - origin) @ basis * 1000  # mm to micrometres
    border = project(ring)
    clouds = {}
    for side, tri in enumerate(triangles):
        t = tri[
            ((tri[:, :, :2].min(axis=1) < origin + 0.25) & (tri[:, :, :2].max(axis=1) > origin - 0.25)).all(
                axis=1
            )
        ]
        cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        # Spur flanks are extruded through the face width. Project the ray origins along the shaft.
        t = t[np.abs(cross[:, 2]) < 1e-10 * np.linalg.norm(cross, axis=1)]
        for q in (2, 8):
            xy = np.vstack(
                [(t[:, 0] + u * (t[:, 1] - t[:, 0]) + v * (t[:, 2] - t[:, 0]))[:, :2] for u, v in sites(q)]
            )
            clouds[side, q] = project(np.unique(xy.round(9), axis=0))
    near = [np.min(np.linalg.norm(clouds[side, 2], axis=1)) for side in (0, 1)]
    half = max(1.4 * max(near), 2 * np.ptp(border[:, 0]))
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.3), sharex=True, sharey=True, layout="constrained")
    for ax, q in zip(axes, (2, 8), strict=True):
        ax.fill(
            *border.T, facecolor="#c0d9cf", edgecolor="#305b53", lw=1.1, label="Faceted overlap at mid-width"
        )
        for side, (color, mark, label) in enumerate(
            (("#b24a36", "o", "Pinion origins"), ("#273f77", "+", "Gear origins"))
        ):
            cloud = clouds[side, q]
            ax.scatter(*cloud.T, color=color, marker=mark, s=25, label=label)
        ax.set_xlim(-half, half)
        ax.set_title(f"{q*q} rays per subtriangle", loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    visible = np.vstack([x[np.abs(x[:, 0]) <= half] for x in clouds.values()] + [border])
    # Restrict the normal range to the neighborhood of this flank.
    local = visible[np.abs(visible[:, 1]) <= max(2, 5 * np.ptp(border[:, 1]))]
    pad = max(0.15, 0.12 * np.ptp(local[:, 1]))
    axes[0].set_ylim(local[:, 1].min() - pad, local[:, 1].max() + pad)
    axes[1].set_xlabel("Tangential position (µm)")
    fig.supylabel("Normal position (µm)", fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=8)
    fig.savefig(output, dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("poses", "assets", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    draw(args.poses, args.assets, args.output)
