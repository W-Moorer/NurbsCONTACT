"""Count direct penetration sites in the components of the same faceted Boolean."""

import argparse
import json
from pathlib import Path

import manifold3d as mf
import numpy as np

from reducer_curved_mesh import linearized_mesh, placement, region_data
from cpu_cad_pressure_report import wrench


def sites(order):
    for i in range(order):
        for j in range(order - i):
            yield (i + 1 / 3) / order, (j + 1 / 3) / order
            if i + j + 1 < order:
                yield (i + 2 / 3) / order, (j + 2 / 3) / order


def coverage(stage, step, assets, n):
    pose = stage["poses"][stage["steps"].index(step)]
    triangles, solids = [], []
    for name, p in zip(stage["parts"], (pose[:7], pose[7:]), strict=True):
        points, faces = linearized_mesh(assets / (name + ".npz"), n)
        transform = placement(p)
        solid = mf.Manifold(mf.Mesh64(points, faces.astype(np.uint64))).as_original()
        solids.append(solid.transform(transform))
        points = points @ transform[:, :3].T + transform[:, 3]
        triangles.append(points[faces])
    if any(s.status() != mf.Error.NoError for s in solids):
        raise ValueError("invalid input solid")
    common = solids[0] ^ solids[1]
    if common.status() != mf.Error.NoError:
        raise ValueError("invalid intersection")
    pieces = sorted(common.decompose(), key=lambda p: p.volume())
    # Transformed solids retain their source IDs in the Boolean face provenance.
    ids = [int(s.to_mesh64().run_original_id[0]) for s in solids]
    caps = np.array(solids[0].bounding_box())[[2, 5]]
    reach = 2000 * stage["limit_m"]
    bounds = [np.array(p.bounding_box()).reshape(2, 3) for p in pieces]
    guard = 1e-7  # Millimetres, also used in the archived end-cap check.
    rows = []
    for piece, (lo, hi) in zip(pieces, bounds, strict=True):
        r = region_data(piece, *ids, caps, solids, reach)
        counts = {q: [] for q in (1, 2, 4, 8)}
        for side, tri in enumerate(triangles):
            take = ((tri.min(axis=1) <= hi + guard) & (tri.max(axis=1) >= lo - guard)).all(axis=1)
            ts = tri[take]
            ns = np.cross(ts[:, 1] - ts[:, 0], ts[:, 2] - ts[:, 0])
            ns /= np.linalg.norm(ns, axis=1)[:, None]
            cap = (abs(ns[:, 2]) > 1 - 1e-12) & (np.min(abs(ts[:, 0, 2, None] - caps), axis=1) < guard)
            ts, ns = ts[~cap], ns[~cap]
            for q in counts:
                candidates, hits = 0, 0
                for u, v in sites(q):
                    ps = ts[:, 0] + u * (ts[:, 1] - ts[:, 0]) + v * (ts[:, 2] - ts[:, 0])
                    mask = ((ps >= lo - guard) & (ps <= hi + guard)).all(axis=1)
                    candidates += int(mask.sum())
                    for p, normal in zip(ps[mask], ns[mask], strict=True):
                        hit = solids[1 - side].ray_cast(p, p - reach * normal)
                        if hit and hit[0].distance * reach > 1e-9 and np.dot(hit[0].normal, -normal) > 0:
                            # Helical tooth components can overlap in projection. A site belongs to
                            # this component only if its base surface crosses the component at the site.
                            cut = piece.ray_cast(p + 16 * guard * normal, p - 16 * guard * normal)
                            hits += any(
                                abs(h.distance - 0.5) * 32 * guard <= guard
                                and np.dot(h.normal, normal) > 1 - 1e-7
                                for h in cut
                            )
                counts[q].append(dict(sites_in_box=candidates, positive_exits=hits))
        rows.append(
            dict(
                volume_mm3=piece.volume(),
                box_mm=[lo.tolist(), hi.tolist()],
                depth_um=r[-1] * 1e6,
                isolated_torque_Nm=float(
                    wrench([r], pose[7:10], pose[10:13], stage["stiffness_N_m"], stage["limit_m"], True)[-1]
                ),
                base_and_target_counts=counts,
            )
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("poses", type=Path)
    p.add_argument("assets", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--subdivisions", type=int, default=6)
    args = p.parse_args()
    config = json.loads(args.poses.read_text())
    report = {s["stage"]: coverage(s, args.step, args.assets, args.subdivisions) for s in config["stages"]}
    args.output.write_text(
        json.dumps(dict(step=args.step, subdivisions=args.subdivisions, stages=report), indent=2) + "\n"
    )
