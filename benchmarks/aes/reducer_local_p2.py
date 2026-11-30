"""Local sampled-P2 reducer contact, using the full-solid pressure law."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import manifold3d as mf
import numpy as np

from reducer_curved_mesh import AUDIT, load_solid, placement, region_data
from cpu_cad_pressure_report import wrench


class LocalPair:
    def __init__(self, folder, stage, n, sectors=64):
        if sectors < 3 or n < 1:
            raise ValueError("Expected at least three sectors and positive subdivisions")
        self.base = [load_solid(folder / (s + ".npz"), n, False) for s in stage["parts"]]
        self.radius = [np.linalg.norm(s.to_mesh64().vert_properties[:, :2], axis=1).max() for s in self.base]
        self.z = [np.asarray(s.bounding_box())[[2, 5]] for s in self.base]
        self.reach = 2000 * stage["limit_m"]
        self.sectors = sectors
        self.caches = [{}, {}]
        self.distance = None

    def query(self, pose):
        transforms = [placement(pose[:7]), placement(pose[7:])]
        delta = transforms[1][:2, 3] - transforms[0][:2, 3]
        distance = np.linalg.norm(delta)
        if self.distance is None:
            self.distance = distance
        if not np.isfinite(distance) or abs(distance - self.distance) > 1e-8 or distance <= 0:
            raise ValueError("This sector cache requires fixed, distinct shaft centers")
        caps = [z + t[2, 3] for z, t in zip(self.z, transforms)]
        if not np.allclose(*caps, atol=1e-7, rtol=0):
            raise ValueError("Expected coincident gear end planes")
        solids, ids = [], []
        for i, t in enumerate(transforms):
            axis = t[:2, :2].T @ (delta if i == 0 else -delta)
            sector = round(np.arctan2(axis[1], axis[0]) * self.sectors / (2 * np.pi)) % self.sectors
            cache = self.caches[i]
            if sector not in cache:
                angle = sector * 2 * np.pi / self.sectors
                normal = [np.cos(angle), np.sin(angle), 0.0]
                # The opposing radial envelope encloses its entire sampled solid.
                # Leave space for every finite exit ray, including roundoff.
                offset = self.distance * np.cos(np.pi / self.sectors) - self.radius[1 - i] - self.reach - 1e-6
                cap = self.base[i].trim_by_plane(normal, offset).as_original()
                if cap.status() != mf.Error.NoError:
                    raise ValueError(f"Sector clipping failed: {cap.status()}")
                cache[sector] = cap
            cap = cache[sector]
            solids.append(cap.transform(t))
            ids.append(cap.original_id())
        intersection = solids[0] ^ solids[1]
        if intersection.status() != mf.Error.NoError:
            raise ValueError(f"Local intersection failed: {intersection.status()}")
        return [region_data(p, *ids, caps[0], solids, self.reach) for p in intersection.decompose()]


def replay(folder, n, out, poses=AUDIT / "poses.json"):
    config = json.loads(poses.read_text())
    rows = []
    for stage in config["stages"]:
        pair = LocalPair(folder, stage, n)
        for step, pose in zip(stage["steps"], stage["poses"], strict=True):
            start = perf_counter()
            regions = pair.query(pose)
            result = wrench(regions, pose[7:10], pose[10:13], stage["stiffness_N_m"], stage["limit_m"], True)
            if result is None or not np.isfinite(result).all():
                raise ValueError(f"Invalid load at stage {stage['stage']}, step {step}")
            rows.append(
                dict(
                    stage=stage["stage"],
                    step=step,
                    regions=len(regions),
                    shaft_Nm=result[-1],
                    query_s=perf_counter() - start,
                )
            )
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit_retries(folder, n, events, out):
    stages = json.loads((AUDIT / "poses.json").read_text())["stages"]
    pairs = {}
    records = json.loads(events.read_text())
    for record in records:
        key = tuple(record["parts"])
        if key not in pairs:
            stage = next(s for s in stages if tuple(s["parts"]) == key)
            pairs[key] = LocalPair(folder, stage, n)
        pair = pairs[key]
        pose = record["pose"]
        solids = [s.transform(placement(p)) for s, p in zip(pair.base, (pose[:7], pose[7:]))]
        common_z = pair.z[0] + pose[2] * 1000
        intersection = solids[0] ^ solids[1]
        if intersection.status() != mf.Error.NoError:
            raise RuntimeError(str(intersection.status()))
        pieces = intersection.decompose()
        record["whole_components"] = len(pieces)
        failures = []
        for piece in pieces:
            try:
                region_data(piece, *(s.original_id() for s in pair.base), common_z, solids, pair.reach)
            except ValueError as error:
                failures.append(str(error))
        record["whole_failures"] = failures
    out.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--subdivisions", type=int, default=5)
    parser.add_argument("--poses", type=Path, default=AUDIT / "poses.json")
    parser.add_argument(
        "--audit-retries", type=Path, help="Recheck rejected local trial poses on whole solids"
    )
    args = parser.parse_args()
    if args.audit_retries:
        audit_retries(args.folder, args.subdivisions, args.audit_retries, args.out)
    else:
        replay(args.folder, args.subdivisions, args.out, args.poses)
