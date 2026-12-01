"""Audit the nominal continuous radial spring at each engine's recorded Moveo pose."""

import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

RESULTS = Path(__file__).resolve().parents[4] / "results/aes/robot-comparison/split-host"
# Independent specification of the benchmark geometry and single spring in model.py (SI).
PIN_RADIUS = 0.00395
BORE_RADIUS = 0.004
BEARING_WIDTH = 0.007
STIFFNESS = 200_000.0
LOCAL_COM = np.array([0.052, 0.0, 0.004])


def audit(trace, span):
    attitudes = np.column_stack([trace["quat_" + s] for s in "xyzw"])
    xyz = np.column_stack([trace["com_" + s + "_m"] for s in "xyz"])
    rotation = Rotation.from_quat(attitudes)
    origin = xyz - rotation.apply(LOCAL_COM)
    axis = rotation.apply([0, 0, 1])
    if np.any(np.abs(axis[:, 2]) < 1.e-8):
        raise ValueError("Horizontal pin axis is outside the scope of this sectional bound")
    slope = axis[:, :2] / axis[:, 2, None]
    section_radius = PIN_RADIUS / np.abs(axis[:, 2])
    for name, center in (("lower", -span / 2), ("upper", span / 2)):
        # Axis offset is affine in z. Its norm reaches a maximum at a band endpoint.
        offsets = [np.linalg.norm(origin[:, :2] + (z - origin[:, 2, None]) * slope, axis=1)
                   for z in (center - BEARING_WIDTH / 2, center + BEARING_WIDTH / 2)]
        depth_bound = np.maximum(*offsets) + section_radius - BORE_RADIUS
        force_bound = STIFFNESS * np.maximum(depth_bound, 0)
        reported = np.abs(trace[name + "_contact_x_N"])
        excess = reported - force_bound
        i = np.argmax(excess)
        yield (name, len(trace), trace["time_s"][i] * 1000, depth_bound[i] * 1.e6,
               force_bound[i], reported[i], max(0.0, excess[i]))


def main():
    meta = json.loads((RESULTS / "provenance.json").read_text(encoding="utf-8"))
    span = meta["input_records"]["moveo"]["span_m"]
    sources = dict(meta["traces"]["moveo"])
    sources["mujoco-matched"] = meta["moveo_matched_supplement"]
    sources["reference"] = {"file": "data/moveo-reference.csv.gz",
                            "source_csv_sha256": meta["moveo_reference"]["sha256"]}
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("engine", "bearing", "samples", "time_of_max_excess_ms", "radial_depth_upper_um",
                     "force_upper_N", "abs_reported_fx_N", "max_positive_excess_N"))
    for engine, source in sources.items():
        raw = gzip.decompress((RESULTS / source["file"]).read_bytes())
        if hashlib.sha256(raw).hexdigest() != source["source_csv_sha256"]:
            raise ValueError(f"Unexpected trace for {engine}")
        trace = np.genfromtxt(io.BytesIO(raw), names=True, delimiter=",")
        np.testing.assert_allclose(trace["time_s"], np.arange(401) * 0.0001, rtol=0, atol=1.e-9)
        if not np.isfinite(trace.view(float)).all():
            raise ValueError(f"Nonfinite input for {engine}")
        for bearing, count, *values in audit(trace, span):
            writer.writerow((engine, bearing, count, *(f"{v:.9f}" for v in values)))


if __name__ == "__main__":
    main()
