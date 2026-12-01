"""Verify the four plotted commercial histories directly against the native plot files."""

import csv
import hashlib
import json

import numpy as np

from commercial_shuttle import PUBLISHED, plot_channels


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(stem):
    rawdir = PUBLISHED / "commercial"
    path = PUBLISHED / "cases" / (stem + ".csv")
    info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    rawmeta = json.loads((rawdir / (stem + ".json")).read_text(encoding="utf-8"))
    assert info["csv_sha256"] == sha256(path)
    for filename, digest in rawmeta["artifact_sha256"].items():
        assert sha256(rawdir / filename) == digest
    assert rawmeta["maximum_internal_step_s"] == 0.000125 and rawmeta["output_step_s"] == 0.0005
    columns = plot_channels(rawdir / (stem + ".rplt"))
    native = columns[
        rawmeta["raw_force_channel"] if "raw_force_channel" in rawmeta else rawmeta["raw_force_channels"][1]
    ]
    rawcsv = np.genfromtxt(rawdir / (stem + ".csv"), delimiter=",", names=True)
    np.testing.assert_array_equal(rawcsv[rawmeta["measured"]], native)
    np.testing.assert_array_equal(rawcsv["time_s"], columns["TIME"])
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        data = np.array(list(reader), dtype=float)
    label = "RecurDyn native"
    assert info["x_label"] == "Time (s)" and data.shape[0] == info["samples"] == rawmeta["samples"]
    np.testing.assert_array_equal(data[:, 0], columns["TIME"])
    np.testing.assert_array_equal(data[:, header.index(label)], native)
    reference = data[:, header.index(info["reference_name"])]
    metrics = {
        "rms": float(np.sqrt(np.mean((native - reference) ** 2))),
        "max_abs": float(np.max(abs(native - reference))),
        "sampled_max": float(max(native)),
        "sampled_min": float(min(native)),
    }
    for k, num in metrics.items():
        np.testing.assert_equal(num, info["metrics"][label][k])
    rms_from_commercial_run = next(
        v for k, v in rawmeta["step_refinement"].items() if k.startswith("coarse_")
    )
    np.testing.assert_equal(metrics["rms"], rms_from_commercial_run)
    return {
        "frames": len(native),
        "native_rplt_sha256": sha256(rawdir / (stem + ".rplt")),
        "plotted_csv_sha256": sha256(path),
        "time_max_abs_difference_s": 0.0,
        "force_max_abs_difference_N": 0.0,
        "rms_vs_catalog_reference_N": metrics["rms"],
    }


if __name__ == "__main__":
    report = {
        "audit": "Exact row-by-row comparison of the native RecurDyn time and normal-force channels with the plotted 125 microsecond histories and reported force metrics.",
        "cases": {stem: check(stem) for stem in ("P01", "P02", "P05", "P06")},
    }
    (PUBLISHED / "commercial/verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(sum(s["frames"] for s in report["cases"].values()), "plotted frames verified")
