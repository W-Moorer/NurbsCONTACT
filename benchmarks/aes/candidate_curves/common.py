"""Write one trace on one physical coordinate and keep the information needed to audit it."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def write_case(
    out,
    case_id,
    title,
    family,
    kind,
    x,
    reference,
    curves,
    *,
    x_label,
    y_label,
    reference_name,
    configuration,
    evidence,
    note,
    sources,
    extra=None,
):
    folder = Path(out) / "cases"
    folder.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, dtype=float)
    ref = np.asarray(reference, dtype=float)
    if (
        x.ndim != 1
        or ref.shape != x.shape
        or len(x) < 3
        or not np.all(np.diff(x) > 0)
        or not np.isfinite(x).all()
        or not np.isfinite(ref).all()
    ):
        raise ValueError(f"{case_id}: invalid common coordinate or reference")
    if not curves or reference_name in curves:
        raise ValueError(f"{case_id}: missing or ambiguous comparison")
    columns = [x, ref]
    metrics = {}
    for label, values in curves.items():
        values = np.asarray(values, dtype=float)
        if values.shape != x.shape or not np.isfinite(values).all():
            raise ValueError(f"{case_id}: invalid output from {label}")
        diff = values - ref
        columns.append(values)
        metrics[label] = dict(
            rms=float(np.sqrt(np.mean(diff**2))),
            max_abs=float(max(abs(diff))),
            sampled_max=float(max(values)),
            sampled_min=float(min(values)),
        )
    path = folder / f"{case_id}.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([x_label, reference_name, *curves])
        writer.writerows(zip(*columns, strict=True))
    obj = dict(
        id=case_id,
        title=title,
        family=family,
        kind=kind,
        x_label=x_label,
        y_label=y_label,
        reference_name=reference_name,
        methods=list(curves),
        samples=len(x),
        reference_range=[float(min(ref)), float(max(ref))],
        configuration=configuration,
        evidence=evidence,
        note=note,
        sources=sources,
        metrics=metrics,
        csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        extra=extra or {},
    )
    (folder / f"{case_id}.json").write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return obj
