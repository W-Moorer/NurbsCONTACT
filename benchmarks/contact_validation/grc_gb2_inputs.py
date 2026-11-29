"""Recover the public GB2 assembly, drawings and rated static-load recordings."""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
import io
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
import shutil
import zipfile

import numpy as np
from nptdms import TdmsFile
from openpyxl import load_workbook


FILES = {
    "gb2-solidworks.zip": (
        "3D Models.zip",
        "20170427024250",
        "bab027f8c2b4c28f6052f55114eb7a62c902d389e7e3299af907512304b9a981",
    ),
    "gb2-drawings.zip": (
        "2D Drawings.zip",
        "20170427024238",
        "79bd5fb6c1d6c96e2ff4b1bd3745088ba73bebe773453be6fc75eb7897400c63",
    ),
    "gb2-static-log.xlsx": (
        "Static NTL Test Log2.xlsx",
        "20170602123322",
        "983b8d15bb9b6b16b994c5a2e5608e662df8270d6c64406aef92affa6daa1771",
    ),
    "gb2-rated-static.zip": (
        "5.2.1 Static NTL 100 Power.zip",
        "20170602124715",
        "4db093a76e68162893305c816ef9150df1fc9cdbb8bf9433000dcaff8ece1555",
    ),
}


def audit(folder, download):
    folder.mkdir(parents=True, exist_ok=True)
    assets = {}
    for name, (original, stamp, expected) in FILES.items():
        file = folder / name
        url = f"https://web.archive.org/web/{stamp}id_/https://data.nrel.gov/files/45/{quote(original)}"
        if not file.exists() and download:
            temp = file.with_suffix(file.suffix + ".part")
            with urlopen(url, timeout=120) as response, temp.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            with temp.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Download checksum failed: {original}")
            temp.replace(file)
        with file.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected archive: {original}")
        assets[name] = dict(bytes=file.stat().st_size, sha256=expected, archived_source=url)
        with zipfile.ZipFile(file) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"CRC failure: {original}")
            if name.endswith(".zip"):
                assets[name]["members_by_type"] = dict(
                    Counter(Path(i.filename).suffix.lower() for i in archive.infolist() if not i.is_dir())
                )

    workbook = load_workbook(folder / "gb2-static-log.xlsx", data_only=True, read_only=True)
    try:
        sheet = list(workbook["7 SNTL 100%Q"].values)
        # The original spreadsheet numbers rows from 1. Section A varies pitch with no applied yaw.
        conditions = [
            dict(
                row=i,
                target_pitch_kNm=r[3],
                target_yaw_kNm=r[4],
                recorded_pitch_kNm=r[9],
                recorded_yaw_kNm=r[10],
            )
            for i, r in enumerate(sheet, 1)
            if 4 <= i <= 12
        ]
    finally:
        workbook.close()
    records = []
    with zipfile.ZipFile(folder / "gb2-rated-static.zip") as archive:
        for name in sorted(archive.namelist()):
            if "/SlowData/Static_NTL_7A_" not in name or not any(k in name for k in ("_0kNm_", "_-300kNm_")):
                continue
            payload = archive.read(name)
            group = TdmsFile.read(io.BytesIO(payload))["SlowData"]
            gauges = [c for c in group.channels() if "_Kb" in c.name and c.name[0] in "ABC"]
            if len(gauges) != 36 or any(c.properties["Units"] != "mV/V" for c in gauges):
                raise ValueError(f"Unexpected planet bearing channels in {name}")
            azimuth = np.unwrap(np.deg2rad(group["LSS_Azimuth"][:]))
            signals = {}
            for key in ("LSS_TQ", "LSS_Speed", "MSBM_yy", "MSBM_zz"):
                channel = group[key]
                signals[key] = dict(mean=float(np.mean(channel[:])), tdms_unit=channel.properties["Units"])
            records.append(
                dict(
                    file=name,
                    sha256=sha256(payload).hexdigest(),
                    samples=len(azimuth),
                    sample_interval_s=group["LSS_Azimuth"].properties["wf_increment"],
                    azimuth_turns=float((azimuth[-1] - azimuth[0]) / (2 * np.pi)),
                    signals=signals,
                    bearing_bridge_channels=[c.name for c in gauges],
                )
            )
    if len(records) != 4:
        raise ValueError("Expected three zero-moment records and one negative-pitch record")
    return dict(
        doi="10.7799/1254154",
        assets=assets,
        log_sheet="7 SNTL 100%Q",
        pitch_sequence=conditions,
        records=records,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    args.report.write_text(json.dumps(audit(args.folder, args.download), indent=2) + "\n")
