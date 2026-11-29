"""Extract the published CONTACT Manchester A2.2 poses and contact reference locations."""

import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path
from urllib.request import urlopen


REVISION = "5644061ade1b0214e7ce70d780066f630d05f782"
SOURCE = f"https://raw.githubusercontent.com/eve70a/CONTACT/{REVISION}/examples"
HASHES = {
    "left": "50311d7af69f5bb0c10c10465915436d5e98cd5b4acb1a09001b2633071381de",
    "right": "1d84b7739128146fd143a7c33a4b8c105c3894ae52ca215427466c735dcebb39",
}


def reference_text(side, source_dir):
    name = f"mbench_a22_{side}.ref_out"
    if source_dir is None:
        with urlopen(f"{SOURCE}/{name}", timeout=45) as response:
            data = response.read()
    else:
        data = (source_dir / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[side]:
        raise ValueError(f"Unexpected source file content in {name}")
    return data.decode("ascii").splitlines()


def values(lines, first_column):
    for header, row in zip(lines, lines[1:]):
        if header.split()[:1] == [first_column]:
            return [float(value) for value in row.split()]
    raise ValueError(f"Missing source column {first_column}")


def cases(lines, side):
    starts = [i for i, line in enumerate(lines) if re.fullmatch(r"\s*Case\s+\d+\s*", line)]
    if len(starts) != 21:
        raise ValueError(f"Expected 21 cases for the {side} wheel")
    for begin, end in zip(starts, [*starts[1:], len(lines)], strict=True):
        block = lines[begin:end]
        number = int(block[0].split()[1])
        patch_header = rf"\s*WHEEL-RAIL CONTACT, {side.upper()} WHEEL,\s+1 CONTACT PATCH\s*"
        if not any(re.fullmatch(patch_header, line) for line in block):
            raise ValueError(f"Unexpected patch count in {side} case {number}")
        _, shift, height, roll, yaw, pitch = values(block, "S_WS")
        x, y, z, angle, _, _ = values(block, "XCP(TR)")
        if shift != (number - 1) * 0.5:
            raise ValueError(f"Unexpected lateral displacement in {side} case {number}")
        yield {
            "case": number, "wheel": side, "lateral_mm": shift, "z_ws_mm": height,
            "roll_ws_rad": roll, "yaw_ws_rad": yaw, "pitch_ws_rad": pitch,
            "cp_track_x_mm": x, "cp_track_y_mm": y, "cp_track_z_mm": z,
            "cp_track_angle_rad": angle, "total_on_rail_fz_track_N": values(block, "FX(TR)")[2],
            "patch_fn_N": values(block, "FN")[0],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="Read the two original .ref_out files offline")
    parser.add_argument("--out", type=Path, help="CSV destination (defaults to stdout)")
    args = parser.parse_args()
    rows = []
    for side in HASHES:
        rows.extend(cases(reference_text(side, args.source_dir), side))
    rows.sort(key=lambda row: (row["case"], row["wheel"]))
    if args.out:
        with args.out.open("w", encoding="utf-8", newline="") as output:
            write_csv(rows, output)
    else:
        write_csv(rows, sys.stdout)


def write_csv(rows, output):
    writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
