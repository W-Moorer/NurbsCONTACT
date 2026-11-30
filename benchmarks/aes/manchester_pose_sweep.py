"""Replay the published Manchester A2.2 right-wheel poses on the original profiles.

CONTACT sets the axle height by elastic equilibrium. This comparison holds that
height fixed and measures the rigid intersections and contact locations instead.
"""

import argparse
import hashlib
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from scipy.ndimage import label
from scipy.optimize import brentq, minimize_scalar

from secondary_manchester import profile
from wheel_profile_input import SHA256

REV = "5644061ade1b0214e7ce70d780066f630d05f782"
REPORT = f"https://raw.githubusercontent.com/eve70a/CONTACT/{REV}/examples/mbench_a22_right.ref_out"
REPORT_SHA256 = "1d84b7739128146fd143a7c33a4b8c105c3894ae52ca215427466c735dcebb39"


def contact_maps(section):
    patches = []
    for form in section.split("FORM OF THE CONTACT, ADHESION AND SLIP-AREA")[1:]:
        rows = re.findall(r"^[ \t]*\d+[ \t]+([.So*][.So* \t]*)$", form.split("X  -->")[0], re.M)
        pixels = [[c in "S*" for c in line if c in ".So*"] for line in rows]
        if not pixels or len({len(x) for x in pixels}) != 1:
            raise ValueError("unrecognised CONTACT pressure map")
        patches.append(np.array(pixels))
    counts = re.findall(r"ITANG\n\s*\d+\s+(\d+)", section)
    if [int(n) for n in counts] != [int(p.sum()) for p in patches]:
        raise ValueError("decoded footprint differs from the reported loaded-cell count")
    return patches


def reported_cases(text):
    cases = []
    for section in re.split(r"(?m)^ Case\s+\d+\s*$", text)[1:]:
        pose = np.fromstring(section.split("WHEEL-SET POSITION AND VELOCITY")[1].splitlines()[2], sep=" ")
        contacts = []
        for patch in section.split("CONTACT REFERENCE LOCATION")[1:]:
            row = np.fromstring(patch.splitlines()[2], sep=" ")
            contacts.append(float(row[4]))
        grids = []
        for pixels in contact_maps(section):
            _, count = label(pixels, structure=np.ones((3, 3)))
            grids.append(count)
        cases.append((pose, contacts, grids))
    if len(cases) != 21:
        raise ValueError("expected all 21 public poses")
    return cases


def envelope(wheel, rail, origin, pose, y, angular_limit=0.16):
    """Lower wheel envelope at each rail lateral coordinate, track z positive down."""
    _, dy, dz, roll, yaw, _ = pose
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(yaw), np.sin(yaw)
    y_world = origin + y - dy

    def wheel_z(phi):
        # Rz(yaw) Rx(roll) of a point on a circle about the wheelset y-axis.
        v = sp * np.sin(phi) - cp * sr * np.cos(phi)
        s = (y_world - 460 * v) / (cp * cr) - 750.0
        for _ in range(4):
            s -= (cp * cr * (750 + s) + (460 + wheel(s)) * v - y_world) / (cp * cr + wheel(s, 1) * v)
        return dz - 460 + sr * (750 + s) + cr * (460 + wheel(s)) * np.cos(phi)

    # Bracket using a coarse circumferential scan, then maximise its peak.
    angles = np.linspace(-angular_limit, angular_limit, 17)
    stack = np.array([wheel_z(a) for a in angles])
    best = stack.argmax(axis=0)
    if np.any(best == 0) or np.any(best == len(angles) - 1) or not np.isfinite(stack).all():
        raise ValueError("wheel envelope leaves the searched angular or profile domain")
    left, right = angles[best - 1], angles[best + 1]
    for _ in range(23):
        a, b = (2 * left + right) / 3, (left + 2 * right) / 3
        move = wheel_z(a) < wheel_z(b)
        left, right = np.where(move, a, left), np.where(move, right, b)
    return wheel_z((left + right) / 2) - rail(y)


def sweep(wheel, rail, origin, pose, pitch):
    grid = np.linspace(-43.55, 29.0, int(np.ceil(72.55 / pitch)) + 1)
    d = envelope(wheel, rail, origin, pose, grid)
    if d[0] >= 0 or d[-1] >= 0:
        raise ValueError("positive overlap reaches rail-head boundary")

    def depth(y):
        return envelope(wheel, rail, origin, pose, np.array([y]))[0]

    roots = [
        brentq(depth, grid[i], grid[i + 1], xtol=1e-8) for i in np.flatnonzero((d > 0)[1:] != (d > 0)[:-1])
    ]
    spans = []
    for a, b in np.reshape(roots, (-1, 2)):
        inds = np.flatnonzero((a < grid) & (grid < b))
        i = inds[np.argmax(d[inds])]
        peak = minimize_scalar(lambda y: -depth(y), bounds=(grid[i - 1], grid[i + 1]), method="bounded")
        spans.append({"span_mm": [a, b], "deepest_rail_y_mm": peak.x, "overlap_um": -1000 * peak.fun})
    return spans


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("contact_report", type=Path)
    p.add_argument(
        "--output",
        type=Path,
        default=Path("results/aes/contact-research/secondary-events/manchester-pose-sweep.json"),
    )
    a = p.parse_args()
    if not a.contact_report.exists():
        urllib.request.urlretrieve(REPORT, a.contact_report)
    if hashlib.sha256(a.contact_report.read_bytes()).hexdigest() != REPORT_SHA256:
        raise ValueError("unexpected CONTACT report")
    if hashlib.sha256(a.archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError("unexpected Manchester archive")
    with zipfile.ZipFile(a.archive) as z:
        w, r = profile(z, "whe.txt", -1), profile(z, "rai.txt", 1)
    origin = 1435 / 2 - brentq(lambda y: r(y) - 14, -43.6, -36)
    rows = []
    for pose, locations, islands in reported_cases(a.contact_report.read_text()):
        coarse, fine = [sweep(w, r, origin, pose, p) for p in (0.08, 0.04)]
        if len(coarse) != len(fine):
            raise ValueError(f"components changed with refinement at {pose}")
        displacement = max(
            (abs(i["deepest_rail_y_mm"] - j["deepest_rail_y_mm"]) for i, j in zip(coarse, fine)), default=0
        )
        closest = [min((abs(x["deepest_rail_y_mm"] - y) for x in fine), default=None) for y in locations]
        rows.append(
            dict(
                offset_mm=pose[1],
                height_mm=pose[2],
                roll_rad=pose[3],
                yaw_rad=pose[4],
                reference_rail_locations_mm=locations,
                reference_pressure_islands=islands,
                rigid_intervals=fine,
                peak_shift_on_refinement_mm=displacement,
                reference_to_nearest_deepest_mm=closest,
            )
        )
    out = dict(
        source=REPORT,
        report_sha256=hashlib.sha256(a.contact_report.read_bytes()).hexdigest(),
        profile_archive_sha256=SHA256,
        rail_origin_mm=origin,
        refinement_pitch_mm=[0.08, 0.04],
        pressure_connectivity="8-connected printed S and * elements",
        cases=rows,
    )
    a.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for row in rows:
        print(
            row["offset_mm"],
            row["reference_pressure_islands"],
            len(row["rigid_intervals"]),
            row["reference_to_nearest_deepest_mm"],
        )


if __name__ == "__main__":
    main()
