"""Render three Blender views per mechanism and compose publication-sized PNG plates.

Run from the repository root: python benchmarks/aes/candidate_curves/render_catalog.py
Supply model keys after the script name to rebuild selected plates.
Set --blender to an installed Blender executable if it is outside the default locations.
Planar cases use the study's mechanisms.json and archived generalized coordinates. Give
a distinct trial a key in render_poses.VARIANTS and a joint-direction selection in poses().
For another 3-D assembly, register its title here, prepare its physical states in
render_poses.py and route its assembly, motion and detail views in render_blender.py.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TARGET = ROOT / "results/aes/candidate-curves"
TITLES = {
    "sphere-plane": "Sphere striking a plane",
    "guided-balls": "Collision of guided spheres",
    "ball-train": "Driven ball train between fixed stops",
    "eccentric-cam": "Eccentric cam and flat follower",
    "cam-array": "Spring-coupled cam stations",
    "two-stage-reducer": "Two-stage gear reducer",
    "equipment-base": "Equipment base with a right-side stop",
    "equipment-base-opposite": "Equipment base with a left-side stop",
    "free-rocker": "Free rigid body with two crowned pads",
    "equipment-base-grazing": "Equipment base near the engagement threshold",
}
TITLES["unilateral-oscillator"] = "Slider with a unilateral return spring"
INK = (35, 52, 60)
MUTED = (73, 89, 94)
TEAL = (14, 108, 125)
AMBER = (162, 77, 30)


def prepare(keys, cache):
    data = {}
    if any(k not in ("sphere-plane", "guided-balls", "ball-train", "unilateral-oscillator") for k in keys):
        from render_poses import poses

        data.update(poses(keys, cache))
    (cache / "poses.json").write_text(json.dumps(data), encoding="utf8")
    return data


def font(size, bold=False):
    for path in (
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / ("arialbd.ttf" if bold else "arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu") / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
    ):
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    raise FileNotFoundError("Arial or DejaVu Sans required")


def compose(key, cache, out, title):
    meta = json.loads((cache / f"{key}.json").read_text())
    W, H = 2040, 744
    draw_width, draw_height = 640, 448
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    d.text((38, 28), title, font=font(42, True), fill=INK)
    for i, (panel, head) in enumerate(zip(meta, ["Assembly", "Motion", "Contact detail"])):
        x = 38 + i * 675
        y = 145
        d.text((x, 101), head, font=font(25, True), fill=INK)
        d.line((x, 139, x + draw_width, 139), fill=(206, 218, 219), width=2)
        obj = (
            Image.open(cache / f"{key}-{i}.png")
            .convert("RGBA")
            .resize((draw_width, draw_height), Image.Resampling.LANCZOS)
        )
        im.paste(obj, (x, y), obj)

        def pt(a):
            return np.array([x + a[0] * draw_width, y + a[1] * draw_height])

        for mark in panel["marks"]:
            if mark[0] == "label":
                tip = pt(mark[1])
                label = pt(mark[3])
                f = font(20)
                bb = d.textbbox(tuple(label), mark[2], font=f, anchor="mm")
                dest = np.clip(tip, [bb[0] - 3, bb[1] - 3], [bb[2] + 3, bb[3] + 3])
                d.line([tuple(tip), tuple(dest)], fill=MUTED, width=2)
                d.ellipse((tip[0] - 2.4, tip[1] - 2.4, tip[0] + 2.4, tip[1] + 2.4), fill=MUTED)
                d.rounded_rectangle((bb[0] - 4, bb[1] - 3, bb[2] + 4, bb[3] + 3), radius=3, fill="white")
                d.text(tuple(label), mark[2], font=f, anchor="mm", fill=INK)
            elif mark[0] == "arrow":
                pts = [pt(a) for a in mark[1]]
                d.line([tuple(p) for p in pts], fill=TEAL, width=5)
                v = pts[-1] - pts[-2]
                v /= max(np.linalg.norm(v), 1e-6)
                ort = np.array([-v[1], v[0]])
                d.polygon(
                    [
                        tuple(pts[-1] + v * 3),
                        tuple(pts[-1] - v * 13 + ort * 7),
                        tuple(pts[-1] - v * 13 - ort * 7),
                    ],
                    fill=TEAL,
                )
            elif mark[0] == "construction":
                a, b = pt(mark[1]), pt(mark[2])
                delta = b - a
                count = max(2, round(np.linalg.norm(delta) / 12))
                for j in range(count):
                    d.line(
                        [tuple(a + delta * j / count), tuple(a + delta * (j + 0.53) / count)],
                        fill=MUTED,
                        width=2,
                    )
            else:
                a, b = pt(mark[1]), pt(mark[2])
                d.line([tuple(a), tuple(b)], fill=AMBER, width=4)
                for q in [a, b]:
                    d.ellipse((q[0] - 3, q[1] - 3, q[0] + 3, q[1] + 3), fill=AMBER)
        words = panel["caption"].split()
        lines = [""]
        f = font(24)
        for word in words:
            candidate = (lines[-1] + " " + word).strip()
            if d.textlength(candidate, font=f) > draw_width - 10 and lines[-1]:
                lines.append(word)
            else:
                lines[-1] = candidate
        d.multiline_text((x, 612), "\n".join(lines), font=f, spacing=6, fill=MUTED)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{key}.png"
    tmp = out / f".{key}.tmp"
    im.save(tmp, format="PNG", dpi=(250, 250), optimize=True)
    tmp.replace(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keys", nargs="*")
    p.add_argument("--blender", type=Path)
    p.add_argument("--cache", type=Path, default=ROOT / "build/candidate-model-renders")
    p.add_argument("--out", type=Path, default=TARGET / "models")
    p.add_argument("--compose-only", action="store_true")
    args = p.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    from render_poses import VARIANTS

    for c in (
        json.loads((TARGET / "mechanisms.json").read_text(encoding="utf8"))
        if (TARGET / "mechanisms.json").exists()
        else []
    ):
        if c["id"] in VARIANTS:
            TITLES[VARIANTS[c["id"]]] = c["family"] + " · " + c["title"]
        TITLES[c["key"]] = c["family"]
    if not args.keys:
        args.keys = list(TITLES)
    for key in args.keys:
        if key not in TITLES:
            p.error(f"Unknown model key: {key}")
    if args.compose_only:
        for key in args.keys:
            compose(key, args.cache, args.out, TITLES[key])
        return
    prepare(args.keys, args.cache)
    paths = [shutil.which("blender"), "C:/Program Files/Blender Foundation/Blender 5.1/blender.exe"]
    blender = args.blender or next((Path(s) for s in paths if s and Path(s).is_file()), None)
    if not blender:
        raise FileNotFoundError("Blender executable not found")
    command = [
        str(blender),
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(HERE / "render_blender.py"),
        "--",
        str(args.cache.resolve()),
        *args.keys,
    ]
    completed = []
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
    ) as child:
        log = []
        for line in child.stdout:
            log.append(line.rstrip())
            if "CATALOG_READY " in line:
                key = line.rsplit("CATALOG_READY ", 1)[1].strip()
                compose(key, args.cache, args.out, TITLES[key])
                completed.append(key)
                print(key, flush=True)
        status = child.wait()
    if status or completed != args.keys:
        raise RuntimeError("\n".join(log[-30:]))


if __name__ == "__main__":
    main()
