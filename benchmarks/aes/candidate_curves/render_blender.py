"""Blender-side entrypoint. Each setup returns an assembly, motion pose and dedicated detail camera."""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import render_existing as legacy
from render_studio import clear, init, render


def view_for(key, index, prepared):
    if key == "unilateral-oscillator":
        from render_oscillator import oscillator

        return oscillator(index)
    if key in ("sphere-plane", "guided-balls"):
        return legacy.impacts(key, index)
    if key == "ball-train":
        return legacy.train(index)
    if key in ("cam-array", "eccentric-cam"):
        return legacy.cam(index, key == "cam-array", prepared)
    if key == "two-stage-reducer":
        return legacy.reducer(index, prepared)
    if key.startswith("equipment-base"):
        return legacy.equipment(index, key, prepared)
    if key == "free-rocker":
        from render_free import free_rocker

        return free_rocker(index, prepared)
    from render_planar import planar

    return planar(key, index, prepared)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("keys", nargs="+")
    args = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    prepared = json.loads((args.cache / "poses.json").read_text())
    init()
    for key in args.keys:
        entries = []
        for i in range(3):
            clear()
            v = view_for(key, i, prepared)
            entries.append(render(v, args.cache / f"{key}-{i}.png"))
        (args.cache / f"{key}.json").write_text(json.dumps(entries))
        print("CATALOG_READY " + key, flush=True)


if __name__ == "__main__":
    main()
