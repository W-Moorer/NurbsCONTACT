"""Recover the original three-shaft, five-second experiment from its published source inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from nurbscontact_gpu.scene import equations


def prepare(out):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from execution_site import require_site
    require_site("prepare")
    archive = ROOT / "results/aes/cpu-bezier/standalone/reducer-inputs.zip"
    with zipfile.ZipFile(archive) as inputs:
        for name in inputs.namelist():
            dest = (out / name).resolve()
            if not dest.is_relative_to(out.resolve()):
                raise ValueError(f"invalid input archive member {name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(inputs.read(name))
    scene = out / "scene/common-200.scene"
    equations(out, h=.0001, duration=5., scene=scene)
    with zipfile.ZipFile(ROOT / "results/aes/cpu-foundation/reducer-physics/native-decks.zip") as models:
        for name in ("matched-gmsh.rmd", "matched-5s.rss"):
            (out/name).write_bytes(models.read(name))
    # The original RecurDyn model generator reads the order and names of the CAD parts.
    with (ROOT / "results/gears/models/reducer.csv").open(newline="") as f:
        parts = list(csv.DictReader(f))
    (out / "models.json").write_text(json.dumps({"parts":parts}, indent=2) + "\n")
    for path in (scene, out / "assembly.npz"):
        print(path, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    prepare(parser.parse_args().out)
