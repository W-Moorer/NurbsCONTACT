"""Prepare the two ruled quadratic profile strips used in the residual study (SI units)."""
import argparse
import hashlib
import io
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, root

URL = "https://www.cmcc.nl/downloads/manch-benchmark.zip"
SHA256 = "a21837507534f2427e2a29e9c94bd5b2277859fc48ad3472a97d87eb5cb3aab8"


def prepare(archive, output, cells, offset_mm):
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, archive)
    data = archive.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Manchester profile archive checksum changed")
    with zipfile.ZipFile(io.BytesIO(data)) as package:
        def profile(suffix, flip):
            name, = [n for n in package.namelist() if n.endswith(suffix)]
            y, z = np.loadtxt(io.BytesIO(package.read(name)), skiprows=9).T
            # The wheel data put the flange back at +70; Fig. 6.8 puts it at -70.
            y *= flip
            order = np.argsort(y)
            return PchipInterpolator(y[order], z[order], extrapolate=False)
        wheel = profile("whe.txt", -1)
        rail = profile("rai.txt", 1)
    gauge_y = brentq(lambda y: rail(y) - 14, -43.6, -36)
    rail_origin = 1435 / 2 - gauge_y
    tape_radius_position = 1360 / 2 + 70
    # Only the single-valued rail head is used. Two independent vertical reactions.
    nodes = np.linspace(-42.75, 29, 2*cells+1)
    zr = rail(nodes)
    profiles = [wheel(rail_origin + nodes - tape_radius_position - side*offset_mm)
                for side in (-1, 1)]
    datum = max(np.max(zw-zr) for zw in profiles)
    # Equilibrate the actual wheelset against its two rails at the common
    # initial 20 kN axle load and zero applied roll moment.
    u = (np.arange(48)+.5)/48
    B = np.array([(1-u)*(1-2*u),4*u*(1-u),u*(2*u-1)])
    indices = np.arange(0,2*cells,2)[:,None]+np.arange(3)
    ordinates = ((nodes[::2][:-1,None]+np.diff(nodes[::2])[:,None]*u)+rail_origin)/1000/.75
    arms = np.concatenate([-ordinates.ravel(),ordinates.ravel()])
    gaps = np.concatenate([(((zw-zr-datum)[indices]@B)/1000).ravel() for zw in profiles])
    stiffness = 2e10*(nodes[-1]-nodes[0])/1000/cells/48
    def residual(q):
        forces = stiffness*np.maximum(0,gaps-q[0]-arms*q[1])
        return [(forces.sum()-20000)/20000,(forces*arms).sum()/20000]
    tops = [np.max(g) for g in np.split(gaps,2)]
    initial = [(tops[0]+tops[1])/2-.0001,(tops[1]-tops[0])/2]
    equil = root(residual,initial,tol=1e-11)
    if max(abs(np.asarray(residual(equil.x))))>1e-10:
        raise ValueError("static initialization failed")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as out:
        print(cells, rail_origin/1000, *equil.x, file=out)
        for zw in profiles:
            for i in range(0, 2*cells, 2):
                row = [nodes[i], nodes[i+2], *(zw[i:i+3]-datum), *zr[i:i+3]]
                print(*(format(v/1000, ".17g") for v in row), file=out)
    return rail_origin


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cells", type=int, default=256)
    parser.add_argument("--offset-mm", type=float, default=3.5)
    args = parser.parse_args()
    prepare(args.archive, args.output, args.cells, args.offset_mm)
