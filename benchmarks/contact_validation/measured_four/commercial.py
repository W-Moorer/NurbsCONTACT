"""RecurDyn 2023 sphere-to-box runs, MMKS input and SI export."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from impact import ROOT, OUT, cases, save_trace

sys.path.insert(0, str(ROOT / "benchmarks/aes/robot_comparison/openqdd"))
from recurdyn_mesh import INSTALLED, local_recurdyn_slot, marker, native, tail


def part(index, name, mass, cm, speed, inertia):
    return (f"PART / {index}\n, NAME = '{name}'\n, TYPEENTITY = GENERAL\n"
            f", MASS = {mass}\n, CM = {cm}\n, IP = {inertia}, {inertia}, {inertia}, 0, 0, 0\n"
            f", QG = 0, 0, 0\n, REULER = 0, 0, 0\n, VZ = {speed}\n")


def guide(i, name, a, b):
    return f"JOINT / {i}\n, NAME = '{name}'\n, I = {a}\n, J = {b}\n, Translational\n"


def deck(x):
    r = x["radius"] * 1000
    z = r + 1000 * x["gap"]
    rows = ["! experimental normal impact\nPART / 1, GROUND\n, NAME = 'Ground'\n, TYPEENTITY = GENERAL",
            marker(1, "Ground.CM", 1), marker(2, "Ground.BallGuide", 1, z=z),
            part(3, "Ball", x["ball"], 4, 1000*x["velocity"], .4*x["ball"]*r*r),
            marker(4, "Ball.CM", 3, z=z), guide(1, "GuideBall", 4, 2)]
    plate = 1
    if x["beam"]:
        plate = 6
        k = x["spring"]/1000
        rows += [part(6, "Beam", x["beam"], 7, 0, 1e3), marker(7, "Beam.CM", 6),
                 guide(2, "GuideBeam", 7, 1), marker(8, "Ground.Anchor", 1, z=-100),
                 f"SPRINGDAMPER / 1\n, NAME = 'Mode'\n, I = 7\n, J = 8\n, TRANSLATION\n"
                 f", K = {k}\n, C = 0\n, LENGTH = {100-x['beam']*x['gravity']/k:.16g}\n, FORCE = 0\n"]
    rows += [marker(9, "Plate.Corner", plate, -390, -30, -27.8),
             "STOBOCONTACT / 1\n, NAME = 'Hit'\n, I = 4\n, J = 9\n"
             f", IRADIUS = {r}\n, EPARAMETER = {1 if x['c'] else 1.2}\n, HPARAMETER = {0 if x['c'] else 1}\n"
             f", K = {x['k']/1000**x['exponent']:.16g}\n, KORDER = {x['exponent']}\n"
             f", C = {x['c']/1000:.16g}\n, D_F_C = 0\n, S_F_C = 0\n, S_T_V = 100\n, D_T_V = 150\n"
             ", LENGTH = 780, 60, 27.8\n",
             tail("Impact", x["dt"]).replace("KGRAV = 0", f"KGRAV = {1000*x['gravity']}")]
    return "\n".join(rows)


def run(x, work, label):
    directory = work / ("decks" if label=="recurdyn" else label+"-decks") / x["key"]
    directory.mkdir(parents=True, exist_ok=True)
    y = native(INSTALLED / "Solver/RDSolverRun.exe", directory, "impact", deck(x), x["end"], x["dt"])
    t = y["TIME"]
    z = y["Bodies/Ball/Pos_TZ"].copy()
    v = y["Bodies/Ball/Vel_TZ"].copy()
    if x["beam"]:
        z -= y["Bodies/Beam/Pos_TZ"]
        v -= y["Bodies/Beam/Vel_TZ"]
    gap = (z-z[0])*.001+x["gap"]
    if abs(v[0]*.001 - x["velocity"]) > 1e-7 or min(gap) >= 0 or max(v) <= 0:
        raise ValueError(f'{x["key"]}: missing impact or invalid initial state')
    save_trace(work / label, x["key"], t, gap, v*.001)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("family", choices=["beam", "panda"])
    p.add_argument("work", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--matched-restitution", action="store_true")
    a = p.parse_args()
    with local_recurdyn_slot():
        for case in cases(a.family)[:a.limit]:
            label="recurdyn"
            if a.matched_restitution:
                if a.family!="panda":
                    raise ValueError("Restitution identification applies only to Panda")
                e=json.loads((OUT/"panda-inputs.json").read_text())["calibrated_e"]
                # RecurDyn's bilateral spring-damper remains active until zero
                # indentation. Under that law e=exp(-pi*zeta/sqrt(1-zeta**2)).
                loge=-np.log(e)
                zeta=loge/np.hypot(np.pi,loge)
                case=dict(case,c=2*zeta*np.sqrt(case["k"]*case["ball"]))
                label="recurdyn-rest"
            run(case, a.work.resolve(), label)
