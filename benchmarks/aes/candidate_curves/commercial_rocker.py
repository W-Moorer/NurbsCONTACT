"""Independent commercial revolute-joint, torsion-spring and sphere/box runs."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from commercial_shuttle import INSTALLED, PUBLISHED, marker, native


def deck(case):
    (b,) = case["bodies"]
    plane, tip = case["features"]
    assert b["joint"] == "hinge" and b["bias"] == b["amplitude"] == 0 and plane["normal"] == [0.0, 1.0]
    # The instantaneous initial arm frame is the reference orientation for the native
    # hinge. Transform its tip and set the spring's free deformation in that frame.
    theta = b["q0"]
    axis = np.array(b["anchor"]) * 1000
    # Catalog hinges are positive about +Y in the XZ section. The proper
    # rotation X -> -X, Z -> +Y, Y -> +Z preserves that rotation convention.
    assert axis[0] == 0 and tip["centre"][1] == 0
    tipxy = axis + 1000 * np.array([-np.cos(theta), -np.sin(theta)]) * tip["centre"][0]
    parts = [
        "!== RecurDyn tip-stop mechanism ==\n!",
        "PART / 1, GROUND\n, NAME = 'Ground'\n, TYPEENTITY = GENERAL",
        marker(1, "Ground.Pivot", 1, *axis),
        marker(2, "Ground.Stop", 1, -200, plane["centre"][1] * 1000 - 10, -100),
        (
            f"PART / 3\n, NAME = 'Arm'\n, TYPEENTITY = GENERAL\n, MASS = {b['mass']}\n, CM = 4\n"
            f", IP = {b['inertia']*1e6}, {b['inertia']*1e6}, {b['inertia']*1e6}, 0, 0, 0\n"
            f", QG = 0, 0, 0\n, REULER = 0, 0, 0\n, WZ = {b['v0']}"
        ),
        marker(4, "Arm.CM", 3, *axis),
        marker(5, "Arm.Pivot", 3, *axis),
        marker(6, "Arm.Tip", 3, *tipxy),
        "JOINT / 1\n, NAME = 'Guide'\n, I = 5\n, J = 1\n, Revolute",
        (
            f"SPRINGDAMPER / 1\n, NAME = 'Torsion'\n, I = 5\n, J = 1\n, ROTATION\n"
            f", KT = {b['spring']*1000}\n, CT = {b['damping']*1000}\n, TORQUE = 0\n, ANGLE = {b['rest']-b['q0']}"
        ),
        (
            "STOBOCONTACT / 1\n, NAME = 'Stop'\n, I = 6\n, J = 2\n"
            f", IRADIUS = {tip['radius']*1000}\n, EPARAMETER = 1.2\n, HPARAMETER = 1\n"
            f", K = {case['k']/1000}\n, KORDER = 1\n, C = 0\n, D_F_C = 0\n, S_F_C = 0\n"
            ", S_T_V = 100\n, D_T_V = 150\n, LENGTH = 400, 10, 200"
        ),
        (
            "UNITS /\n, FORCE = Newton\n, FORCE_SYMBOL = 'N'\n, MASS = Kilogram\n, MASS_SYMBOL = 'kg'\n"
            ", LENGTH = Millimeter\n, LENGTH_SYMBOL = 'mm'\n, TIME = Second\n, TIME_SYMBOL = 's'\n"
            "ACCGRAV / IGRAV = 0, JGRAV = 0, KGRAV = 0\n"
            "OUTPUT/GRSAVE\n, RPLTSAVE = TRUE\n, MSGSAVE = TRUE\n, STEP_PLOT_FACTOR = 1\n, MATCH_ENDTIME = TRUE\n"
            f"INTPAR / ADVHYBRID\n, KMAX = 2\n, HMAX = {case['dt']}\n, INITIAL_H = 1e-7\n"
            ", ERROR = 1e-5\n, NDAMPING = 1\n, INTERPOLATE_H\nSOLVEROPTION /\n, INITIALVELOCITY = RELATIVE\n"
            f"INFO /\n, MODEL_NAME = '{case['id']}'\n, CURRENT_SYSTEM_NAME = '{case['id']}'\nEND\nEND\n"
        ),
    ]
    return "\n".join(parts)


def extract(c, a):
    b = c["bodies"][0]
    t = a["TIME"]
    np.testing.assert_allclose(
        t, np.arange(round(c["duration"] / c["output_dt"]) + 1) * c["output_dt"], atol=1e-12, rtol=0
    )
    q = np.deg2rad(a["Joints/Guide/Pos1_Relative"]) + b["q0"]
    v = a["Bodies/Arm/Vel_RZ"]
    alpha = a["Bodies/Arm/Acc_RZ"]
    fpath = "Contact/Sphere To Box Contact/Stop/ContactPoints/ContactPoint1/NormalForce1"
    spath = "Force/Rotational Spring Damper/Torsion/TZ_RSDA"
    f = a[fpath]
    moment = a[spath] * 0.001
    np.testing.assert_allclose([q[0], v[0]], [b["q0"], b["v0"]], atol=2e-13)
    wanted = -b["spring"] * (q - b["rest"]) - b["damping"] * v
    stop, tip = c["features"]
    radius = tip["centre"][0]
    expected = c["k"] * np.maximum(
        0.0, tip["radius"] - b["anchor"][1] + stop["centre"][1] + radius * np.sin(q)
    )
    delta_m = float(max(abs(moment - wanted)))
    delta_f = float(max(abs(f - expected)))
    balance = b["inertia"] * alpha - (moment - radius * np.cos(q) * f)
    if delta_m > 1e-8 or delta_f > 1e-7 or f.max() < 1:
        raise ValueError(
            f"rocker laws inconsistent: torque {delta_m}, force {delta_f}, peak {max(f)}, initial {q[:2]}, {v[:2]}, {moment[:2]}"
        )
    meta = {
        "status": "Fresh standalone RecurDyn 2023 dynamics",
        "solver": "RecurDyn Solver 2023 Windows x64 10.1.11516.0",
        "raw_force_channel": fpath,
        "raw_spring_torque_channel": spath,
        "samples": len(t),
        "measured": "normal_N",
        "maximum_internal_step_s": c["dt"],
        "output_step_s": c["output_dt"],
        "peak_force_N": float(max(f)),
        "maximum_contact_law_residual_N": delta_f,
        "maximum_torsion_law_residual_Nm": delta_m,
        "maximum_torque_balance_residual_Nm": float(max(abs(balance))),
        "configuration": "The native hinge is initialized at the prescribed world pose; the relative angle is shifted by 0.08 rad. A 12 mm sphere hits the upper face of a 10 mm ground box.",
    }
    return np.column_stack([t, q, v, alpha, f, moment, balance]), meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PUBLISHED / "commercial")
    parser.add_argument("--exe", type=Path, default=INSTALLED / "Solver/RDSolverRun.exe")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cases = json.loads((PUBLISHED / "mechanisms.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="nc-commercial-tip-") as tmp:
        work = Path(tmp)
        for c in [item for item in cases if item["id"] in ("P01", "P02")]:
            stem = c["id"]
            data, info = extract(c, native(args.exe, work, stem, deck(c), c["duration"], c["output_dt"]))
            refined = dict(c, dt=c["dt"] / 4)
            fine, detail = extract(
                refined,
                native(args.exe, work, stem + "_refined", deck(refined), c["duration"], c["output_dt"]),
            )
            reference = np.loadtxt(
                PUBLISHED / f"cases/{stem}.csv", delimiter=",", skiprows=1, usecols=(0, 1)
            )
            np.testing.assert_allclose(reference[:, 0], data[:, 0], rtol=0, atol=1e-13)
            coarse_rms = float(np.sqrt(np.mean((data[:, 4] - reference[:, 1]) ** 2)))
            fine_rms = float(np.sqrt(np.mean((fine[:, 4] - reference[:, 1]) ** 2)))
            info["step_refinement"] = {
                "fine_maximum_internal_step_s": refined["dt"],
                "coarse_force_RMS_vs_catalog_N": coarse_rms,
                "fine_force_RMS_vs_catalog_N": fine_rms,
                "fine_torque_balance_max_abs_Nm": detail["maximum_torque_balance_residual_Nm"],
            }
            if (
                fine_rms >= coarse_rms
                or detail["maximum_torque_balance_residual_Nm"]
                >= info["maximum_torque_balance_residual_Nm"]
            ):
                raise ValueError(f"rocker internal step refinement failed: {info['step_refinement']}")
            info["solver_sha256"] = hashlib.sha256(args.exe.read_bytes()).hexdigest()
            info["artifact_sha256"] = {}
            for ext in (".rmd", ".rss", ".rplt", ".msg"):
                src = work / (stem + ext)
                shutil.copyfile(src, args.out / src.name)
                info["artifact_sha256"][src.name] = hashlib.sha256(src.read_bytes()).hexdigest()
            csvpath = args.out / (stem + ".csv")
            np.savetxt(
                csvpath,
                data,
                delimiter=",",
                comments="",
                fmt="%.17g",
                header="time_s,angle_rad,velocity_rad_s,acceleration_rad_s2,normal_N,torsion_Nm,torque_balance_residual_Nm",
            )
            info["artifact_sha256"][csvpath.name] = hashlib.sha256(csvpath.read_bytes()).hexdigest()
            (args.out / (stem + ".json")).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
            print(stem, info["step_refinement"], flush=True)


if __name__ == "__main__":
    main()
