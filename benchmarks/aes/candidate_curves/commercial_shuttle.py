"""Run the commercial standalone solver on the P05/P06 two-stop shuttles."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
INSTALLED = Path(os.environ.get("PATH_RECURDYN", "."))
PUBLISHED = ROOT / "results/aes/candidate-curves"


def plot_channels(path):
    """Read the named output tree and row-major doubles of RecurDyn 2023 RPLT v3."""
    raw = path.read_bytes()
    if struct.unpack_from("<I", raw)[0] != 3:
        raise ValueError("Unsupported RPLT version")
    offset = 20
    labels = []

    def number():
        nonlocal offset
        val = struct.unpack_from("<I", raw, offset)[0]
        offset += 4
        return val

    def name():
        nonlocal offset
        if raw[offset : offset + 3] != b"\xff\xfe\xff":
            raise ValueError("Invalid RPLT string delimiter")
        count = raw[offset + 3]
        offset += 4
        text = raw[offset : offset + 2 * count].decode("utf-16-le")
        offset += 2 * count
        return text

    def descend(parent):
        label = "/".join(filter(None, [parent, name()]))
        children = number()
        if children:
            for _ in range(children):
                descend(label)
        else:
            number()  # physical units tag
            labels.append(label)

    units = [name() for _ in range(5)]
    if units != ["N", "kg", "mm", "s", "rad"]:
        raise ValueError(f"Expected MMKS plot quantities, got {units}")
    name()  # model name
    for _ in range(number()):
        descend("")
    if len(labels) != len(set(labels)):
        raise ValueError("Duplicate plot channels")
    frames = np.frombuffer(raw, dtype="<f8", offset=offset).reshape((-1, len(labels)))
    return {label: frames[:, i] for i, label in enumerate(labels)}


def marker(index, label, body, x=0, y=0, z=0):
    return (
        f"MARKER / {index}\n, NAME = '{label}'\n, PART = {body}\n"
        f", QP = {x:.17g}, {y:.17g}, {z:.17g}\n, REULER = 0, 0, 0\n"
    )


def model(case):
    (b,) = case["bodies"]
    left, right, nose = case["features"]
    assert (
        b["joint"] == "slide"
        and b["axis"] == [1.0, 0.0]
        and b["q0"] == b["rest"] == b["bias"] == b["amplitude"] == 0
    )
    assert left["normal"] == [1.0, 0.0] and right["normal"] == [-1.0, 0.0] and nose["centre"] == [0.0, 0.0]
    assert case["pairs"] == [[0, 2], [1, 2]] and case["watch"] == 1
    z0 = 0.0
    # Rotate the sole landscape coordinate onto the engine's joint-local +Z.
    # Each 10 mm box spans 200 x 200 mm in the two fixed transverse axes.
    ground = "PART / 1, GROUND\n, NAME = 'Ground'\n, TYPEENTITY = GENERAL\n"
    body = (
        f"PART / 3\n, NAME = 'Shuttle'\n, TYPEENTITY = GENERAL\n, MASS = {b['mass']}\n"
        f", CM = 4\n, IP = {b['inertia']*1e6}, {b['inertia']*1e6}, {b['inertia']*1e6}, 0, 0, 0\n"
        f", QG = 0, 0, 0\n, REULER = 0, 0, 0\n, VZ = {1000*b['v0']}\n"
    )
    parts = [
        ground,
        marker(1, "Ground.CM", 1),
        marker(2, "Ground.Slider", 1),
        body,
        marker(4, "Shuttle.CM", 3, z=z0),
        marker(5, "Shuttle.Slider", 3, z=z0),
        "JOINT / 1\n, NAME = 'Guide'\n, I = 5\n, J = 2\n, Translational\n",
    ]
    for index, feature in enumerate((left, right)):
        point = (feature["centre"][0] - b["anchor"][0]) * 1000
        box_start = point - 10 if index == 0 else point
        nm = "Left" if index == 0 else "Right"
        parts.extend(
            [
                marker(6 + 2 * index, f"Shuttle.{nm}Contact", 3, z=z0),
                marker(7 + 2 * index, f"Ground.{nm}Contact", 1, -100, -100, box_start),
                (
                    f"STOBOCONTACT / {index+1}\n, NAME = '{nm}'\n, I = {6+2*index}\n, J = {7+2*index}\n"
                    f", IRADIUS = {1000*nose['radius']}\n, EPARAMETER = 1.2\n, HPARAMETER = 1\n"
                    f", K = {case['k']/1000}\n, KORDER = 1\n, C = 0\n, D_F_C = 0\n, S_F_C = 0\n"
                    ", S_T_V = 100\n, D_T_V = 150\n, LENGTH = 200, 200, 10\n"
                ),
            ]
        )
    parts += [
        marker(10, "Ground.Anchor", 1, z=-150),
        (
            f"SPRINGDAMPER / 1\n, NAME = 'Centering'\n, I = 5\n, J = 10\n, TRANSLATION\n"
            f", K = {b['spring']/1000}\n, C = {b['damping']/1000}\n, LENGTH = 150\n, FORCE = 0\n"
        ),
        (
            "UNITS /\n, FORCE = Newton\n, FORCE_SYMBOL = 'N'\n, MASS = Kilogram\n, MASS_SYMBOL = 'kg'\n"
            ", LENGTH = Millimeter\n, LENGTH_SYMBOL = 'mm'\n, TIME = Second\n, TIME_SYMBOL = 's'\n"
            "ACCGRAV / IGRAV = 0, JGRAV = 0, KGRAV = 0\n"
            "OUTPUT/GRSAVE\n, RPLTSAVE = TRUE\n, MSGSAVE = TRUE\n, STEP_PLOT_FACTOR = 1\n, MATCH_ENDTIME = TRUE\n"
            f"INTPAR / ADVHYBRID\n, KMAX = 2\n, HMAX = {case['dt']}\n, INITIAL_H = 1e-7\n"
            ", ERROR = 1e-5\n, NDAMPING = 1\n, INTERPOLATE_H\n"
            "SOLVEROPTION /\n, INITIALVELOCITY = RELATIVE\n"
            f"INFO /\n, MODEL_NAME = '{case['id']}'\n, CURRENT_SYSTEM_NAME = '{case['id']}'\nEND\nEND\n"
        ),
    ]
    return "!== RecurDyn 2023 commercial shuttle ==\n!\n" + "\n".join(parts)


def native(exe, work, stem, rmd, duration, step, *, timeout=75):
    (work / (stem + ".rmd")).write_text(rmd, encoding="utf-8")
    (work / (stem + ".rss")).write_text(
        f"SIM/DYN, END={duration:.12g}, STEP={round(duration/step)}\nSTOP\n", encoding="ascii"
    )
    command = [str(exe), stem + ".rmd", stem + ".rss"]
    run = subprocess.run(
        command,
        cwd=work,
        input=b"\n",
        capture_output=True,
        timeout=timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    message = work / (stem + ".msg")
    if (
        run.returncode
        or not message.is_file()
        or "Analysis is accomplished successfully" not in message.read_text(errors="replace")
    ):
        raise RuntimeError(
            f"RecurDyn solve failed in {work}: " + run.stdout.decode(errors="replace")[-1800:]
        )
    return plot_channels(work / (stem + ".rplt"))


def verify_control(exe, work, archive):
    stem = "plane-500us-0"
    rmd = next(archive.rglob(stem + ".rmd"), PUBLISHED / "commercial/M01-control.rmd")
    cols = native(exe, work, "control", rmd.read_text(encoding="utf-8-sig"), 0.16, 0.0005)
    oracle = np.genfromtxt(PUBLISHED / "cases/M01-sources/recurdyn.csv", delimiter=",", names=True)
    np.testing.assert_allclose(cols["TIME"], oracle["time_s"], atol=1e-12, rtol=0)
    (force,) = [v for k, v in cols.items() if k.endswith("/NormalForce1")]
    position = cols["Bodies/Upper/Pos_TZ"]
    np.testing.assert_allclose((position - position[0]) / 1000, oracle["q0_m"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(force, oracle["force_N"], atol=2e-7, rtol=0)
    return {
        "fresh_control": "M01 commercial 55 mm sphere / plane",
        "frames": len(force),
        "RPLT_vs_ProcessNet_max_force_N": float(max(abs(force - oracle["force_N"]))),
        "RPLT_vs_ProcessNet_max_position_m": float(
            max(abs((position - position[0]) / 1000 - oracle["q0_m"]))
        ),
    }


def save_control(exe, work, archive, out):
    control = verify_control(exe, work, archive)
    control["raw_artifacts"] = {}
    for ext in (".rmd", ".rss", ".rplt", ".msg"):
        dest = out / ("M01-control" + ext)
        shutil.copyfile(work / ("control" + ext), dest)
        control["raw_artifacts"][dest.name] = hashlib.sha256(dest.read_bytes()).hexdigest()
    control["source"] = "results/aes/candidate-curves/cases/M01-sources/recurdyn.csv"
    (out / "M01-control.json").write_text(json.dumps(control, indent=2) + "\n", encoding="utf-8")
    return {k: v for k, v in control.items() if k != "raw_artifacts"}


def extract(case, cols):
    inputs = case["bodies"][0]
    t = cols["TIME"]
    np.testing.assert_allclose(
        t,
        np.arange(round(case["duration"] / case["output_dt"]) + 1) * case["output_dt"],
        rtol=0,
        atol=1e-11,
    )
    pos, vel, acc = (cols["Bodies/Shuttle/" + p + "_TZ"] / 1000 for p in ["Pos", "Vel", "Acc"])
    np.testing.assert_allclose([pos[0], vel[0]], [inputs["q0"], inputs["v0"]], atol=1e-11)
    normal = []
    names = []
    residual = []
    for name, sign, feat in zip(["Left", "Right"], [1, -1], case["features"][:2], strict=True):
        key = "Contact/Sphere To Box Contact/" + name + "/ContactPoints/ContactPoint1/NormalForce1"
        names.append(key)
        force = cols[key]
        expected = case["k"] * np.maximum(
            0.0, case["features"][2]["radius"] - sign * (pos + inputs["anchor"][0] - feat["centre"][0])
        )
        residual.append(float(max(abs(force - expected))))
        normal.append(force)
    spring = -inputs["spring"] * (pos - inputs["rest"]) - inputs["damping"] * vel
    spring_native = cols["Force/Translational Spring Damper/Centering/FZ_TSDA"]
    spring_error = float(max(abs(spring_native - spring)))
    balance = inputs["mass"] * acc - (normal[0] - normal[1] + spring_native)
    if max(residual) > 2e-7 or spring_error > 1e-9 or min(map(max, normal)) < 10:
        raise ValueError(
            f"Invalid commercial load channels: law errors {residual}, {spring_error}, peaks {list(map(max,normal))}"
        )
    info = {
        "status": "Fresh standalone RecurDyn 2023 dynamics",
        "raw_force_channels": names,
        "configuration": "A rigid rotation maps catalog +x onto solver +z. The ground spring is anchored at z=-150 mm and has free length 150 mm.",
        "springs": "Translational spring-damper, 36 N/m and 0.21 N s/m; the pair springs are 17,500 N/m with linear exponent and zero damping.",
        "samples": len(t),
        "maximum_internal_step_s": case["dt"],
        "output_step_s": case["output_dt"],
        "maximum_normal_law_residual_N": residual,
        "maximum_force_balance_residual_N": float(max(abs(balance))),
        "maximum_centering_law_residual_N": spring_error,
        "raw_centering_channel": "Force/Translational Spring Damper/Centering/FZ_TSDA",
        "native_force_peaks_N": [float(max(f)) for f in normal],
        "measured": "right_normal_N",
        "frames": "All 641 original outputs from 0 to 0.32 s. Force is the native normal-force channel.",
    }
    return np.column_stack([t, pos, vel, acc, *normal, spring_native, balance]), info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=INSTALLED / "Solver/RDSolverRun.exe")
    p.add_argument(
        "--control-inputs", type=Path, default=ROOT / "build/aes-benchmark/recurdyn-analytic/models"
    )
    p.add_argument("--out", type=Path, default=PUBLISHED / "commercial")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = json.loads((PUBLISHED / "mechanisms.json").read_text(encoding="utf-8"))
    # An isolated model directory also prevents the standalone solver overwriting results from an earlier run.
    with tempfile.TemporaryDirectory(prefix="nc-commercial-shuttle-") as tmp:
        work = Path(tmp)
        control = save_control(args.exe, work, args.control_inputs, args.out)
        print("commercial control", control, flush=True)
        for c in [c for c in cases if c["id"] in ("P05", "P06")]:
            stem = c["id"]
            cols = native(args.exe, work, stem, model(c), c["duration"], c["output_dt"])
            data, meta = extract(c, cols)
            refined = dict(c, dt=c["dt"] / 4)
            fine, other = extract(
                refined,
                native(args.exe, work, stem + "_refined", model(refined), c["duration"], c["output_dt"]),
            )
            ref = np.loadtxt(PUBLISHED / f"cases/{stem}.csv", delimiter=",", skiprows=1, usecols=(0, 1))
            np.testing.assert_allclose(data[:, 0], ref[:, 0], rtol=0, atol=2e-10)
            rms = lambda x: float(np.sqrt(np.mean(x * x)))
            meta["step_refinement"] = {
                "fine_maximum_internal_step_s": refined["dt"],
                "fine_balance_max_abs_N": other["maximum_force_balance_residual_N"],
                "right_load_change_max_abs_N": float(max(abs(fine[:, 5] - data[:, 5]))),
                "coarse_right_load_RMS_vs_catalog_N": rms(data[:, 5] - ref[:, 1]),
                "fine_right_load_RMS_vs_catalog_N": rms(fine[:, 5] - ref[:, 1]),
            }
            if (
                other["maximum_force_balance_residual_N"] >= meta["maximum_force_balance_residual_N"]
                or meta["step_refinement"]["fine_right_load_RMS_vs_catalog_N"]
                >= meta["step_refinement"]["coarse_right_load_RMS_vs_catalog_N"]
            ):
                raise ValueError(f"Refinement did not reduce the native errors: {meta['step_refinement']}")
            meta["channel_reader_validation"] = control
            meta["solver_sha256"] = hashlib.sha256(args.exe.read_bytes()).hexdigest()
            meta["solver"] = "RecurDyn Solver 2023 Windows x64 10.1.11516.0"
            meta["artifact_sha256"] = {}
            for ext in (".rmd", ".rss", ".rplt", ".msg"):
                src = work / (stem + ext)
                shutil.copyfile(src, args.out / src.name)
                meta["artifact_sha256"][src.name] = hashlib.sha256(src.read_bytes()).hexdigest()
            csvpath = args.out / (stem + ".csv")
            np.savetxt(
                csvpath,
                data,
                delimiter=",",
                comments="",
                fmt="%.17g",
                header="time_s,position_m,velocity_m_s,acceleration_m_s2,left_normal_N,right_normal_N,centering_force_N,force_balance_residual_N",
            )
            meta["artifact_sha256"][csvpath.name] = hashlib.sha256(csvpath.read_bytes()).hexdigest()
            (args.out / (stem + ".json")).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            print(stem, meta["native_force_peaks_N"], meta["maximum_force_balance_residual_N"], flush=True)


if __name__ == "__main__":
    main()
