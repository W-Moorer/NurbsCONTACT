"""Generate six cross-engine dynamics histories on identical output coordinates."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from common import write_case


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks/engines"))
import rigid

from legacy_coupled import coupled


def native_environment():
    # The OCCT build on Windows may depend on the matching vendor TBB DLLs.
    dlls = ROOT / "build/deps"
    folders = list(dlls.glob("opencascade-*/win64/vc*/bin"))
    folders.extend(sorted({p.parent for p in dlls.glob("3rdparty-*/**/*.dll")}))
    vcpkg = Path(os.environ.get("VCPKG_ROOT", "C:/vcpkg")) / "installed/x64-windows/bin"
    if vcpkg.is_dir():
        folders.append(vcpkg)
    os.environ["PATH"] = os.pathsep.join(map(str, folders)) + os.pathsep + os.environ["PATH"]


def native_id(exe):
    return {"program": exe.name, "sha256": hashlib.sha256(exe.read_bytes()).hexdigest()}


def spheres(out, name, exe, tmp):
    idx = "M01" if name == "plane" else "M02"
    step = 0.0005
    time = step * np.arange(round(rigid.DURATION / step) + 1)
    fixture = rigid.AES
    exact_pos, expected = rigid.exact(name, time, fixture)
    rigid.nc_models(exe, tmp, fixture)
    native_pos, native_force = rigid.nc_runner(exe, tmp, name, step, True, "HHT", fixture)
    native_times = np.genfromtxt(tmp / "nc.csv", delimiter=",", names=True)["time_s"]
    np.testing.assert_allclose(native_times, time, atol=3e-14, rtol=0)
    mj_pos, mj_force = rigid.mujoco_runner(name, step, True, "RK4", fixture)
    for pos, force in [(native_pos, native_force), (mj_pos, mj_force)]:
        rigid.statistics(name, step, pos, force, [(0.0, 0.0)], fixture)
        np.testing.assert_allclose(pos[0], exact_pos[0], atol=1e-14)
    curves = {"STEP / HHT": native_force, "MuJoCo RK4": mj_force}
    sources = [
        "benchmarks/engines/rigid.py",
        "benchmarks/engines/recurdyn.py",
        "benchmarks/aes/candidate_curves/legacy.py",
    ]
    provenance = {}
    for label, engine, path, manifest in [
        (
            "Drake RK3",
            "drake",
            f"linux-drake/{name}-runge_kutta3-500us.csv",
            "results/aes/drake-analytic-linux.json",
        ),
        (
            "RecurDyn",
            "recurdyn",
            f"recurdyn-analytic/{name}-500us.csv",
            "results/aes/recurdyn-analytic-windows.json",
        ),
    ]:
        archived = ROOT / "build/aes-benchmark" / path
        local = Path("results/aes/candidate-curves/cases") / (idx + "-sources") / (engine + ".csv")
        target = out / "cases" / (idx + "-sources") / (engine + ".csv")
        target.parent.mkdir(parents=True, exist_ok=True)
        origin = archived if archived.exists() else ROOT / local
        if origin.resolve() != target.resolve():
            shutil.copyfile(origin, target)
        raw = np.genfromtxt(target, delimiter=",", names=True)
        np.testing.assert_allclose(raw["time_s"], time, atol=2e-15, rtol=0)
        np.testing.assert_allclose(raw["ref_force_N"], expected, atol=2e-12, rtol=0)
        pos = np.column_stack([raw[f"q{i}_m"] for i in range(exact_pos.shape[1])])
        np.testing.assert_allclose(pos[0], exact_pos[0], atol=1e-14)
        stats, _ = rigid.statistics(name, step, pos, raw["force_N"], [(0.0, 0.0)], fixture)
        run = json.loads((ROOT / manifest).read_text(encoding="utf-8"))
        assert run["radius_m"] == fixture.radius and run["centered_pair"]
        summary = next(row for row in run["runs"] if row["case"] == name and row["step_s"] == step)
        np.testing.assert_allclose(stats["force_rms_N"], summary["force_rms_N"], rtol=2e-9, atol=1e-14)
        curves[label] = raw["force_N"]
        provenance[engine] = {
            "original_path": "build/aes-benchmark/" + path,
            "version": run["version"],
            "source_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "maximum_force_law_residual_N": stats["maximum_force_law_residual_N"],
        }
        sources.extend([manifest, local.as_posix()])
    title = {"plane": "Guided sphere against a plane", "spheres": "Head-on impact of two guided spheres"}[
        name
    ]
    details = {
        "plane": "One 1 kg sphere of radius 55 mm starts at z = 85 mm above the z = 12 mm plane, with initial velocity −0.45 m/s.",
        "spheres": "Two 1 kg sliders, 55 mm nominal radii, 140 mm initial centre spacing and 61 mm encounter radii. Initial velocities +0.225 and −0.225 m/s.",
    }[name]
    return write_case(
        out,
        idx,
        title,
        "Guided sphere impact",
        "dynamics",
        1000 * time,
        expected,
        curves,
        x_label="Time (ms)",
        y_label="Normal force (N)",
        reference_name="Closed-form force",
        configuration=details + " Zero gravity, 5 kN/m unilateral spring, 0.5 ms solver steps.",
        evidence="Fresh STEP/HHT and MuJoCo runs plus recorded Drake 1.58.0 and RecurDyn 2023 normal forces. Each force is checked against its own pose. Archived records match their published RMS errors.",
        note="The 12 mm contact layer is represented by the encounter geometry.",
        sources=sources,
        extra={
            "native": native_id(exe),
            "mujoco": mujoco.__version__,
            "sample_grid": "includes t=0 and t=160 ms; no interpolation",
            "activation_ms": 40.0,
            "effective_mass_kg": 1.0 if name == "plane" else 0.5,
            "archived_engines": provenance,
        },
    )


def reducer(out):
    src = "results/aes/cpu-bezier/responses.npz"
    reference_source = "results/aes/cpu-foundation/reducer-physics/closed-loop.npz"
    with np.load(ROOT / src) as data, np.load(ROOT / reference_source) as check:
        times = data["time_s"]
        np.testing.assert_allclose(times, np.arange(50_001) * 0.0001, atol=1e-11, rtol=0)
        ref = data["RecurDyn_output_torque_Nm"]
        np.testing.assert_array_equal(ref, check["rd_output_torque_Nm"])
        curves = {
            label: data[key + "_output_torque_Nm"]
            for label, key in [
                ("STEP / Bézier", "cad-bezier"),
                ("STEP patches", "cad-patch"),
                ("Mesh OBB", "mesh-obb"),
            ]
        }
        assert all(abs(f[0]) < 1e-9 for f in [ref, *curves.values()])
        return write_case(
            out,
            "M06",
            "Two-stage shared-shaft reducer",
            "Gear transmission",
            "dynamics",
            times,
            ref,
            curves,
            x_label="Time (s)",
            y_label="Output contact torque (N m)",
            reference_name="RecurDyn solid contact",
            configuration="Three shafts and four gear solids. The 24:48 spur pair drives the 22:44 helical pair on the common middle shaft. Nominal input is 1,800 rpm.",
            evidence="Recorded independent 5 s closed-loop simulations. The RecurDyn output contact torque is checked against the source commercial-response array.",
            note="RecurDyn is an external comparator. The models use different contact discretizations and force aggregation.",
            sources=[
                src,
                reference_source,
                "results/aes/cpu-bezier/README.md",
                "benchmarks/aes/cpu_bezier_results.py",
                "results/gears/models/reducer.csv",
                "benchmarks/aes/recurdyn_reducer.py",
            ],
            extra={
                "sample_grid": "All 50,001 original 0.1 ms outputs; no interpolation.",
                "history": "Archived solver runs; new common-coordinate extraction.",
                "reference_is_experimental": False,
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exe-dir", type=Path, default=ROOT / "build/aes-contact-studies/index-release/Release"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results/aes/candidate-curves")
    parser.add_argument("--cases", nargs="+", default=["M01", "M02", "M03", "M04", "M05", "M06"])
    args = parser.parse_args()
    native_environment()
    ext = ".exe" if os.name == "nt" else ""
    with TemporaryDirectory(prefix="nc-candidates-") as tmpdir:
        work = Path(tmpdir)
        for case in args.cases:
            if case in ("M01", "M02"):
                obj = spheres(
                    args.out,
                    {"M01": "plane", "M02": "spheres"}[case],
                    args.exe_dir / ("nc_contact" + ext),
                    work,
                )
            elif case == "M06":
                obj = reducer(args.out)
            elif case in ("M03", "M04", "M05"):
                exe = args.exe_dir / ("nc_hht" + ext)
                obj = coupled(args.out, case, exe, work, ROOT, native_id(exe))
            else:
                parser.error(f"unknown case {case}")
            print(case, obj["samples"], json.dumps(obj["metrics"], ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
