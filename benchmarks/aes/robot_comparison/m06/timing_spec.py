"""Write the four-engine timing specification for the published M06 inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = Path("benchmarks/aes/robot_comparison/m06")
WORK = Path("build/robot-comparison/m06")
INPUTS = WORK / "published-inputs"
GEOMETRY = WORK / "point-mesh"


def engine_runs():
    cad_input = INPUTS / "scene/common-200.scene"
    rd_input = INPUTS / "matched-gmsh.rmd"
    configured = []
    engine_script = str((SCRIPTS/"engines.py").as_posix())
    native_script = str((SCRIPTS/"native_runs.py").as_posix())
    for name in (("RecurDyn",) if sys.platform == "win32" else ("MuJoCo", "Drake", "NurbsCONTACT")):
        if name in ("MuJoCo","Drake"):
            worker = [engine_script,name.lower(),GEOMETRY.as_posix(),(INPUTS/"assembly.npz").as_posix(),"{run}/trace"]
            if name=="MuJoCo":
                argv = [sys.executable,"-u",*worker,"--mj-solver","PGS","--mj-integrator","Euler"]
                threads = "MuJoCo standard serial CPU dynamics, math libraries limited to one thread"
            else:
                argv = [sys.executable, "-u", *worker, "--drake-contact", "point"]
                threads = "Server2 Drake discrete SAP, math libraries limited to one thread"
            phases = dict(initialization_s="initialization_s",integration_and_observation_s="solver_wall_s",export_s="export_s")
            evidence = "trace.json"
        else:
            cad = name=="NurbsCONTACT"
            argv = [sys.executable,"-u",native_script,"cad" if cad else "recurdyn","{run}","--source",
                    (cad_input if cad else rd_input).as_posix()]
            phases = dict(initialization_s="initialization_s",solver_process_s="solver_process_wall_s",
                          export_s="export_and_extraction_s")
            if cad:phases["integration_and_observation_s"]="solver_wall_s"
            else:phases["native_cpu_s"]="solver_cpu_s"
            threads = "OMP_NUM_THREADS=1 in the CAD backend" if cad else "Commercial standalone default; external math thread variables limited to one, internal solver thread count not independently established"
            evidence = "native.json"
        configured.append(dict(name=name,argv=argv,evidence="{run}/"+evidence,trace="{run}/trace.csv",
                               phases=phases,column="output_contact_torque_Nm",thread_settings=threads))
    return configured


def specification():
    files=[INPUTS/"scene/common-200.scene", INPUTS/"matched-gmsh.rmd",INPUTS/"assembly.npz",GEOMETRY/"geometry.json",SCRIPTS/"engines.py",SCRIPTS/"native_runs.py"]
    if sys.platform != "win32":
        files.remove(INPUTS/"matched-gmsh.rmd")
    files.extend(sorted(GEOMETRY.glob("*.obj")))
    files.extend(sorted((INPUTS/"cpu-contact/reducer-edge-compact").glob("*.ncpart")))
    hashes={path.as_posix():hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in files}
    return dict(case="M06 two-stage reducer",duration_s=5.,output_dt_s=.0001,repeats=3,threads=1,
                scope="Fresh process to written output, including import, native dynamics and trace extraction. Prepared collision inputs. A separate offline measurement is needed for a first-use total.",
                input_hashes=hashes,runs=engine_runs())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.write_text(json.dumps(specification(),indent=2)+"\n")
