"""Measure geometric preparation in a fresh, server-side benchmark checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from execution_site import require_site


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def measure(root,compiler,kernel_lib,destination):
    require_site("prepare")
    suite=root/"benchmarks/aes/robot_comparison"
    work=root/"build/robot-comparison"
    results=root/"results/aes/robot-comparison"
    geo=root/"results/gears/models"
    products=(results/"moveo/geometry.json",work/"m06/point-mesh/geometry.json",results/"nist/geometry.json",
              work/"openqdd/parts_progress.json",work/"openqdd/sections-32-9/inputs.json")
    if any(p.exists() for p in products):raise FileExistsError("Use a fresh output checkout for source preparation timing")
    logs=destination.parent/"geometry-preparation-logs"
    logs.mkdir(exist_ok=True)
    clocks=[]
    def record(case,stage,cmd,*,occt=False):
        env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
        if occt:env["LD_LIBRARY_PATH"]=str(kernel_lib)
        out=logs/f"{case}-{stage}.log"
        start=time.perf_counter()
        with out.open("wb") as f:
            subprocess.run(list(map(str,cmd)),cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        clocks.append(dict(case=case,stage=stage,process_wall_s=time.perf_counter()-start,stdout_sha256=sha(out)))
        destination.write_text(json.dumps(dict(host=socket.gethostname(),stages=clocks),indent=2)+"\n")
        print(case,stage,round(clocks[-1]["process_wall_s"],3),flush=True)
    record("moveo","assembly_and_contact_dimensions",[sys.executable,suite/"moveo/source.py"])
    record("m06","convex_working_meshes",[sys.executable,suite/"m06/geometry.py",work/"m06/point-mesh","--tooth-only"])
    dest=work/"m06/compiled"
    dest.mkdir(exist_ok=True)
    for gear in ("1a","1b","2a","2b"):
        name=f"reducer-{gear}"
        record("m06",name,[compiler,geo/(name+".step"),dest/(name+".ncpart")],occt=True)
    record("nist","source_to_mesh_and_planar_step",[sys.executable,suite/"nist/geometry.py"])
    for src in sorted((results/"nist/geometry").glob("*.step")):
        record("nist",src.stem,[compiler,src,src.with_suffix(".ncpart")],occt=True)
    record("openqdd","extract_source_parts",[sys.executable,suite/"openqdd/prepare.py"])
    record("openqdd","register_phases",[sys.executable,suite/"openqdd/register.py"])
    record("openqdd","working_meshes",[sys.executable,suite/"openqdd/tooth_mesh.py","--level","coarse"])
    record("openqdd","working_sections",[sys.executable,suite/"openqdd/section_inputs.py","32","9"],occt=True)

def audit(root,old,path):
    require_site("prepare")
    import numpy as np
    def read(f):return json.loads(f.read_text(encoding="utf8"))
    def compare_sets(fresh,baseline,pattern):
        files=sorted(fresh.glob(pattern))
        if not files or {p.name for p in files}!={p.name for p in baseline.glob(pattern)}:
            raise ValueError(f"Geometry member sets differ for {fresh}")
        return {p.name:dict(fresh_sha256=sha(p),used_sha256=sha(baseline/p.name)) for p in files}
    rb=root/"build/robot-comparison"; ob=old/"build/robot-comparison"
    rr=root/"results/aes/robot-comparison"; ore=old/"results/aes/robot-comparison"
    obj=read(path)
    checks={}
    moveo=read(rr/"moveo/geometry.json")
    orig=read(ore/"moveo/geometry.json")
    checks["moveo"]=dict(archive_matches=moveo["archive_sha256"]==orig["archive_sha256"],
        max_tool_coordinate_change_m=float(np.max(abs(np.array(moveo["tool_benchmark_m"])-orig["tool_benchmark_m"]))),
        span_change_m=moveo["span_m"]-orig["span_m"])
    checks["m06_compiled"]=compare_sets(rb/"m06/compiled",ob/"m06/published-inputs/cpu-contact/reducer-edge-compact","*.ncpart")
    checks["m06_mesh"]=compare_sets(rb/"m06/point-mesh",ob/"m06/point-mesh","*.obj")
    checks["nist_compiled"]=compare_sets(rr/"nist/geometry",ore/"nist/geometry","*.ncpart")
    checks["nist_mesh"]=compare_sets(rr/"nist/geometry",ore/"nist/geometry","*.obj")
    for name,item in checks["nist_mesh"].items():
        item["text_identical_after_line_endings"]=(rr/"nist/geometry"/name).read_text()==(ore/"nist/geometry"/name).read_text()
    for name,item in checks["m06_mesh"].items():
        vertices=[]
        for base in (rb,ob):
            text=(base/"m06/point-mesh"/name).read_text().splitlines()
            vertices.append(np.array([list(map(float,s.split()[1:4])) for s in text if s.startswith("v ")]))
        item["max_convex_vertex_change_m"]=float(np.max(abs(vertices[0]-vertices[1])))
    checks["openqdd"]={}
    for fresh in sorted((rb/"openqdd/coarse").glob("*.npz")):
        name=fresh.stem
        with np.load(fresh) as x,np.load(ob/"openqdd/coarse"/fresh.name) as y:
            record=dict(faces_identical=np.array_equal(x["faces"],y["faces"]),
                        max_registered_vertex_change_m=float(np.max(abs(x["vertices"]-y["vertices"]))))
        profiles=[np.loadtxt(base/"openqdd/sections-32-9"/(name+".profile"),skiprows=1) for base in (rb,ob)]
        record["max_cad_radius_change_m"]=float(np.max(abs(profiles[0]-profiles[1])))
        checks["openqdd"][name]=record
    q=[read(b/"openqdd/registration.json")["phase_rad"] for b in (rb,ob)]
    checks["openqdd_phase_max_change_rad"]=float(np.max(abs(np.array(q[0])-q[1])))
    effects={}
    for engine,label in [("mujoco","mujoco-pitch.0001.csv"),("drake","drake-four1.csv")]:
        rerun=rb/"openqdd/coarse"/(engine+"-reprepared.csv")
        if not rerun.is_file():continue
        x=np.genfromtxt(rerun,delimiter=",",names=True)
        y=np.genfromtxt(ob/"openqdd/coarse"/label,delimiter=",",names=True)
        np.testing.assert_allclose(x["time_s"],y["time_s"],rtol=0,atol=1e-9)
        if len(x)!=401 or not np.isfinite(x.view(float)).all():raise ValueError("Incomplete rebuilt-geometry trace")
        dif=x["carrier_Nm"]-y["carrier_Nm"]
        effects[engine]=dict(source_sha256=sha(rerun),max_same_time_change_Nm=float(np.max(abs(dif))),
            rms_change_Nm=float(np.sqrt(np.mean(dif**2))),peak_abs_Nm=float(np.max(abs(x["carrier_Nm"]))))
    obj["openqdd_mesh_rebuild_response"]=effects
    # The NIST preparation script also exposes its timed mesh and STEP stages
    # inside the same process, which avoids charging interpreter startup twice.
    logs=path.parent/"geometry-preparation-logs"
    nist=(logs/"nist-source_to_mesh_and_planar_step.log").read_text()
    obj["nist_source_stages_s"]=json.loads(nist[nist.rfind("\n{")+1:])
    obj["input_equivalence"]=checks
    path.write_text(json.dumps(obj,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fresh_checkout",type=Path)
    p.add_argument("compiler",type=Path)
    p.add_argument("kernel_lib",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--compare-with",type=Path)
    p.add_argument("--audit-only",action="store_true")
    a=p.parse_args()
    if not a.audit_only:measure(a.fresh_checkout.resolve(),a.compiler.resolve(),a.kernel_lib.resolve(),a.out.resolve())
    if a.compare_with:audit(a.fresh_checkout.resolve(),a.compare_with.resolve(),a.out.resolve())
