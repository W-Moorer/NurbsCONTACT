"""Time one fresh solver process from launch through export, on its assigned host."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import time

from execution_site import require_site

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = ROOT / "build/robot-comparison"
RESULT = ROOT / "results/aes/robot-comparison"
GRIDS = dict(moveo=(401,.0001), nist=(281,.0005), openqdd=(401,.0001), m06=(50001,.0001))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def invocation(case, engine, trial, dest, wrist_contact="matched"):
    py=sys.executable
    script=HERE/case
    base=BUILD/case
    tag=f"-split-t{trial}"
    if case=="moveo":
        key="native" if engine=="cad" else engine
        facets=0 if engine=="cad" else 32
        if engine=="mujoco" and wrist_contact=="constraint":
            tag+="-constraint"
        out=RESULT/case/"runs"/f"{tag[1:]}-{key}-{facets}-0.00005000.csv"
        cmd=[py,script/"run.py",key,"--label",tag[1:],"--facets",str(facets),"--dt",".00005"]
        if engine=="mujoco":cmd+=["--mj-contact",wrist_contact]
    elif case=="nist":
        out=dest/"nist.csv"
        if engine=="cad":
            cmd=[base/"native/nist_planar",RESULT/case/"geometry", ".3","1",".00005",".14",out]
        elif engine=="recurdyn":
            out=dest/"trace.csv"
            cmd=[py,script/"commercial.py",".3","1",".00005",dest]
        else:
            cmd=[py,script/"engines.py",engine,".3","1",".00005",out]
    elif case=="openqdd":
        geo=base/"coarse"
        if engine=="cad":
            out=dest/"native.csv"
            cmd=[base/"native-build/openqdd_cad",base/"sections-32-9/native.txt",out,"sections"]
        else:
            out=geo/(engine+tag+".csv")
            if engine=="recurdyn":
                cmd=[py,script/"commercial.py",geo,"--tag="+tag]
            else:
                cmd=[py,script/"mesh_engines.py",engine,geo,"--tag="+tag]
                if engine=="mujoco":
                    cmd+=["--mj-frame","pitch"]
    else:
        deck=base/"published-inputs"
        if engine in ("cad","recurdyn"):
            out=dest/"trace.csv"
            src=deck/("matched-gmsh.rmd" if engine=="recurdyn" else "scene/common-200.scene")
            cmd=[py,script/"native_runs.py",engine,dest,"--source",src]
            return cmd,out,dest/"native.json"
        out=dest/"mesh.csv"
        cmd=[py,script/"engines.py",engine,base/"point-mesh",deck/"assembly.npz",out.with_suffix("")]
        cmd+=["--mj-solver","PGS","--mj-integrator","Euler"] if engine=="mujoco" else ["--drake-contact","point"]
    native_stdout=engine=="cad" and case in ("nist","openqdd")
    return cmd,out,None if native_stdout else out.with_suffix(".json")


def check_grid(path,case):
    count,period=GRIDS[case]
    with path.open(newline="") as f:
        reader=csv.DictReader(f)
        seen=0
        for i,row in enumerate(reader):
            if abs(float(row["time_s"])-i*period)>1e-9 or not all(math.isfinite(float(v)) for v in row.values()):
                raise ValueError(f"Invalid physical output at {path}, sample {i}")
            seen+=1
        if seen!=count:
            raise ValueError(f"Incomplete {case} trajectory: {seen}/{count}")


def measure(case,engine,trial,wrist_contact):
    require_site(engine)
    group="split-trials-wrist-constraint" if (case,engine,wrist_contact)==("moveo","mujoco","constraint") else "split-trials"
    dest=BUILD/group/case/engine/str(trial)
    completed=dest/"measurement.json"
    trace=dest/"trace.csv"
    cmd,out,meta=invocation(case,engine,trial,dest,wrist_contact)
    argv=list(map(str,cmd))
    argv[0]=os.path.abspath(argv[0])
    if completed.is_file():
        record=json.loads(completed.read_text())
        prior=list(record["argv"])
        prior[0]=os.path.abspath(prior[0])
        if case=="moveo" and engine=="mujoco" and "--mj-contact" not in prior:
            prior+=["--mj-contact","matched"]
        if (record["trace_sha256"]!=sha(trace) or record["hostname"]!=socket.gethostname()
                or prior!=argv):
            raise ValueError(f"Prior measurement failed provenance check: {dest}")
        return
    dest.mkdir(parents=True,exist_ok=True)
    start=datetime.now(timezone.utc).isoformat()
    with (dest/"process.log").open("wb") as log:
        tic=time.perf_counter()
        rr=subprocess.run(argv,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        wall=time.perf_counter()-tic
    rr.check_returncode()
    check_grid(out,case)
    if out!=trace:
        shutil.copyfile(out,trace)
    raw=(json.loads(meta.read_text()) if meta else
         json.loads((dest/"process.log").read_text().splitlines()[-1]))
    record=dict(case=case,engine=engine,trial=trial,started_utc=start,hostname=socket.gethostname(),
                os=platform.platform(),cpu=platform.processor(),argv=argv,process_wall_s=wall,
                frames=GRIDS[case][0],output_period_s=GRIDS[case][1],trace_sha256=sha(trace),native=raw)
    tmp=dest/"measurement.tmp"
    tmp.write_text(json.dumps(record,indent=2)+"\n")
    tmp.replace(completed)
    print(case,engine,trial,round(wall,3),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases",nargs="+",choices=GRIDS,required=True)
    parser.add_argument("--engines",nargs="+",choices=("cad","mujoco","drake","recurdyn"),required=True)
    parser.add_argument("--trials",type=int,nargs="+",default=[1,2,3])
    parser.add_argument("--wrist-contact",choices=["matched","constraint"],default="constraint")
    args=parser.parse_args()
    for engine in args.engines:
        require_site(engine)
    for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[var]="1"
    for trial in args.trials:
        offset=(trial-1)%len(args.engines)
        for case in args.cases:
            for engine in args.engines[offset:]+args.engines[:offset]:
                measure(case,engine,trial,args.wrist_contact)
