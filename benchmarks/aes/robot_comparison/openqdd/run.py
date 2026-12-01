"""Run the common locked-output benchmark; each solver starts in a separate process."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import require_site
import argparse
import json
import os
import shutil
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
WORK=ROOT/"build/robot-comparison/openqdd"
RESULT=ROOT/"results/aes/robot-comparison/openqdd"


def save(path,obj):
    tmp=path.with_suffix(".new")
    tmp.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)


def execute(key,cmd,*,timeout=1800):
    path=WORK/(key+"-status.json")
    tic=time.perf_counter()
    meta={"command":list(map(str,cmd)),"status":"running","started":time.strftime("%Y-%m-%d %H:%M:%S")}
    save(path,meta)
    try:
        with (WORK/(key+".out")).open("w",encoding="utf-8") as fout,(WORK/(key+".err")).open("w",encoding="utf-8") as ferr:
            p=subprocess.run(list(map(str,cmd)),cwd=ROOT,stdout=fout,stderr=ferr,timeout=timeout)
            meta["return_code"]=p.returncode;meta["status"]="completed" if p.returncode==0 else "failed"
    except subprocess.TimeoutExpired:
        meta["status"]="timeout"
    meta["elapsed_process_s"]=time.perf_counter()-tic
    save(path,meta)
    return meta


def run(args):
    for engine in args.engines:
        require_site(engine)
    WORK.mkdir(parents=True,exist_ok=True);RESULT.mkdir(parents=True,exist_ok=True)
    prep=WORK/"assembly.json"
    if not prep.exists():
        require_site("prepare")
        if execute("assembly",[sys.executable,HERE/"prepare.py"])["status"] != "completed":
            raise RuntimeError("OpenQDD input preparation failed. See the case log.")
    if not (WORK/"registration.json").exists():
        require_site("prepare")
        if execute("registration",[sys.executable,HERE/"register.py"])["status"] != "completed":
            raise RuntimeError("OpenQDD input preparation failed. See the case log.")
    source=json.loads((WORK/"registration.json").read_text())
    save(RESULT/"registration.json",source)
    d=WORK/args.level;cf=d/"fixture.json"
    if not cf.exists() or "phase_rad" not in json.loads(cf.read_text())["bodies"][0]:
        require_site("prepare")
        if execute("tooth-mesh-"+args.level,[sys.executable,HERE/"tooth_mesh.py","--level",args.level])["status"] != "completed":
            raise RuntimeError("OpenQDD input preparation failed. See the case log.")
    cfg=json.loads(cf.read_text())
    save(RESULT/("fixture-"+args.level+".json"),cfg)
    if args.step:cfg["dt_s"]=args.step
    cfg["duration_s"]=args.duration or cfg["duration_s"]
    # Prevent BLAS monopolizing all host cores on the auxiliary profile operations.
    os.environ["OPENBLAS_NUM_THREADS"]="1"
    for e in args.engines:
        tag=args.tag;key=e+"-"+args.level+tag
        if args.resume and (RESULT/(key+".csv")).exists() and (RESULT/(key+".json")).exists():
            previous=json.loads((RESULT/(key+".json")).read_text())
            same_input=(previous.get("status")=="completed" and previous.get("dt_s")==cfg["dt_s"]
                        and previous.get("duration_s")==cfg["duration_s"])
            if e=="native":same_input &= previous.get("cad_method","fixed-step")==args.cad_method
            if e=="mujoco":same_input &= previous.get("measured",{}).get("contact_frame")=="pitch"
            if same_input:continue
        if e=="native":
            cad_dir={"sections":WORK/"sections-32-9","bezier":WORK/"working-cad","fixed-step":d}[args.cad_method]
            if args.cad_method!="fixed-step" and args.level!="coarse":
                raise ValueError("The prepared sections and working-band CAD use coarse fixture registration")
            intext=(cad_dir/"native.txt").read_text()
            param, *rows = intext.splitlines()
            fields = param.split()
            fields[3:5] = [str(cfg["dt_s"]), str(cfg["duration_s"])]
            lines = [" ".join(fields)]
            for row, body in zip(rows, cfg["bodies"], strict=True):
                _, sep, parameters = row.rpartition('"')
                if not sep:
                    raise ValueError("Missing quoted STEP path in native input")
                if args.cad_method=="sections":
                    part=cad_dir/(body["name"]+".profile")
                else:
                    part=(WORK/"parts" if args.cad_method=="fixed-step" else cad_dir)/(body["step_part"]+".step")
                lines.append(f'"{part.as_posix()}"{parameters}')
            inp = d / ("native-run" + tag + ".txt")
            inp.write_text("\n".join(lines) + "\n")
            csvfile=d/(e+tag+".csv")
            cmd=[WORK/"native-build/openqdd_cad",inp,csvfile,args.cad_method]
        elif e in ("drake", "mujoco"):
            cmd=[sys.executable,HERE/"mesh_engines.py",e,d]
        else:
            cmd=[sys.executable,HERE/"commercial.py",d]
        if e!="native":
            cmd.extend(["--step",str(cfg["dt_s"]),"--duration",str(cfg["duration_s"]),"--tag="+tag])
        status=execute(key,cmd,timeout=args.timeout)
        if status["status"]=="completed":
            raw=d/(e+tag+".csv")
            if not raw.is_file():raise RuntimeError("No trace from "+key)
            with raw.open() as f:
                header=next(f);records=sum(1 for _ in f)
            if records!=round(cfg["duration_s"]/cfg["dt_s"])+1:
                raise RuntimeError(f"Incomplete trace {key}: {records} frames")
            shutil.copyfile(raw,RESULT/(key+".csv"))
            if e=="native":
                native=json.loads((WORK/(key+".out")).read_text().splitlines()[-1])
                status["cad_method"]=args.cad_method
            else:native=json.loads((d/(e+tag+".json")).read_text())
            status.update(measured=native,frames=records,dt_s=cfg["dt_s"],duration_s=cfg["duration_s"])
        save(RESULT/(key+".json"),status)
        if status["status"] != "completed":
            raise RuntimeError(f"{key}: {status['status']}, see {WORK}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--engines",nargs="+",choices=["native","drake","mujoco","recurdyn"],
                      default=["drake","mujoco","native"]);p.add_argument("--step",type=float);p.add_argument("--duration",type=float)
    p.add_argument("--tag",default="");p.add_argument("--level",choices=["coarse","fine"],default="coarse")
    p.add_argument("--timeout",type=int,default=1800);p.add_argument("--resume",action="store_true")
    p.add_argument("--cad-method",choices=["fixed-step","bezier","sections"],default="fixed-step")
    run(p.parse_args())
