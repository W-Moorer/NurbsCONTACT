"""Run a single Moveo implementation. All output times and rigid poses are retained."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import require_site
import argparse
import json
import os
import subprocess
from time import perf_counter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine",choices=["reference","native","mujoco","drake","drake-region","recurdyn"])
    parser.add_argument("--dt",type=float,default=.00005)
    parser.add_argument("--facets",type=int,default=48)
    parser.add_argument("--label",default="calibration")
    parser.add_argument("--mj-contact",choices=["matched","constraint"],default="matched")
    args=parser.parse_args();dt=args.dt;n=args.facets;engine=args.engine
    require_site(engine)
    from model import BUILD, NAMES, OUT, OUTPUT, SPAN, TOOL, np, reference
    if abs(OUTPUT/dt-round(OUTPUT/dt))>1e-9:raise ValueError("step must divide output grid")
    folder=OUT/"runs";folder.mkdir(parents=True,exist_ok=True);stem=f"{args.label}-{engine}-{n}-{dt:.8f}";start=perf_counter()
    if engine=="native":
        exe=BUILD/"native-build/moveo_native";raw=BUILD/(stem+".csv")
        result=subprocess.run([str(exe),str(dt),str(SPAN),*map(str,TOOL),str(raw)],capture_output=True,text=True)
        if result.returncode:raise RuntimeError(result.stderr[-2000:]+result.stdout[-500:])
        meta=json.loads(result.stdout);rows=np.loadtxt(raw,delimiter=",")
    elif engine=="reference":
        rows=reference(dt);meta={"integration_s":perf_counter()-start,"engine_version":"SciPy DOP853"}
    elif engine=="recurdyn":
        from commercial import recurdyn_run
        rows,meta=recurdyn_run(dt,n)
    elif engine=="drake-region":
        from drake_region import run
        rows,meta=run(dt,n)
    else:
        from mesh_engines import mujoco_run,drake_run
        rows,meta=mujoco_run(dt,n,args.mj_contact) if engine=="mujoco" else drake_run(dt,n)
    if "model_xml" in meta:(BUILD/(stem+".xml")).write_text(meta.pop("model_xml"),encoding="utf8")
    tic=perf_counter();np.savetxt(folder/(stem+".csv"),rows,delimiter=",",header=",".join(NAMES),comments="",fmt="%.15g")
    meta.update({"csv_export_s":perf_counter()-tic,"worker_wall_s":perf_counter()-start,"engine":engine,
                 "dt_s":dt,"facet_count":n,"samples":len(rows),"x_range_mm":[float(min(rows[:,1])),float(max(rows[:,1]))],
                 "support_rx_range_N":[[float(min(r)),float(max(r))] for r in rows[:,4:6].T]})
    (folder/(stem+".json")).write_text(json.dumps(meta,indent=2),encoding="utf8")
    print(json.dumps(meta,ensure_ascii=True))


if __name__=="__main__":main()
