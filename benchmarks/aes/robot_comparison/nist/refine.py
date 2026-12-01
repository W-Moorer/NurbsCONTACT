"""Halve each failed frozen test until its observables pass or the 3.125 µs floor is reached."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import require_site
import argparse
import json
from model import OUT
from run import CASES, ENGINES, run_one, step_tag

LIMITS = {"final_depth_mm":.25,"peak_axial_N":.25,"peak_bending_Nm":.012,"first_target_time_s":.002}
def failed(a,b):
    tests=[k for k,tol in LIMITS.items() if a[k] is not None and b[k] is not None and abs(a[k]-b[k])>tol+1e-10]
    if a["outcome"]!=b["outcome"]:tests.append("outcome")
    return tests

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine",nargs="+",choices=ENGINES,default=["mujoco","drake","cad"])
    p.add_argument("--case",nargs="+",choices=CASES,default=list(CASES))
    args=p.parse_args()
    for engine in args.engine:
        require_site(engine)
    for c in args.case:
        for m in args.engine:
            def read(dt):
                path=OUT/"traces"/c/(m+"-"+step_tag(dt)+".json")
                return json.loads(path.read_text()) if path.is_file() else None
            prev=read(.0001);curr=read(.00005)
            if not prev or not curr:raise RuntimeError(f"run the frozen base pair first for {c}/{m}")
            for us in (25,12.5,6.25,3.125):
                dt=us*1e-6;next_row=read(dt);fail=failed(prev,curr)
                if not fail and next_row is None:break
                if next_row is None:next_row=run_one(m,c,dt,1,"development")
                prev,curr=curr,next_row
            print(c,m,step_tag(curr["solver_dt_s"]),failed(prev,curr),flush=True)

if __name__=="__main__":main()
