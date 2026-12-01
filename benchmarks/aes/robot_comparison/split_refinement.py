"""Measure changes on the original sampling grid using fresh server2 refinements."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from execution_site import require_site
from split_report import CASES, read_trace


def measure(folder):
    require_site("reference")
    build=Path("build/robot-comparison")
    result=Path("results/aes/robot-comparison")
    records=[]
    def compare(case,engine,label,src):
        base=read_trace(folder/f"data/{case}-{engine}.csv.gz")
        col=CASES[case][3]
        raw=np.genfromtxt(src,delimiter=",",names=True)
        if not np.isfinite(raw.view(float)).all(): raise ValueError(f"Nonfinite {src}")
        t=base["time_s"]
        ratio,rem=divmod(len(raw)-1,len(t)-1)
        if rem or ratio<1:raise ValueError(f"Non-nested grids {src}")
        x=raw[::ratio]
        np.testing.assert_allclose(t,x["time_s"],atol=1e-9,rtol=0)
        dif=x[col]-base[col]
        rec=dict(case=case,engine=engine,variant=label,source=str(src),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                 native_samples=len(raw),common_samples=len(t),channel=col,rms=float(np.sqrt(np.mean(dif**2))),
                 peak_abs_change_on_common_grid=float(max(abs(x[col]))-max(abs(base[col]))),
                 native_min=float(min(raw[col])),native_max=float(max(raw[col])),
                 max_same_time_difference=float(max(abs(dif))))
        if case=="nist":
            rec["final_depth_change_mm"]=float(1000*(raw["depth_m"][-1]-base["depth_m"][-1]))
        records.append(rec)
    for e in ("cad","mujoco","drake"):
        v="native" if e=="cad" else e
        facets=0 if e=="cad" else 64
        runs=result/"moveo/runs"
        label="server2-constraint" if e=="mujoco" else "server2-fine"
        compare("moveo",e,"25 us, 64 facets for mesh",runs/f"{label}-{v}-{facets}-0.00002500.csv")
        if e!="cad":
            label="server2-constraint" if e=="mujoco" else "server2-fixed"
            compare("moveo",e,"25 us, unchanged 32-facet mesh",runs/f"{label}-{v}-32-0.00002500.csv")
        compare("nist",e,"100 us versus 50 us",result/f"nist/traces/offset030/{e}-100us.csv")
        f=build/"m06/four-fine"/("cad/trace.csv" if e=="cad" else e+".csv")
        compare("m06",e,"50 us versus 100 us",f)
    for name in ("25","12p5","6p25","3p125"):
        compare("nist","drake",name.replace("p",".")+" us versus 50 us",result/f"nist/traces/offset030/drake-{name}us.csv")
    q=build/"openqdd"
    compare("openqdd","mujoco","50 us versus 100 us",q/"coarse/mujoco-pitch.00005.csv")
    compare("openqdd","drake","50 us versus 100 us",q/"coarse/drake-drakefine.csv")
    compare("openqdd","cad","50 us versus 100 us, same section grid",q/"sections-32-9/half.csv")
    alt=q/"sections-64-17/trace.csv"
    if alt.exists():
        with alt.open() as f:
            n=sum(1 for _ in f)-1
        if n==401:
            compare("openqdd","cad","64 angular samples per tooth, 17 axial sections",alt)
        else:
            records.append(dict(case="openqdd",engine="cad",variant="64 angular samples per tooth, 17 axial sections",
                status="incomplete",native_samples=n,expected_samples=401,
                last_accepted_time_s=float(np.genfromtxt(alt,delimiter=",",names=True)["time_s"][-1])))
    base=read_trace(folder/"data/supplement-moveo-mujoco-matched.csv.gz")
    ref=read_trace(folder/"data/moveo-reference.csv.gz")
    fine=np.genfromtxt(result/"moveo/runs/server2-fixed-mujoco-32-0.00002500.csv",delimiter=",",names=True)
    for x in (ref,fine):
        np.testing.assert_allclose(base["time_s"],x["time_s"],rtol=0,atol=1e-9)
    col=CASES["moveo"][3]
    records.append(dict(case="moveo",engine="mujoco-matched",variant="one common spring per bearing on 32-facet mesh",
        max_reference_error_um=float(1000*max(abs(base[col]-ref[col]))),
        fixed_mesh_time_refinement_um=float(1000*max(abs(base[col]-fine[col]))),
        both_bearings_reverse=bool(all(base[c].min()<-.05 and base[c].max()>.05 for c in ("lower_contact_x_N","upper_contact_x_N")))))
    (folder/"refinement.json").write_text(json.dumps(records,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    measure(p.parse_args().out)
