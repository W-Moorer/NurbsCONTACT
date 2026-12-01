"""Prepare an independent fixed-axis contact specialization from STEP sections."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from execution_site import require_site


def prepare(samples, slices, dt):
    require_site("prepare")
    work=Path("build/robot-comparison/openqdd").resolve()
    inputs=work/"coarse"
    out=work/f"sections-{samples}-{slices}"
    out.mkdir(exist_ok=True)
    cfg=json.loads((inputs/"fixture.json").read_text())
    header,*rows=(inputs/"native.txt").read_text().splitlines()
    fields=header.split()
    fields[3]=str(dt)
    deck=[" ".join(fields)]
    timings=[]
    for i,(b,row) in enumerate(zip(cfg["bodies"],rows,strict=True)):
        path=out/(b["name"]+".profile")
        src=work/"parts"/(b["step_part"]+".step")
        cx,_,cz=b["native_center_m"]
        cmd=[work/"native-build/openqdd_sections",src,path,1000*cx,1000*cz,*cfg["tooth_band_source_y_mm"],
             b["teeth"]*samples,slices,int(i==0)]
        tic=time.perf_counter()
        subprocess.run(list(map(str,cmd)),check=True)
        timings.append(dict(body=b["name"],source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                            profile_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),wall_s=time.perf_counter()-tic))
        deck.append(f'"{path.as_posix()}"'+row.rpartition('"')[2])
    (out/"native.txt").write_text("\n".join(deck)+"\n")
    (out/"inputs.json").write_text(json.dumps(timings,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("samples",type=int)
    p.add_argument("slices",type=int)
    p.add_argument("--dt",type=float,default=.0001)
    args=p.parse_args()
    prepare(args.samples,args.slices,args.dt)
