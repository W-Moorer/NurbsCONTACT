"""Reduce raw engine outputs to observed samples, in the measurement frame."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys
import numpy as np
from impact import ROOT, VALIDATION


def read(file):
    return np.genfromtxt(file, delimiter=",", names=True)


def event(t, gap):
    enter = np.flatnonzero((gap[:-1]>=0) & (gap[1:]<0))
    leave = np.flatnonzero((gap[:-1]<0) & (gap[1:]>=0))
    if len(enter) < 1 or len(leave) < 1 or leave[0]<=enter[0]:
        raise ValueError("Missing first complete contact")
    def crossing(i):
        return t[i]-gap[i]*(t[i+1]-t[i])/(gap[i+1]-gap[i])
    return crossing(leave[0])-crossing(enter[0]),leave[0]


def impact(raw, output, engine):
    rows = []
    for file in sorted((raw/engine).glob("*.csv")):
        key = file.stem
        if not key.startswith(("impact-","Rec_")) or key.endswith(".stats"):
            continue
        a = read(file)
        t = a["time_s"]
        if engine=="cad":
            gap = a["p0_gap_m"]
            v = a["v1"]-a["v0"] if key.startswith("impact-") else a["v0"]
        else:
            gap, v = a["gap_m"], a["normal_velocity_m_s"]
        duration, i = event(t,gap)
        # At physical exit, speed can differ from the maximum reached while still compressed.
        alpha=-gap[i]/(gap[i+1]-gap[i])
        rows.append((key,duration,v[i]+alpha*(v[i+1]-v[i]),min(gap),v[0]))
    with (output/(engine+".csv")).open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["key","duration_s","exit_velocity_m_s","min_gap_m","initial_velocity_m_s"])
        writer.writerows(rows)


def nasa(raw,output,keys="abcd"):
    sys.path.insert(0, str(ROOT/"benchmarks/gears/experimental"))
    from compare import read_run
    from nasa_open import bins, wave, RB
    for key in keys:
        trace,stats=read_run(raw/"nasa"/("nasa-"+key))
        obs=read(ROOT/f"results/gears/experimental/measurements/nasa-7{key}.csv")
        x=obs["roll_deg"]
        # The rig has equal base radii. Recover the loaded gear angle from the
        # pinion encoder and transmission error, then index all runs in the
        # same nominal involute roll coordinate as the commercial shaft encoder.
        gear=trace["pinion_angle_rad"]+1e-6*trace["te_um"]/RB
        groups=defaultdict(list)
        for j,q in enumerate(gear):
            totals=defaultdict(float)
            for i in range(4):
                tooth=trace[f"id{i}"][j]
                if np.isfinite(tooth):
                    totals[-int(tooth)%28]+=trace[f"force{i}_N"][j]
            bins(groups,q,totals,trace["time"][j])
        force,n=wave(groups,x,np.median(np.diff(trace["time"])),stats["duration_s"])
        print(key,n,"complete encoder intervals",flush=True)
        out=np.column_stack([x,obs["force_N"],force])
        np.savetxt(output/f"nasa-{key}.csv",out,delimiter=",",comments="",
                   header="roll_deg,measured_N,cad_N",fmt="%.12g")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("engines",nargs="+")
    p.add_argument("--cases",default="abcd",help="NASA panel letters")
    a=p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    for e in a.engines:
        if e=="nasa":
            nasa(a.raw,a.output,a.cases)
        else:
            impact(a.raw,a.output,e)
