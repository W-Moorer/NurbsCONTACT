"""Replay closed-loop profile contacts and compare at every output time and Newton trial."""
import argparse
import hashlib
import io
import json
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp

from wheel_profile_input import SHA256, prepare

FIELDS = "prepare_s total_s force_calls columns tiles bounded_tiles pairs_refined newton force_refinements rejected_trials subdivisions dense_fallbacks audit_force_N audit_moment_Nm".split()
OUTPUTS = "time_s heave_m roll_rad heave_velocity roll_velocity left_N right_N left_local_Nm right_local_Nm axle_Nm".split()
DURATION, DT, SAMPLES = 1., .0005, 48
BN, BM = 2., .4


def native(exe, scene, backend, policy, samples=SAMPLES, dt=DT, audit=False, stride=1):
    args = [exe, scene, backend, policy, str(samples), str(round(DURATION/dt)), str(dt), str(BN), str(BM)]
    if stride>1:
        args.extend(["--stride",str(stride)])
    if audit:
        args.append("--audit")
    completed = subprocess.run(args, check=True, capture_output=True, text=True)
    header, body = completed.stdout.split("\n", 1)
    stats = dict(zip(FIELDS, [float(x) for x in header.split(",")], strict=True))
    return stats, np.loadtxt(io.StringIO(body), delimiter=",")


def independent(scene, times, samples, rtol):
    # Independent Lagrange interpolation and exact enumeration of every
    # possibly active column at each DOP853 stage.
    data = np.loadtxt(scene, skiprows=1)
    _, radius, z0, roll0 = map(float,scene.read_text().splitlines()[0].split())
    u = (np.arange(samples)+.5)/samples
    basis = np.array([(1-u)*(1-2*u), 4*u*(1-u), u*(2*u-1)])
    z = ((data[:,2:5]-data[:,5:8])@basis).ravel()
    sign = np.repeat([-1,1], len(data)//2)
    y = (sign[:,None]*(data[:,0,None]+np.diff(data[:,:2]) * u)).ravel()
    arm = (np.repeat(sign,samples)*radius+y)/.75
    k = np.repeat(2.e10*np.diff(data[:,:2]).ravel()/samples,samples)
    side = np.repeat(sign>0,samples)
    order = np.argsort(z); z,arm,k,y,side = (a[order] for a in (z,arm,k,y,side))
    max_arm = np.max(abs(arm))

    def loads(q, detailed=False):
        start = np.searchsorted(z, q[0]-max_arm*abs(q[1])-1e-14)
        a = arm[start:]
        f = k[start:]*np.maximum(0,z[start:]-q[0]-a*q[1])
        if detailed:
            r = side[start:]; m = y[start:]*f
            return (f[~r].sum(), f[r].sum(), m[~r].sum(), m[r].sum(), .75*(a*f).sum())
        return f.sum(), (a*f).sum()

    def rhs(t,x):
        f,m = loads(x[:2]); phase = 2*np.pi*t
        return [x[2],x[3],(f-20000-1500*np.sin(3*phase)-12000*x[2])/1500,
                (m+(10000*np.sin(2*phase)+900*np.sin(7*phase))/.75-8000*x[3])/(600/.75**2)]

    sol = solve_ivp(rhs, (0,DURATION), [z0,roll0,0,0], method="DOP853", rtol=rtol,
                    atol=rtol*1e-4, t_eval=times, max_step=.001)
    if not sol.success:
        raise RuntimeError(sol.message)
    q = sol.y.T.copy()
    forces = [loads(x[:2],True) for x in q]
    q[:,[1,3]] /= .75
    return np.column_stack([times,q,forces])


def body_wrenches(x):
    # Columns 5:9 store upward contact contributions on the wheelset, with
    # individual moments about the rail origins. Return signed loads on each body.
    return np.column_stack([x[:,5]+x[:,6], x[:,9], -x[:,5], -x[:,7], -x[:,6], -x[:,8]])


BODY_OUTPUTS = ["wheel_Fz_N","wheel_Mx_Nm","left_rail_Fz_N","left_rail_Mx_Nm",
                "right_rail_Fz_N","right_rail_Mx_Nm"]


def errors(x, ref):
    if x.shape!=ref.shape or np.max(abs(x[:,0]-ref[:,0]))>1e-10:
        raise ValueError("incompatible time grids")
    d=x-ref
    output = {k:float(np.max(np.abs(d[:,i]))) for i,k in enumerate(OUTPUTS) if i}
    output.update(zip(BODY_OUTPUTS,np.max(abs(body_wrenches(x)-body_wrenches(ref)),axis=0).tolist()))
    return output


def write(out, name, val):
    (out/name).write_text(json.dumps(val, indent=2, allow_nan=False)+"\n",encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe",type=Path); p.add_argument("archive",type=Path); p.add_argument("work",type=Path)
    p.add_argument("out",type=Path); p.add_argument("--repeats",type=int,default=6)
    p.add_argument("--reference-only",action="store_true")
    p.add_argument("--matched",action="store_true")
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True); a.work.mkdir(parents=True,exist_ok=True)
    scene=a.work/"wheel.txt"
    start=perf_counter(); rail_origin=prepare(a.archive,scene,256,3.5); setup=perf_counter()-start
    times=np.arange(round(DURATION/DT)+1)*DT
    digest=hashlib.sha256(scene.read_bytes()).hexdigest()
    if a.reference_only:
        runs=[]
        for n,tol in [(48,2e-8),(96,5e-9)]:
            r=independent(scene,times,n,tol); runs.append(r)
        np.savez(a.work/"wheel-reference.npz",traj=runs[-1],scene=digest)
        write(a.out,"reference.json",dict(max_change=errors(*runs),nodes_per_span=[48,96],
            integrator="DOP853",relative_tolerances=[2e-8,5e-9],scene=digest))
        return
    archive=np.load(a.work/"wheel-reference.npz")
    if str(archive["scene"])!=digest or json.loads((a.out/"reference.json").read_text())["scene"]!=digest: raise ValueError("reference input differs")
    ref=archive["traj"]
    keys=[(b,m) for b in ["strip","p2"] for m in ["dense","local","scheduled"]]
    if a.matched:
        # Fifteen microseconds resolves the high-frequency start-up motion.
        # Compare the six signed physical outputs at the same 2001 reference times.
        matched={}
        for rep in range(a.repeats):
            for b,m in keys[rep%len(keys):]+keys[:rep%len(keys)]:
                s,x=native(a.exe,scene,b,m,12,DT/32,stride=32)
                e=errors(x,ref)
                passed=all(e[n]<=(BM if n.endswith("Nm") else BN) for n in BODY_OUTPUTS)
                entry=matched.setdefault(b+"-"+m,dict(times_s=[],columns=s["columns"],
                    force_calls=s["force_calls"],newton=s["newton"],force_refinements=s["force_refinements"],
                    reference_errors=e,passes=passed))
                entry["times_s"].append(s["total_s"])
                # Keep completed cases recoverable for a long matched-accuracy replay.
                write(a.out,"matched.json",dict(scene=digest,dt_s=DT/32,columns_per_span=12,
                    output_times=len(times),force_budget_N=BN,moment_budget_Nm=BM,runs=matched))
        return
    stats={}; traces={}
    for rep in range(a.repeats):
        for b,m in keys[rep%len(keys):]+keys[:rep%len(keys)]:
            s,x=native(a.exe,scene,b,m)
            key=b+"-"+m
            if key in traces and not np.array_equal(traces[key],x):
                raise RuntimeError("nondeterministic response "+key)
            traces[key]=x; stats.setdefault(key,[]).append(s)
    summary={}
    for b,m in keys:
        key=b+"-"+m; x=traces[key]; matches=traces[b+"-dense"]
        s=stats[key]; times_run=[row["total_s"] for row in s]
        entry=dict(median_s=float(np.median(times_run)),timings_s=times_run,counts=s[0],
                   vs_dense=errors(x,matches),vs_independent=errors(x,ref))
        if m!="dense":
            audited,trace=native(a.exe,scene,b,m,audit=True)
            if not np.array_equal(trace,x): raise RuntimeError("audit changed trajectory")
            entry["audited_evaluations"]=audited["force_calls"]
            entry["same_pose_max_N"]=audited["audit_force_N"]
            entry["same_pose_max_Nm"]=audited["audit_moment_Nm"]
        summary[key]=entry
    # Separate convergence checks for the finite spatial and temporal discretizations.
    for n,h,label in [(48,DT/2,"half_dt"),(96,DT,"double_columns")]:
        _,x=native(a.exe,scene,"strip","dense",n,h)
        summary[label]=errors(x[::round(DT/h)],ref)
    x=traces["strip-dense"]
    write(a.out,"wheel-hht.json",dict(archive_sha256=SHA256,input_sha256=digest,rail_origin_mm=rail_origin,
        processor=platform.processor(),samples_per_span=SAMPLES,spans_per_rail=256,dt_s=DT,
        duration_s=DURATION,profile_preparation_s=setup,physical_budgets=[BN,BM],runs=summary,
        representations=errors(x,traces["p2-dense"]),peak_axle_Nm=float(np.max(abs(x[:,-1]))),
        simultaneous_fraction=float(np.mean((x[:,5]>1)&(x[:,6]>1)))))
    keep=np.arange(0,len(x),4)
    comparison=np.column_stack([x[keep,0],*[np.column_stack([trace[keep,1:3],body_wrenches(trace[keep])])
        for trace in [x,ref,traces["strip-scheduled"]]]])
    np.savetxt(a.out/"wheel-traces.csv",comparison,delimiter=",",fmt="%.10g",header=
        "time_s,"+",".join(f"{b}_{s}" for b in ("dense","ref","scheduled")
                            for s in ["heave_m","roll_rad",*BODY_OUTPUTS]),comments="")


if __name__=="__main__":
    main()
