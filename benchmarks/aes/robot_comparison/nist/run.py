"""Run one native solver or the validation sweep, keeping each method's unshifted 0.5 ms time samples."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import require_site
import argparse,hashlib,json,os,platform,subprocess,sys,time,zipfile
from model import ROOT,WORK,OUT,GEO,DURATION,OUTPUT,summary
import numpy as np
HERE=Path(__file__).resolve().parent
CASES={"offset010":(.10,1.),"offset030":(.30,1.),"offset040":(.40,1.),"offset045":(.45,1.),
       "offset050":(.50,1.),"offset060":(.60,1.),"tilt3":(.30,3.)}
ENGINES=("mujoco","drake","recurdyn","cad")

def step_tag(dt):
    return f"{dt*1e6:.8g}".replace(".","p")+"us"

def run_one(engine,case,dt,repeat,phase):
    require_site(engine)
    bias,tilt=CASES[case];name=f"{engine}-{step_tag(dt)}-r{repeat}"
    holder=WORK/phase/case/name;holder.mkdir(exist_ok=True,parents=True)
    path=holder/"trace.csv";logfile=holder/"trace.json"
    args=[str(bias),str(tilt),str(dt)]
    st=time.perf_counter()
    if engine=="recurdyn":
        cmd=[sys.executable,HERE/"commercial.py",*args,holder]
    elif engine=="cad":
        cmd=[WORK/"native/nist_planar",GEO,*args,str(DURATION),path]
    else:
        cmd=[sys.executable,HERE/"engines.py",engine,*args,path]
    rr=subprocess.run([str(x) for x in cmd],cwd=ROOT,capture_output=True,text=True,encoding="utf-8",errors="replace")
    elapsed=time.perf_counter()-st
    (holder/"process.log").write_text(rr.stdout+rr.stderr,encoding="utf-8")
    if rr.returncode:raise RuntimeError(f"{case}/{name}: {rr.stderr[-950:]} {rr.stdout[-350:]}")
    if engine=="cad":
        log=json.loads(rr.stdout.splitlines()[-1]);raw=np.loadtxt(path,delimiter=",",skiprows=1)
        if raw[0,0]!=0 or abs(raw[-1,0]-DURATION)>1e-10: raise ValueError("incomplete native execution")
        data=dict(**log,**summary(raw),engine="NurbsCONTACT compiled planar STEP / HHT")
    else:data=json.loads(logfile.read_text())
    data.update(case=case,bias_mm=bias,initial_tilt_deg=tilt,solver_dt_s=dt,
        repeat=repeat,phase=phase,host=platform.platform(),implementation=engine,
        launch_to_export_wall_s=elapsed,output_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        complete_wall_scope="fresh subprocess launch including engine/library loading, dynamics, observations, trace writing")
    target=OUT/"traces"/case;target.mkdir(parents=True,exist_ok=True)
    logfile.write_text(json.dumps(data,indent=2)+"\n")
    if repeat==1 and phase=="development":
        import shutil
        shutil.copyfile(path,target/(name[:-3]+".csv"))
        shutil.copyfile(logfile,target/(name[:-3]+".json"))
        if engine=="recurdyn" and int(round(dt*1e6))==50:
            with zipfile.ZipFile(target/"recurdyn-native.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
                for ext in ("rmd","rss","msg","rplt"):z.write(holder/("peg."+ext),"peg."+ext)
    print(case,name,data["outcome"],round(data["final_depth_mm"],4),round(data["peak_axial_N"],4),flush=True)
    return data


def prepare():
    require_site("prepare")
    import geometry
    from shutil import which
    start=time.perf_counter();report=geometry.make()
    compiler=os.environ.get("NIST_COMPILE_PART",str(ROOT/"build/server2-occt/nc_compile_part"))
    st=time.perf_counter()
    for p in sorted(GEO.glob("*.step")):subprocess.run([compiler,p,p.with_suffix(".ncpart")],check=True)
    report.update(native_step_to_ncpart_s=time.perf_counter()-st,all_offline_wall_s=time.perf_counter()-start)
    (OUT/"offline.json").write_text(json.dumps(report,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["prepare","run"])
    p.add_argument("--engine",nargs="+",choices=ENGINES,default=["mujoco","drake","cad"]);p.add_argument("--case",nargs="+",choices=CASES,default=list(CASES))
    p.add_argument("--dt",nargs="+",type=float,default=[.0001,.00005]);p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--phase",choices=["development","timing"],default="development");p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if a.action=="prepare":return prepare()
    for engine in a.engine:
        require_site(engine)
    for j in range(1,a.repeats+1):
        for case in a.case:
            for dt in a.dt:
                for engine in a.engine[j-1:]+a.engine[:j-1] if j<=len(a.engine) else a.engine:
                    record=WORK/a.phase/case/f"{engine}-{step_tag(dt)}-r{j}"/"trace.json"
                    if a.resume and record.exists() and json.loads(record.read_text()).get("complete_wall_scope"):continue
                    run_one(engine,case,dt,j,a.phase)


if __name__=="__main__":main()
