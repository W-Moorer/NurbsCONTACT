"""Plot unshifted split-host responses. Input CSVs retain every native sample."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

from execution_site import require_site

if __name__=="__main__":
    require_site("render")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ENGINES={"cad":("NurbsCONTACT","#005f73","-"),"mujoco":("MuJoCo","#b25220","--"),
         "drake":("Drake","#537cb2","-."),"recurdyn":("RecurDyn","#76577e",":")}
CASES={
    "moveo":("Moveo wrist",401,.0001,"tool_x_displacement_mm","Tool displacement (mm)","upper_contact_x_N","Upper bearing force (N)"),
    "nist":("NIST peg insertion",281,.0005,"axial_reaction_N","Axial reaction (N)","depth_m","Insertion depth (mm)"),
    "openqdd":("OpenQDD planetary actuator",401,.0001,"carrier_Nm","Carrier torque (N m)","branch1_Nm","Planet 1 contribution (N m)"),
    "m06":("M06 two-stage reducer",50001,.0001,"output_contact_torque_Nm","Output contact torque (N m)","output_contact_torque_Nm","Output contact torque (N m)")}


def read_trace(path):
    with gzip.open(path,"rt") as f:
        return np.genfromtxt(f,delimiter=",",names=True)

def append_plate(pdf,fig,axes,folder,case):
    images={
        "moveo":[("moveo-overview","")],
        "nist":[("nist-overview","Assembly task board"),("nist-section","Peg and entrance chamfer")],
        "openqdd":[("openqdd-overview","Actuator assembly"),("openqdd-gearset","Ring, sun and three planets"),
                   ("openqdd-teeth","Working tooth flanks")],
        "m06":[("m06-overview","Two-stage gear train"),("m06-spur","First-stage spur contact"),
               ("m06-helical","Second-stage helical contact")]
    }[case]
    fig.set_layout_engine(None)
    fig.set_size_inches(9.0,6.4)
    for i,ax in enumerate(axes):
        ax.set_position([.085+i*.49,.095,.392,.335])
    for i,(stem,label) in enumerate(images):
        n=len(images)
        ax=fig.add_axes([.025+i*.95/n,.51,.94/n,.39])
        ax.imshow(plt.imread(folder/"models"/(stem+".png")))
        ax.set_axis_off()
        if label: ax.set_title(label,fontsize=9,pad=3)
    pdf.savefig(fig)


def make(out):
    require_site("render")
    manifest=json.loads((out/"provenance.json").read_text())
    if any(set(manifest["traces"].get(case,{}))!=set(ENGINES) for case in CASES):
        raise ValueError("Four complete trajectories are required for each mechanism")
    with PdfPages(out/"mechanisms-and-responses.pdf") as plates:
        return write_figures(out,plates)


def write_figures(out,plates):
    manifest=json.loads((out/"provenance.json").read_text())
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none"})
    metrics={}
    for case,(title,count,dt,main,ylabel,other,ylabel2) in CASES.items():
        records={}
        series={}
        for engine in ENGINES:
            item=manifest["traces"].get(case,{}).get(engine)
            path=out/item["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest()!=item["file_sha256"]:
                raise ValueError(f"Changed trace: {path}")
            x=read_trace(path)
            if len(x)!=count or not np.all(np.isfinite(x.view(float))):
                raise ValueError(f"Incomplete or nonfinite trace: {path}")
            np.testing.assert_allclose(x["time_s"],np.arange(count)*dt,rtol=0,atol=1e-9)
            series[engine]=x
        csv_folder=out/"comparison-csv"
        csv_folder.mkdir(exist_ok=True)
        channels=[main] if other==main else [main,other]
        columns=[series["cad"]["time_s"]]
        labels=["time_s"]
        for col in channels:
            for engine,x in series.items():
                columns.append(x[col])
                labels.append(f"{engine}_{col}")
        np.savetxt(csv_folder/(case+".csv"),np.column_stack(columns),delimiter=",",fmt="%.17g",
                   header=",".join(labels),comments="")
        fig,axes=plt.subplots(1,2,figsize=(8.2,2.85),layout="constrained")
        fig.suptitle(title,fontsize=12,fontweight="bold")
        if case=="moveo":
            ref=read_trace(out/"data/moveo-reference.csv.gz")
        if case=="m06":
            with np.load(out/"data/m06-balance.npz") as deck:
                brake=deck["brake_Nm"]; inertia,damping,nominal=deck["shaft_constants"]
        for engine,x in series.items():
            label,color,style=ENGINES[engine]
            if case=="openqdd" and engine=="cad":
                label+=" (sections)"
            t=x["time_s"]
            y=x[main]
            metrics1=dict(mean=float(np.trapezoid(y,t)/(t[-1]-t[0])),minimum=float(y.min()),maximum=float(y.max()),
                          peak_abs=float(np.max(abs(y))),peak_abs_time_s=float(t[np.argmax(abs(y))]))
            if "recurdyn" in series:
                metrics1["rms_difference_vs_recurdyn"]=float(np.sqrt(np.mean((y-series["recurdyn"][main])**2)))
            if case=="moveo":
                np.testing.assert_allclose(t,ref["time_s"],atol=1e-9,rtol=0)
                metrics1["max_displacement_difference_vs_reference_um"]=float(1000*np.max(abs(y-ref[main])))
                metrics1["both_bearings_reverse"]=bool(all(x[c].min()<-.05 and x[c].max()>.05
                    for c in ("upper_contact_x_N","lower_contact_x_N")))
            elif case=="nist":
                passed=np.flatnonzero(x["depth_m"]>=.007)
                metrics1.update(final_depth_mm=float(1000*x["depth_m"][-1]),peak_bending_Nm=float(max(x["bending_Nm"])),
                                first_7mm_s=float(t[passed[0]]) if len(passed) else None)
            elif case=="openqdd":
                np.testing.assert_allclose(y,x["branch1_Nm"]+x["branch2_Nm"]+x["branch3_Nm"],atol=1e-8,rtol=1e-8)
                np.testing.assert_allclose(x["motor_Nm"],.12*np.sin(2*np.pi*t/.04),atol=1e-9,rtol=0)
            else:
                v=x["v2_rad_s"]
                target=(inertia*(v[-1]-v[0])-np.trapezoid(brake,t)+damping*np.trapezoid(v-nominal,t))/(t[-1]-t[0])
                metrics1["mean_from_shaft_balance_Nm"]=float(target)
                metrics1["mean_balance_error_Nm"]=float(abs(target-metrics1["mean"]))
            records[engine]=metrics1
            for j,(ax,col) in enumerate(zip(axes,(main,other))):
                subset=(t>=.100-1e-12)&(t<=.125+1e-12) if case=="m06" and j else slice(None)
                ax.plot(t[subset]*(1 if case=="m06" else 1000),x[col][subset]*(1000 if col=="depth_m" else 1),
                        label=label,color=color,ls=style,lw=.85 if count>1000 else 1.4,alpha=.9)
        for ax,unit in zip(axes,(ylabel,ylabel2)):
            ax.set(xlabel="Time (s)" if case=="m06" else "Time (ms)",ylabel=unit)
            ax.grid(axis="y",color=".9",lw=.5)
        axes[0].legend(fontsize=7,framealpha=.88,ncol=2,loc="best")
        if case=="m06":
            axes[1].set_title("Brake loading, 0.100–0.125 s",fontsize=9)
        fig.savefig(out/(case+".pdf"),bbox_inches="tight")
        fig.savefig(out/(case+".png"),dpi=230,bbox_inches="tight")
        append_plate(plates,fig,axes,out,case)
        plt.close(fig)
        metrics[case]=records
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    return metrics


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    make(p.parse_args().folder)
