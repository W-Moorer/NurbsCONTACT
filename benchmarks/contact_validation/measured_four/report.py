"""Join physical measurements by record ID, produce audit tables and matched curves."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from impact import ROOT, OUT, VALIDATION

NAMES=["NurbsCONTACT","MuJoCo","Drake","RecurDyn"]
ENGINE=["cad","mujoco","drake","recurdyn"]
COLORS=["#176094","#c06126","#31836a","#845884"]
STYLES=["-","--","-.",":"]


def curves(ax,x,measured,pred):
    ax.plot(x,measured,"o",ms=3.5,markerfacecolor="white",markeredgecolor=".15",label="Measured",zorder=5)
    for name,c,s in zip(NAMES,COLORS,STYLES):
        ax.plot(x,pred[name],s,color=c,label=name,lw=1.7)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.2)


def publish(fig,name):
    handles,labels=fig.axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=5,loc="upper center",frameon=False)
    fig.tight_layout(rect=[0,0,1,.90])
    fig.savefig(OUT/(name+".png"),dpi=175,bbox_inches="tight")
    plt.close(fig)


def scores(data,unit):
    return {name:{"unit":unit,"rmse":float(np.sqrt(np.mean((data[name]-data["measured"])**2))),
            "mae":float(np.mean(abs(data[name]-data["measured"])))} for name in NAMES}


def write(frame,name):
    if frame.isna().any().any():
        raise ValueError("Unmatched records in "+name)
    frame.to_csv(OUT/(name+".csv"),index=False,float_format="%.12g")


def impacts(work,metrics):
    refs=pd.read_csv(VALIDATION/"beam/measured.csv")
    b=pd.DataFrame(dict(key=[f"impact-{i+1:02}" for i in range(len(refs))],
                        approach_m_s=refs.impact_velocity_m_s,measured=refs.contact_duration_s*1e6))
    source=pd.read_json(OUT/"panda-observations.json")
    p=pd.DataFrame(dict(key=source.key,split=np.where(source.fit,"fit","holdout"),
        approach_mm_s=-source.incoming*1000,measured=source.observed*1000))
    for name,e in zip(NAMES,["cad","mujoco-native","drake-native","recurdyn"]):
        data=pd.read_csv(work/"paired"/(e+".csv")).set_index("key",verify_integrity=True)
        b[name]=b.key.map(data.duration_s)*1e6
        np.testing.assert_allclose(-b.key.map(data.initial_velocity_m_s),b.approach_m_s,atol=3e-8)
        if e=="recurdyn":
            p["RecurDyn_same_damper"]=p.key.map(data.exit_velocity_m_s)*1000
            data=pd.read_csv(work/"paired/recurdyn-rest.csv").set_index("key",verify_integrity=True)
        p[name]=p.key.map(data.exit_velocity_m_s)*1000
        np.testing.assert_allclose(-p.key.map(data.initial_velocity_m_s)*1000,p.approach_mm_s,atol=1e-5)
    for engine in ["mujoco","drake"]:
        aux=pd.read_csv(work/"paired"/(engine+".csv")).set_index("key")
        b[engine+"_shared_law"]=b.key.map(aux.duration_s)*1e6
        p[engine+"_shared_law"]=p.key.map(aux.exit_velocity_m_s)*1000
    p["constant_e"]=p.approach_mm_s*json.loads((OUT/"panda-inputs.json").read_text())["calibrated_e"]
    write(b,"beam-duration-us")
    write(p,"panda-exit-mm-s")
    h=p[p.split=="holdout"]
    metrics["beam"]=scores(b,"us")
    metrics["panda"]=scores(h,"mm/s")
    metrics["panda_controls"]={s:float(np.mean((h[s]-h.measured)**2)**.5)
        for s in ["RecurDyn_same_damper","constant_e"]}
    fig,ax=plt.subplots(1,2,figsize=(11,4.4))
    b=b.sort_values("approach_m_s")
    curves(ax[0],b.approach_m_s,b.measured,b)
    ax[0].set(xlabel="Incident speed (m/s)",ylabel="First contact duration (µs)",title="Steel ball on beam · 27 measured impacts")
    # Independent records share similar incoming speeds. Do not join measured trials in time.
    curves(ax[1],h.approach_mm_s.sort_values(),h.sort_values("approach_mm_s").measured,h.sort_values("approach_mm_s"))
    ax[1].set(xlabel="Incident normal speed (mm/s)",ylabel="Outgoing normal speed (mm/s)",
              title="Panda normal impact · 40 held-out records")
    publish(fig,"experimental-impacts")


def slides(work,metrics):
    records=json.loads((VALIDATION/"summary.json").read_text())["trials"]
    rows=[]
    pieces=[]
    for r in records:
        if r["split"]!="held-out" or r["family"] not in ["wood","plastic","metal"]:
            continue
        key=r["key"]
        obs=pd.read_csv(VALIDATION/"curves"/(key+".csv"))
        frame=pd.DataFrame(dict(key=key,material=r["family"],time_s=obs.time_s,measured=1000*obs.measured_m))
        for label,e in zip(NAMES,ENGINE):
            data=pd.read_csv(work/"slide-paired"/e/(key+".csv"))
            np.testing.assert_allclose(data.time_s,obs.time_s,atol=1e-9)
            frame[label]=1000*data.x_m
        pieces.append(frame)
        rows.append(dict(key=key,material=r["family"],**{n:s["rmse"] for n,s in scores(frame.iloc[2:],"mm").items()}))
    if len(rows)!=44:
        raise ValueError("Missing GAUGE trials")
    all_samples=pd.concat(pieces,ignore_index=True)
    per_trial=pd.DataFrame(rows)
    write(all_samples,"gauge-positions-mm")
    write(per_trial,"gauge-trial-rmse-mm")
    metrics["gauge"]={m:group[NAMES].mean().to_dict() for m,group in per_trial.groupby("material")}
    metrics["gauge"]["all"]=per_trial[NAMES].mean().to_dict()
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,key in zip(axes,["wood-06","metal-06","plastic-06"]):
        g=all_samples[all_samples.key==key]
        curves(ax,g.time_s,g.measured,g)
        ax.set(xlabel="Time (s)",title=key)
    axes[0].set_ylabel("Board-frame position (mm)")
    publish(fig,"experimental-sliding")


def gears(work,metrics):
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    metrics["nasa"]={}
    pieces=[]
    for key,ax in zip("abcd",axes.ravel()):
        frame=pd.read_csv(work/"paired"/f"nasa-{key}.csv").rename(columns={"measured_N":"measured","cad_N":NAMES[0]})
        frame["condition"]=key
        for label,e in zip(NAMES[1:],ENGINE[1:]):
            other=pd.read_csv(work/"paired"/f"nasa-{key}-{e}.csv")
            np.testing.assert_allclose(other.roll_deg,frame.roll_deg,atol=1e-9)
            frame[label]=other.force_N
        if (frame[NAMES].abs().max()>1e5).any():
            raise ValueError(f"Unverified gear load in condition {key}")
        pieces.append(frame)
        metrics["nasa"][key]=scores(frame,"N")
        curves(ax,frame.roll_deg,frame.measured,frame)
        ax.set(xlabel="Gear roll angle (deg)",ylabel="Single-tooth load (N)",title=f"NASA Fig. 7{key}")
    write(pd.concat(pieces),"nasa-tooth-load-N")
    publish(fig,"experimental-gears")


def gear_refinement(work,metrics):
    key="nasa-b"
    src=work/"refined"
    finer=pd.read_csv(src/(key+".csv")).rename(columns={"measured_N":"measured","cad_N":NAMES[0]})
    main=pd.read_csv(OUT/"nasa-tooth-load-N.csv").query("condition == 'b'")
    np.testing.assert_allclose(main.roll_deg,finer.roll_deg)
    np.testing.assert_allclose(main.measured,finer.measured)
    for label,e in zip(NAMES[1:],ENGINE[1:]):
        arr=pd.read_csv(src/(key+"-"+e+".csv"))
        np.testing.assert_allclose(arr.roll_deg,finer.roll_deg)
        finer[label]=arr.force_N
    metrics["nasa_b_half_step"]=scores(finer,"N")
    metrics["nasa_b_waveform_change_N"]={name:float(np.mean((finer[name].to_numpy()-main[name].to_numpy())**2)**.5)
                                         for name in NAMES}
    write(finer,"nasa-7b-half-step-N")


def pushes(work,metrics,pads=False):
    all_frames=[]
    group="push_equal_support" if pads else "push"
    metrics[group]={}
    fig,axes=plt.subplots(3,3,figsize=(12,9),sharex="col")
    for col,key in enumerate(["normal","oblique","grazing"]):
        obs=pd.read_csv(OUT/f"push-inputs/{key}-observed.csv")
        t=obs.t.to_numpy()
        sims={}
        for name,e in zip(NAMES,ENGINE):
            directory="pads" if pads and e!="cad" else "push"
            src=pd.read_csv(work/directory/f"{key}-{e}.csv")
            if src.t.iloc[0]>1e-9 or src.t.iloc[-1]<t[-1]-1e-8:
                raise ValueError("Incident push trajectory does not span the sensor window")
            sims[name]={k:np.interp(t,src.t,src[k]) for k in ("x_m","y_m","yaw_rad","force_N")}
        metrics[group][key]={}
        frame=pd.DataFrame(dict(key=key,time_s=t))
        for k in ("x_m","y_m","yaw_rad","force_N"):
            frame["measured_"+k]=obs[k]
            for n in NAMES:
                frame[n+"_"+k]=sims[n][k]
        for n in NAMES:
            s=sims[n]
            r=np.hypot(s["x_m"]-obs.x_m,s["y_m"]-obs.y_m)*1e3
            metrics[group][key][n]=dict(planar_rmse_mm=float(np.mean(r**2)**.5),
                 yaw_rmse_deg=float(np.mean(np.degrees(s["yaw_rad"]-obs.yaw_rad)**2)**.5),
                 force_rmse_N=float(np.mean((s["force_N"]-obs.force_N)**2)**.5))
        all_frames.append(frame)
        for row,(k,scale,label) in enumerate([("y_m",1000.,"Displacement y (mm)"),
                                 ("yaw_rad",180/np.pi,"Yaw (deg)"),("force_N",1.,"Pusher force (N)")]):
            ax=axes[row,col]
            for n,c,ls in zip(NAMES,COLORS,STYLES):
                ax.plot(t,scale*sims[n][k],ls,color=c,lw=1.3,label=n)
            ax.plot(t,scale*obs[k],color=".13",lw=1.2,alpha=.85,label="Measured")
            ax.spines[["top","right"]].set_visible(False)
            if col==0:
                ax.set_ylabel(label)
            if row==0:
                ax.set_title(key.capitalize()+" push")
            if row==2:
                ax.set_xlabel("Time (s)")
    write(pd.concat(all_frames),"mit-four-supports" if pads else "mit-push-curves")
    publish(fig,"experimental-pushing-equal-support" if pads else "experimental-pushing")


def gb2(work,metrics):
    records=json.loads((OUT/"gb2-row-inputs.json").read_text())["records"]
    measured=pd.read_csv(OUT/"gb2-encoder-bridge.csv")
    frames=[]
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    holdout={}
    col=0
    for key,rec in records.items():
        g=measured[measured.file==rec["file"]]
        angles=g.encoder_deg.to_numpy()
        # The common TDC range calibration cancels from this scalar row fraction.
        # It is not the vector sum of bearings reported by Keller et al.
        frame=pd.DataFrame(dict(record=key,fit=rec["fit"],encoder_deg=angles,
                               measured=50*(1+g.bridge_range_asymmetry.to_numpy())))
        for name,e in zip(NAMES,ENGINE):
            src=pd.read_csv(work/"gb2"/f"{key}-{e}.csv")
            np.testing.assert_allclose(src.encoder_deg,angles)
            frame[name]=50*(1+src.asymmetry.to_numpy())
        if not rec["fit"]:
            holdout[key]=scores(frame,"percentage points")
            curves(axes[col],angles,frame.measured,frame)
            axes[col].set(xlabel="Recorded shaft encoder (deg)",title=("-300 kN m pitch" if "_-300kNm_" in rec["file"]
                      else "Zero pitch")+" · "+rec["file"].split("_2014_11_12_")[1][:5].replace("_",":"))
            col+=1
        frames.append(frame)
    axes[0].set_ylabel("Upwind row share (%)")
    combined=pd.concat(frames,ignore_index=True)
    write(combined,"gb2-conditional-row-share")
    metrics["gb2"]=dict(holdout=holdout,pooled=scores(combined[~combined.fit],"percentage points"),
                         constant_fraction_rmse_pp=float(np.mean((combined[~combined.fit].measured-
                         combined[combined.fit].measured.mean())**2)**.5))
    publish(fig,"experimental-gb2")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("work",type=Path)
    p.add_argument("--gears",action="store_true")
    a=p.parse_args()
    summary={}
    impacts(a.work,summary)
    slides(a.work,summary)
    if a.gears:
        gears(a.work,summary)
        if (a.work/"refined/nasa-b-recurdyn.csv").is_file():
            gear_refinement(a.work,summary)
    if (a.work/"push").is_dir():
        pushes(a.work,summary)
    if (a.work/"pads").is_dir():
        pushes(a.work,summary,pads=True)
    if (a.work/"gb2").is_dir():
        gb2(a.work,summary)
    (OUT/"scores.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
