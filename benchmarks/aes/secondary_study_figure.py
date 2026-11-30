"""Plot closed-loop reaction moments and the separate public-profile event replay."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
folder = ROOT/"results/aes/contact-research/secondary-events"
trace = np.genfromtxt(folder/"trajectory.csv", names=True, delimiter=",")
ref = json.loads((folder/"results.json").read_text())["reference"]
rail = json.loads((folder/"manchester.json").read_text())
fig,(a,b) = plt.subplots(1,2,figsize=(7.1,3.1),layout="constrained",
                         gridspec_kw={"width_ratios":[1.4,1]})
t = trace["time_s"]*1000
for begin,end in zip(ref["events_s"][::2],ref["events_s"][1::2]+[t[-1]/1000]):
    a.axvspan(begin*1000,end*1000,alpha=.14,color="#008367",lw=0)
a.plot(t,trace["endpoint_moment_Nm"],color="#be552e",lw=1.05,label="Step endpoints")
a.plot(t,trace["reference_moment_Nm"],color="#202735",lw=1.8,label="Independent solution")
a.plot(t[::15],trace["cad_tight_moment_Nm"][::15],"o",ms=2.5,mfc="white",
       mec="#008367",mew=.8,label="Local event steps")
a.set(xlabel="Time (ms)",ylabel="Shoe reaction moment (N m)",title="Guided shoe on two rails")
a.legend(fontsize=7,loc="upper center",bbox_to_anchor=(.5,-.22),frameon=False,ncol=2,columnspacing=.9)
t = np.linspace(0,10,801)
b.plot(t,2+10*(1-(2*t/10-1)**2),color="#202735",lw=1.7)
b.axhline(rail["second_peak_approach_um"],color="#be552e",lw=1.1,ls="--",label="Second region loads")
begin,end = np.array(rail["reference_event_times_s"])*1000
b.axvspan(begin,end,color="#008367",alpha=.14,lw=0)
b.scatter([begin,end],[rail["second_peak_approach_um"]]*2,color="#008367",s=14,zorder=3)
b.set(xlabel="Time (ms)",ylabel=r"Prescribed approach ($\mu$m)",title="S1002 wheel and UIC60 rail")
b.legend(fontsize=7,loc="upper center",bbox_to_anchor=(.5,-.22),frameon=False)
for ax in (a,b):
    ax.spines[["right","top"]].set_visible(False)
    ax.tick_params(labelsize=7)
    ax.title.set_fontsize(9)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
fig.savefig(ROOT/"docs/AES/figures/secondary-support-studies.pdf",metadata={"CreationDate":None,"ModDate":None})
