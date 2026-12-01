"""Match GB2 acquisition channels by recorded encoder angle, before assigning any bearing load."""
import argparse
import io
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, welch
from impact import OUT


def roller_range(signal,azimuth):
    frequency,power=welch(signal,fs=100,nperseg=1024)
    band=(frequency>5)&(frequency<16)
    hz=frequency[band][np.argmax(power[band])]
    peaks,_=find_peaks(signal,distance=int(.68*100/hz),prominence=.04*np.ptp(signal))
    values=[]
    for lo,hi in zip(peaks[:-1],peaks[1:]):
        if not .72<=(hi-lo)*hz/100<=1.30:
            continue
        amplitude=(signal[lo]+signal[hi])/2-min(signal[lo:hi+1])
        mid=(lo+hi)//2
        values.append([int(azimuth[mid]//15)%24,amplitude])
    arr=np.array(values)
    if len(arr)<400:
        raise ValueError("Too few resolved roller passages")
    out=[]
    for a in range(24):
        subset=arr[arr[:,0]==a,1]
        if len(subset)<10:
            raise ValueError("Poor azimuth coverage")
        out.append(np.mean(subset))
    return np.array(out),float(hz),len(arr)


def inspect(folder):
    from nptdms import TdmsFile
    tables=[]
    meta=[]
    with zipfile.ZipFile(folder/"gb2-rated-static.zip") as z:
        for file in sorted(z.namelist()):
            if "/SlowData/Static_NTL_7A_" not in file or not any(s in file for s in ("_0kNm_","_-300kNm_")):
                continue
            g=TdmsFile.read(io.BytesIO(z.read(file)))["SlowData"]
            az=g["LSS_Azimuth"][:]%360
            row=pd.DataFrame(dict(file=Path(file).name,encoder_deg=7.5+15*np.arange(24)))
            summary={}
            for name in ("BU_Kb00_25","BU_Kb00_75","BD_Kb00_25","BD_Kb00_75"):
                if g[name].properties["Units"]!="mV/V":
                    raise ValueError(name+" units")
                values,hz,n=roller_range(g[name][:],az)
                row[name+"_range_mV_per_V"]=values
                summary[name]={"dominant_pass_hz":hz,"accepted_passages":n}
            up=(row.BU_Kb00_25_range_mV_per_V+row.BU_Kb00_75_range_mV_per_V)/2
            down=(row.BD_Kb00_25_range_mV_per_V+row.BD_Kb00_75_range_mV_per_V)/2
            row["bridge_range_asymmetry"]=(up-down)/(up+down)
            for key in ("PlanetB_Rim_0","PlanetB_Rim_90","PlanetB_Rim_180"):
                row[key+"_mm"]=[np.mean(g[key][:][(az//15)==i]) for i in range(24)]
            p=g["kW"][:]
            w=g["LSS_Speed"][:]*2*np.pi/60
            meta.append(dict(file=Path(file).name,tdc_channels=summary,
                LSS_torque_kNm=float(np.mean(g["LSS_TQ"][:])),mean_speed_rpm=float(np.mean(g["LSS_Speed"][:])),
                dynamometer_torque_kNm=float(np.mean(g["Dyno_Torque"][:])),
                electrical_power_over_speed_kNm=float(np.mean(p/w)),
                middle_probe_metadata=str(g["PlanetB_Rim_90"].properties["Description"])))
            tables.append(row)
    if len(tables)!=4:
        raise ValueError("Unexpected number of GB2 records")
    pd.concat(tables,ignore_index=True).to_csv(OUT/"gb2-encoder-bridge.csv",index=False,float_format="%.10g")
    (OUT/"gb2-acquisition.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    a=p.parse_args()
    inspect(a.folder)
