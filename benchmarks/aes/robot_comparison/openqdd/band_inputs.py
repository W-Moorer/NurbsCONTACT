"""Reconstruct the radial and angular limits used by the registered tooth meshes."""
import json
import math
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from execution_site import require_site


def main():
    require_site("prepare")
    import numpy as np
    work=Path("build/robot-comparison/openqdd").resolve()
    mesh=work/"coarse"
    dest=work/"working-cad"
    dest.mkdir(exist_ok=True)
    cfg=json.loads((mesh/"fixture.json").read_text())
    bodies=cfg["bodies"]
    bearings=[math.atan2(b["center_m"][1],b["center_m"][0]) for b in bodies[2:]]
    low,high=cfg["tooth_band_source_y_mm"]
    head,*rows=(mesh/"native.txt").read_text().splitlines()
    output=[head]
    audit=[]
    for i,b in enumerate(bodies):
        name=b["step_part"]
        with np.load(mesh/(b["name"]+".npz")) as data:
            radii=np.linalg.norm(data["vertices"][:,:2],axis=1)*1000
        teeth=b["teeth"]
        n=cfg["angular_samples_per_tooth"]*teeth
        theta=2*math.pi*(np.arange(n)+.171)/n
        centers=bearings if i==0 else [] if i==1 else [bearings[i-2],bearings[i-2]+math.pi]
        keep=np.ones(n,dtype=bool)
        if centers:
            delta=np.angle(np.exp(1j*(theta[:,None]-centers)))
            keep=np.min(abs(delta),axis=1)<4*math.pi/teeth
        sectors=[]
        if keep.all():
            sectors=[(0.,2*math.pi)]
        else:
            for j in np.flatnonzero(keep & ~np.roll(keep,1)):
                size=1
                while keep[(j+size)%n]:
                    size+=1
                sectors.append((theta[j],2*math.pi*size/n))
        center=np.array(b["native_center_m"])*1000
        outer=float(radii.max())+(0 if i==0 else 2)
        inner=0. if i==0 else float(radii.min())
        source=work/"parts"/(name+".step")
        shape=dest/(name+".step")
        args=[center[0],center[2],low,high,inner,outer,*np.ravel(sectors)]
        tic=time.perf_counter()
        subprocess.run([str(work/"native-build/openqdd_band"),str(source),str(shape),*map(str,args)],check=True)
        audit.append(dict(source=name,center_mm=center.tolist(),inner_mm=inner,outer_mm=outer,
                          axial_mm=[low,high],sectors_rad=sectors,wall_s=time.perf_counter()-tic))
        output.append('"'+shape.as_posix()+'"'+rows[i].rpartition('"')[2])
    (dest/"native.txt").write_text("\n".join(output)+"\n")
    (dest/"generation.json").write_text(json.dumps(audit,indent=2)+"\n")


if __name__=="__main__":
    main()
