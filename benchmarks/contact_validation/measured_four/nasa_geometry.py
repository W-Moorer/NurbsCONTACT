"""Make one reusable convex working tooth per NASA STEP gear."""
from pathlib import Path
import sys
import argparse
import numpy as np
from impact import ROOT
sys.path.insert(0,str(ROOT/"benchmarks/aes/robot_comparison/m06"))
from geometry import profile, oriented_hull, obj, cq, require_site


def prepare(output):
    require_site("prepare")
    output.mkdir(exist_ok=True,parents=True)
    for side in "ab":
        path=ROOT/f"results/gears/experimental/revised/models/rig28-flex-1{side}.step"
        faces=cq.importers.importStep(str(path)).val().Faces()
        if len(faces)!=171:
            raise ValueError("Unexpected NASA STEP face order")
        base,_=profile(faces[:6],32,2)
        points=base[[0,-1],:-2].reshape(-1,3)
        tri,_=oriented_hull(points)
        obj(output/(side+".obj"),points,tri)
        print(side,"pitch circle radius 44.45 mm, tooth radius range mm",
              1000*np.linalg.norm(points[:,:2],axis=1).min(),1000*np.linalg.norm(points[:,:2],axis=1).max())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    prepare(p.parse_args().output)
