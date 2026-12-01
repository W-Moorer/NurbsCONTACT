"""Run the actual frictionless facet-contact model in the RecurDyn MMKS solver."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import local_recurdyn_slot
import subprocess
from scipy.spatial.transform import Rotation
from time import perf_counter
from model import *
sys.path.insert(0,str(HERE.parent/"openqdd"))
from recurdyn_mesh import surface,solid_pair,tail,marker,INSTALLED
from commercial_shuttle import plot_channels


@local_recurdyn_slot()
def recurdyn_run(dt,n):
    tick=perf_counter();pin,rings,_=meshes(n);init=perf_counter()
    dst=BUILD/f"recurdyn-{n}-{dt:.8f}";dst.mkdir(parents=True,exist_ok=True)
    name="MoveoWrist"
    pieces=["! published BCN3D wrist geometry, controlled journal fit\nPART / 1, GROUND\n, NAME = 'Ground'\n, TYPEENTITY = GENERAL",
            marker(1,"GroundOrigin",1),marker(2,"DriveAnchor",1,*(1000*ANCHOR)),
            f"PART / 3\n, NAME = 'Wrist'\n, TYPEENTITY = GENERAL\n, MASS = {MASS}\n, CM = 4\n"
            +", IP = "+", ".join(str(x*1e6) for x in INERTIA)+", 0, 0, 0\n, QG = 0, 0, 0\n, REULER = 0, 0, 0",
            marker(4,"PayloadCentre",3,*(COM*1000)),marker(5,"LoadApplication",3,*(PULL*1000)),
            marker(6,"MovingReference",3),surface(1,11,3,"Pin",pin[0]*1000,pin[1])]
    for j,(v,f) in enumerate(rings):
        pieces.extend([surface(2+j,12+j,1,f"Ring{j}",v*1000,f),
            solid_pair(j+1,f"Fit{j}",1,2+j,6,1,1,K)])
    pieces.extend(["AXIAL_FORCE / 1\n, NAME = 'EccentricReversal'\n, I = 5\n, J = 2\n, TRANSLATION\n"
                   f", FUNCTION = -{LOAD}*SIN({2*np.pi/PERIOD:.16g}*TIME)\\\n",tail(name,dt)])
    (dst/(name+".rmd")).write_text("\n".join(pieces),encoding="utf8")
    (dst/(name+".rss")).write_text(f"SIM/DYN, END={DURATION}, STEP={round(DURATION/OUTPUT)}\nSTOP\n",encoding="ascii")
    exe=INSTALLED/"Solver/RDSolverRun.exe"
    start=perf_counter()
    with (dst/"solver.log").open("w",encoding="utf8") as log:
        proc=subprocess.run([str(exe),name+".rmd",name+".rss"],cwd=dst,stdout=log,stderr=subprocess.STDOUT,timeout=620)
    end=perf_counter();msg=(dst/(name+".msg")).read_text(encoding="ascii",errors="ignore")
    if proc.returncode or "Analysis is accomplished successfully" not in msg:
        raise RuntimeError(msg[-2600:])
    channels=plot_channels(dst/(name+".rplt"))
    def cols(*keys):return np.column_stack([channels["Bodies/Wrist/"+k] for k in keys])
    pos=cols("Pos_TX","Pos_TY","Pos_TZ")*.001
    euler=cols("Pos_YAW","Pos_PITCH","Pos_ROLL");w=cols("Vel_RX","Vel_RY","Vel_RZ")
    # Pick the angle convention by checking relative rotations against the
    # solver's angular velocity, including the radians/degrees conversion.
    def angular_residual(rot):
        rate=(rot[1:]*rot[:-1].inv()).as_rotvec()/OUTPUT
        return float(np.sqrt(np.mean((rate-.5*(w[1:]+w[:-1]))**2)))
    options=[Rotation.from_euler(order,euler,degrees=deg) for order in ["ZYX","zyx"] for deg in (False,True)]
    residuals=[angular_residual(r) for r in options];idx=int(np.argmin(residuals));rot=options[idx]
    rx=np.column_stack([channels[f"Contact/Solid Contact/Fit{i}/FX_SolidContact"] for i in range(2)])
    rows=np.array([record(t,c,r,force) for t,c,r,force in zip(channels["TIME"],pos,rot,rx)])
    return rows,{"preprocessing_s":init-tick,"model_initialization_s":start-init,"integration_s":end-start,
        "integration_includes":"standalone engine startup, internal model initialization, dynamic integration and native solver output",
        "native_channel_decode_s":perf_counter()-end,"attitude_choice":idx,"attitude_omega_check_rad_s":residuals,
        "engine_version":"RecurDyn 2023 standalone MMKS","raw_output":str(dst.relative_to(ROOT))}
