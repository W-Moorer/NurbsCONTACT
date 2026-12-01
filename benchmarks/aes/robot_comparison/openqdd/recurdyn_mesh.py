"""Construct native RecurDyn MMKS triangulated solid surfaces and solid contacts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import local_recurdyn_slot


import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"candidate_curves"))
from commercial_shuttle import marker, native, INSTALLED


def values(a):
    return ", ".join(format(float(x),".15g") for x in a)


def surface(surface_id, marker_id, body_id, name, points_mm, faces):
    """Points are in the part reference frame, triangles oriented outwards; emit surface+marker."""
    v=np.asarray(points_mm,dtype=float)
    f=np.asarray(faces,dtype=np.int64)
    tri=v[f]
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    norm=np.linalg.norm(normal,axis=1)
    if not len(v) or not len(f) or np.any(norm<=1e-13) or not np.isfinite(v).all():
        raise ValueError("Invalid solid contact triangle")
    normal/=norm[:,None]
    a=v.min(0)
    spread=np.ptp(v,axis=0)
    padding=max(.01*max(spread),1e-4)
    a-=padding
    size=spread+2*padding
    cells=np.clip(np.ceil(size/max(max(size)/12,1e-5)),2,48).astype(int)
    edges=np.sort(f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
    line_count=len(np.unique(edges,axis=0))
    rows=[marker(marker_id,name+"_Ref",body_id,*a),
          f"CSURFACE / {surface_id}",f", NAME = '##SOLID##_{name}'",f", RM = {marker_id}",
          ", MAX = "+values(size),f", BBLENGTH = {float(max(size)/8):.15g}",f", RLENGTH = {float(np.linalg.norm(size)/2):.15g}",
          ", TYPE = PATCH",", NCELL = "+", ".join(map(str,cells)),f", NO_PATCH = {len(f)} , NO_LINE = {line_count} , NO_NODE = {len(v)}",
          ", PATCHTYPE = EACHNODENORMAL",", PATCH = "]
    for face,n in zip(f,normal,strict=True):
        rows.append(", "+", ".join(map(str,face+1))+", "+", ".join([values(n)]*4))
    rows.append(", NODE = ")
    rows.extend(", "+values(p) for p in v-a)
    return "\n".join(rows)+"\n"


def solid_pair(pair_id, name, first_surface, second_surface, first_marker, second_marker, report_marker, stiffness_N_m,
               boundary_penetration_mm=.01):
    """First/I is the action body. Designate an existing marker on each body plus a reporting marker."""
    return (f"SOLIDCONTACT / {pair_id}\n, NAME = '{name}'\n, IFLOAT = {first_marker}\n, JFLOAT = {second_marker}\n"
            f", ICSURFACEID = {first_surface}\n, JCSURFACEID = {second_surface}\n"
            f", IDIRECTION = UP\n, JDIRECTION = UP\n, CFTYPE = 0\n, BPEN = {boundary_penetration_mm:.15g}\n"
            ", RDF = 0.25\n, AUTOGMP = 1\n, GMP = 0\n, AUTOLMP = 1\n, LMP = 0\n, ADVCF = 1\n"
            f", NOMAXCP = 1\n, CTOUTFLAG = 1\n, CTOUTNAME = '{name}'\n, CTRM = {report_marker}\n"
            f", HPARAMETER = 1\n, K = {stiffness_N_m/1000:.15g}\n, KORDER = 1\n, C = 0\n, D_F_C = 0\n"
            ", S_T_V = 0.01\n, D_T_V = 0.1\n, S_F_C = 0\n")


def tail(name,dt):
    return ("UNITS /\n, FORCE = Newton\n, FORCE_SYMBOL = 'N'\n, MASS = Kilogram\n, MASS_SYMBOL = 'kg'\n"
            ", LENGTH = Millimeter\n, LENGTH_SYMBOL = 'mm'\n, TIME = Second\n, TIME_SYMBOL = 's'\n"
            "ACCGRAV / IGRAV = 0, JGRAV = 0, KGRAV = 0\n"
            "OUTPUT/GRSAVE\n, RPLTSAVE = TRUE\n, MSGSAVE = TRUE\n, STEP_PLOT_FACTOR = 1\n, MATCH_ENDTIME = TRUE\n"
            f"INTPAR / ADVHYBRID\n, KMAX = 2\n, HMAX = {dt:.15g}\n, INITIAL_H = 1e-7\n"
            ", ERROR = 1e-5\n, NDAMPING = 1\n, INTERPOLATE_H\nSOLVEROPTION /\n, INITIALVELOCITY = RELATIVE\n"
            f"INFO /\n, MODEL_NAME = '{name}'\n, CURRENT_SYSTEM_NAME = '{name}'\nEND\nEND\n")


@local_recurdyn_slot()
def selftest(work):
    """Spherical mesh impacts a box mesh; bench solver reports native nonzero force."""
    import trimesh
    work.mkdir(exist_ok=True,parents=True)
    sphere=trimesh.creation.icosphere(subdivisions=2,radius=10.)
    box=trimesh.creation.box(extents=[50,50,4])
    box.apply_translation([0,0,-2])
    sphere.apply_translation([0,0,10.3])
    pieces=["! RecurDyn closed-surface reader test\nPART / 1, GROUND\n, NAME = 'Ground'\n, TYPEENTITY = GENERAL",
            marker(1,"GroundOrigin",1),marker(2,"GroundGuide",1,z=10.3),
            ("PART / 3\n, NAME = 'Ball'\n, TYPEENTITY = GENERAL\n, MASS = 1\n, CM = 4\n"
             ", IP = 40, 40, 40, 0, 0, 0\n, QG = 0, 0, 0\n, REULER = 0, 0, 0\n, VZ = -100"),
            marker(4,"BallCM",3,z=10.3),marker(5,"BallGuide",3,z=10.3),
            "JOINT / 1\n, NAME = 'Slider'\n, I = 5\n, J = 2\n, Translational",
            surface(1,11,1,"Block",box.vertices,box.faces),surface(2,12,3,"Nose",sphere.vertices,sphere.faces),
            marker(21,"Action",3),marker(22,"Base",1),solid_pair(1,"Hit",2,1,21,22,1,2e4),tail("MeshCheck",.000125)]
    channels=native(INSTALLED/"Solver/RDSolverRun.exe",work,"meshcheck","\n".join(pieces),.025,.00025)
    zs=channels["Bodies/Ball/Pos_TZ"];tm=channels["TIME"]
    forces=[(k,float(np.max(abs(a)))) for k,a in channels.items() if "SolidContact" in k and ("FZ_" in k or "FM_" in k)]
    print("time points",len(tm),"z min mm",min(zs),"max native forces",forces)
    if len(tm)!=101 or not any(val>1 for _,val in forces):
        raise ValueError("Did not exercise native contact")


if __name__=="__main__":
    selftest(Path("build/robot-comparison/openqdd/rmd-smoke"))
