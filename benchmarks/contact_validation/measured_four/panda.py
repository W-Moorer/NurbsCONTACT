"""Prepare I.AM. v4 normal-impact reduction without using held-out rebound velocities."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from impact import ROOT, OUT, cases


def restitution(zeta):
    from scipy.integrate import solve_ivp
    def release(t, y):
        return y[0]+2*zeta*y[1]
    release.direction = -1
    release.terminal = True
    result = solve_ivp(lambda t,y: [y[1], -y[0]-2*zeta*y[1]], [0,35], [0,1],
                       events=release, rtol=1e-10, atol=1e-12, max_step=.04)
    return -float(result.y_events[0][0,1])


def prepare(h5):
    import h5py
    from scipy.optimize import brentq
    with h5.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    if checksum != "a7ac13f354fabd515599a519819999be8d71ba965cb007a37fb87ba9e29fd035":
        raise ValueError("Unexpected v4 HDF5 archive")
    records = []
    with h5py.File(h5) as h:
        names = sorted(key for key in h if key.startswith("Rec_"))
        if len(names) != 50:
            raise ValueError("Expected all 50 recordings")
        for i, key in enumerate(names):
            p = h[key]["SENSOR_MEASUREMENT/Panda_sensor/POSTPROCESSING"]
            idx = int(p["impidx"][0,0])-1
            J = p["wC_J_uAcL"][idx].reshape(6,7)
            M = p["M"][idx].reshape(7,7)
            ante, post = p["qdot_fitante"][-1], p["qdot_fitpost"][0]
            np.testing.assert_allclose(M, M.T, atol=1e-8)
            np.linalg.cholesky(M)
            # Verify which end of each fitted segment is at impact (derivative at t=0).
            for v,k in [(ante,"q_fitante"),(post,"q_fitpost")]:
                np.testing.assert_allclose(v, p[k].attrs["p3"], atol=1e-7)
            j = J[2]
            u = np.linalg.solve(M, j)
            mass = 1 / (j @ u)
            before, after = j @ ante, j @ post
            if not before < 0 < after:
                raise ValueError(key)
            records.append(dict(key=key, fit=i%5==0, incoming=float(before),
                                observed=float(after), mass=float(mass), Jn=j.tolist(),
                                impulse_map=u.tolist(), joint_ante=ante.tolist(), joint_post=post.tolist()))
        tool = h[names[0]]["ROBOT/FrankaEmikaRobot/CONFIGURATION/EE_MetalBall001/EE_MetalBall001"][()].tobytes()
    triangles=np.frombuffer(tool,offset=84,dtype=[("n","<f4",3),("v","<f4",(3,3)),("attr","<u2")])
    points=np.unique(triangles["v"].reshape(-1,3),axis=0).astype(float)
    cap=points[points[:,2]>40.]
    centre=np.linalg.lstsq(np.c_[2*cap,np.ones(len(cap))],(cap**2).sum(1),rcond=None)[0][:3]
    np.testing.assert_allclose(np.linalg.norm(cap-centre,axis=1),20.,atol=1e-5)
    fit = [r for r in records if r["fit"]]
    v, w = np.array([[r["incoming"], r["observed"]] for r in fit]).T
    e = float(-v@w/(v@v))
    zeta = brentq(lambda z: restitution(z)-e, .01, 10.)
    inputs = []
    for r in records:
        m, k = r["mass"], 1.e6
        dt = float(np.sqrt(m/k)/200)
        inputs.append(dict(key=r["key"], ball=m, radius=.020, velocity=r["incoming"], gap=2e-6,
                           beam=0., spring=0., gravity=0., k=k, exponent=1., c=2*zeta*np.sqrt(m*k),
                           dt=dt, end=dt*2400))
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT/"panda-inputs.json").write_text(json.dumps(dict(source="https://doi.org/10.4121/21655631.v4",
        sha256=checksum, calibrated_e=e, zeta=zeta, cases=inputs), indent=2)+"\n")
    (OUT/"panda-observations.json").write_text(json.dumps(records,indent=2)+"\n")


def cad(exe, work):
    sys.path.insert(0, str(ROOT/"benchmarks/aes/robot_comparison"))
    from execution_site import require_site
    require_site("cad")
    folder = (work/"panda-scenes").resolve()
    dest = (work/"cad").resolve()
    for path in (folder,dest):
        path.mkdir(exist_ok=True,parents=True)
    for shape, args in [("sphere",["sphere","20"]),("plate",["box","780","60","27.8","-13.9"])]:
        subprocess.run([exe,"make",*args,folder/(shape+".step")],check=True)
    for x in cases("panda"):
        scene = folder/(x["key"]+".scene")
        scene.write_text(f'''nc-contact-v1
gravity 0 0 0 1 2 1
coordinate {x["ball"]} {x["radius"]+x["gap"]} {x["velocity"]} 0 0 0 0
body "plate.step" 0 0 0 0 0 0 1 0 0 0 0 -1 0 0 0 0
body "sphere.step" {x["ball"]} 0 0 0 0 0 1 0 0 0 0 -1 0 0 0 1 0 0 0 1
probe 0 1 world 0 0 0 0 0 0 0 0 1 {x["k"]} 1 {x["c"]} 0 0.0005 0.003
''')
        subprocess.run([exe,scene,"0",str(x["dt"]),str(x["end"]),"1",dest/x["key"]],check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub=p.add_subparsers(dest="cmd",required=True)
    sub.add_parser("prepare").add_argument("h5",type=Path)
    s=sub.add_parser("cad")
    s.add_argument("exe",type=Path)
    s.add_argument("work",type=Path)
    a=p.parse_args()
    if a.cmd=="prepare":
        prepare(a.h5)
    else:
        from open_impact import require_site
        require_site("cad")
        cad(a.exe,a.work)
