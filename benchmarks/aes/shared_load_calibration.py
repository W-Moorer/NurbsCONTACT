"""Compare load sharing laws on identical STEP regions in the elastic depth coordinates."""

import argparse
from fractions import Fraction as Q
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from cpu_cad_pressure_report import wrench


def power_load(depth, k, exponent, p):
    if k <= 0 or exponent <= 0 or p <= 1 or any(x < 0 for x in depth):
        raise ValueError("Expected nonnegative penetrations and positive elastic parameters")
    peak = max(depth, default=0.)
    if peak == 0:
        return 0., np.zeros(len(depth))
    r = np.asarray(depth)/peak
    total = sum(r**p)
    energy = k/(exponent+1)*peak**(exponent+1)*total**((exponent+1)/p)
    load = k*peak**exponent*total**((exponent+1)/p-1)*r**(p-1)
    return energy, load


def loads(depth, k, policy, p):
    d = np.asarray(depth)
    if not np.any(d > 0):
        return np.zeros_like(d)
    if policy == "shared":
        return k*d / np.count_nonzero(d > 0)
    if policy == "sum":
        return k*d
    if policy == "depth-weighted":
        return k*d*(d/sum(d))
    if policy == "power":
        return power_load(d,k,1,p)[1]
    raise ValueError(policy)


def loop_work(points, policy, k, p):
    total = 0.
    for a, b in zip(points, points[1:]):
        delta = np.asarray(b)-a
        work, _ = quad(lambda t: float(loads(a+t*delta,k,policy,p) @ delta), 0.,1., epsabs=1e-15)
        total += work
    return total


def evaluate(regions, source, reference):
    ref = {(r["stage"],r["step"]):r for r in reference["rows"]}
    info = {s["stage"]:s for s in source["stages"]}
    rows = []
    p = 57
    assert Q(21,20)**(p-1) < 4**2 <= Q(21,20)**p
    for row in regions:
        stage = info[row["stage"]]
        pose = stage["poses"][stage["steps"].index(row["step"])]
        patches = np.array(row["patches"])
        k = stage["stiffness_N_m"]
        baseline = wrench(patches.tolist(),pose[7:10],pose[10:13],k,stage["limit_m"],True)
        target = ref[row["stage"],row["step"]]
        np.testing.assert_array_equal(baseline,target["wrench"])
        lever = (np.cross(patches[:,:3]-pose[7:10],patches[:,3:6])+patches[:,6:9])@pose[10:13]
        depths = patches[:,-1]
        policies = ("shared","sum","depth-weighted","power")
        result = {}
        shallow = int(np.argmin(depths))
        just_touching = depths.copy()
        just_touching[shallow] = 0
        for policy in policies:
            f = loads(depths,k,policy,p)
            f0 = loads(just_touching,k,policy,p)
            if policy == "power":
                assert k*max(depths)*(1-1e-12) <= sum(f) <= 1.05*k*max(depths)
            result[policy] = dict(shaft_Nm=float(f@lever), finite_omission_Nm=float((f-f0)@lever),
                                  sum_normal_N=float(sum(f)))
        np.testing.assert_allclose(result["shared"]["shaft_Nm"],baseline[-1],rtol=1e-13,atol=1e-12)
        old = float(loads(just_touching,k,"shared",p)@lever)
        jump = -old/len(depths) if len(depths)>1 else 0.
        rows.append(dict(stage=stage["stage"],step=row["step"],regions=len(depths),shallow_depth_m=float(depths[shallow]),
                         common_jump_limit_Nm=jump, own_shallow_share_Nm=float(k*depths[shallow]*lever[shallow]/len(depths)),
                         policies=result))
    k, x, y = 1.6e8, 20e-6, 5e-6
    loop = np.array([[0.,0.],[x,0.],[x,y],[0.,y],[0.,0.]])
    work = {name:loop_work(loop,name,k,p) for name in policies}
    assert abs(work["power"]) < 1e-13 and abs(work["sum"]) < 1e-13
    assert abs(work["shared"]-k*(x*x-y*y)/4)<1e-13
    # Independently differentiate the energy at asymmetric and tied positive gaps.
    gradients = []
    for d in (np.array([x,y]),np.array([x,x]),np.array([.7*x,x,.8*x])):
        _, analytical = power_load(d,k,1,p)
        numeric = []
        for j in range(len(d)):
            h = 1e-11
            v = np.zeros_like(d)
            v[j] = h
            numeric.append((power_load(d+v,k,1,p)[0]-power_load(d-v,k,1,p)[0])/(2*h))
        gradients.append(float(np.max(np.abs(analytical-numeric)))/(k*max(d)))
    assert max(gradients) < 1e-8
    return dict(p=p, max_components=4, calibration_allowance=.05,
                equal_depth_four_ratio=4**(2/p), depth_loop_m=loop.tolist(), loop_work_J=work,
                normalized_gradient_errors=gradients, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[2]/"results/aes"
    def read(path):
        return json.loads(path.read_text())
    result = evaluate(read(root/"contact-research/shared-load/step-regions.json"),
                      read(root/"cpu-bezier/boundary/poses.json"),
                      read(root/"cpu-bezier/boundary/step-reference.json"))
    args.out.write_text(json.dumps(result,indent=1,allow_nan=False)+"\n",encoding="utf-8")
