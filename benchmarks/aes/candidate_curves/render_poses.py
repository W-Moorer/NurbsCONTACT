"""Prepare Blender inputs from the checked model geometry and study trajectories."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp, trapezoid
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TARGET = ROOT / "results/aes/candidate-curves"
VARIANTS = {
    "P02": "tip-stop-rocker-fast",
    "P04": "opposed-rockers-single-arm",
    "P06": "double-stop-shuttle-leftward",
    "P08": "two-shoe-beam-leftward",
    "P10": "cam-rocker-fast",
    "P12": "wedge-plunger-heavy",
    "P14": "split-jaw-press-heavy",
}


def cam_pose(count):
    from legacy_coupled import Mechanism

    m = Mechanism("M04" if count == 1 else "M05")

    def deriv(t, s):
        q, v = np.split(s, 2)
        return np.r_[v, (m.smooth(t, q, v) + m.analytic_contact(q)[0]) / m.mass]

    times = np.linspace(0, 2, 1001)
    sol = solve_ivp(
        deriv,
        (0, 2),
        np.r_[m.q0, m.v0],
        method="DOP853",
        rtol=1e-9,
        atol=1e-11,
        max_step=0.005,
        t_eval=times,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    qq = sol.y[: m.n].T
    score = np.array([m.analytic_contact(q)[1] for q in qq]) if count == 1 else qq[:, -1]
    idx = int(np.argmax(score))
    return [[q[::2].tolist(), q[1::2].tolist()] for q in [qq[0], qq[idx]]]


def gear_mesh(path, cache):
    # Tessellate the exact published source solid, with completeness checked
    # on each triangulated face. The render cache is outside the repository.
    from OCP.STEPControl import STEPControl_Reader
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.TopLoc import TopLoc_Location
    from hashlib import sha256

    dest = cache / (path.stem + "-" + sha256(path.read_bytes()).hexdigest()[:12] + ".npz")
    if not dest.exists():
        reader = STEPControl_Reader()
        if int(reader.ReadFile(str(path))) != 1 or not reader.TransferRoots():
            raise ValueError(path)
        shape = reader.OneShape()
        BRepMesh_IncrementalMesh(shape, 0.065, False, 0.14, True).Perform()
        it = TopExp_Explorer(shape, TopAbs_FACE)
        pts = []
        idx = []
        while it.More():
            face = TopoDS.Face_s(it.Current())
            loc = TopLoc_Location()
            tri = BRep_Tool.Triangulation_s(face, loc)
            if not tri:
                raise ValueError(f"Unmeshed STEP face {path}")
            offset = len(pts)
            for i in range(1, tri.NbNodes() + 1):
                p = tri.Node(i).Transformed(loc.Transformation())
                pts.append([p.X() * 0.001, p.Y() * 0.001, p.Z() * 0.001])
            for i in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(i).Get()
                if face.Orientation() == TopAbs_REVERSED:
                    b, c = c, b
                idx.append([offset + a - 1, offset + b - 1, offset + c - 1])
            it.Next()
        np.savez_compressed(dest, points=pts, triangles=idx)
    return str(dest.resolve())


def reducer(cache):
    folder = ROOT / "results/gears/models"
    with (folder / "reducer.csv").open() as f:
        rows = list(csv.DictReader(f))
    with np.load(ROOT / "results/aes/cpu-bezier/responses.npz") as a:
        t = a["time_s"]
        idx = int(np.argmin(abs(t - 0.112)))
        rotation = trapezoid(a["cad-bezier_speed"][: idx + 1], x=t[: idx + 1], axis=0)
    return [
        {
            "mesh": gear_mesh(folder / row["step"], cache),
            "x": float(row["center_x_mm"]) * 0.001,
            "z": float(row["z_mm"]) * 0.001,
            "angles": [
                float(row["angle_zero_rad"]),
                float(row["angle_zero_rad"]) + rotation[int(row["shaft"])],
            ],
        }
        for row in rows
    ]


def base_pose(case):
    sys.path.insert(0, str(HERE.parent))
    import support_base

    model = support_base.Model(next(c for c in support_base.CASES if c[0] == case))
    t = np.linspace(0, support_base.DURATION, 481)
    sol = solve_ivp(
        model.derivative,
        (0, t[-1]),
        np.r_[[0, 0, 0.18], [0, 0, 0, 1], np.zeros(13)],
        method="DOP853",
        t_eval=t,
        max_step=0.0003,
        rtol=1e-10,
        atol=1e-13,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    gap = np.array([model.loads(s)[1][3] for s in sol.y.T])
    idx = int(np.argmin(gap))
    return {
        "centres": model.base.tolist(),
        "poses": [
            [sol.y[:3, i].tolist(), Rotation.from_quat(sol.y[3:7, i]).as_matrix().tolist()]
            for i in [0, idx]
        ],
        "minimum_gap": float(gap[idx]),
    }


def poses(keys, cache):
    d = {}
    if "free-rocker" in keys:
        sys.path.insert(0, str(HERE.parent))
        from rotating_rigid_reference import integrate, PADS

        path = TARGET / "cases/F01.json"
        if path.exists():
            samples = json.loads(path.read_text(encoding="utf8"))["extra"]["physical_reference"][
                "pose_samples"
            ]
            states = [[s["com_m"], Rotation.from_quat(s["xyzw"]).as_matrix().tolist()] for s in samples[:2]]
        else:
            sol = integrate(0.0001, 1e-10)
            states = [
                [s[:3].tolist(), Rotation.from_quat(s[3:7]).as_matrix().tolist()]
                for s in sol.sol([0, 0.010]).T
            ]
        d["free-rocker"] = {"pads": [[c.tolist(), a, u.tolist()] for c, a, u, _ in PADS], "poses": states}
    if "eccentric-cam" in keys:
        d["cam"] = cam_pose(1)
    if "cam-array" in keys:
        d["cam_array"] = cam_pose(6)
    if "two-stage-reducer" in keys:
        d["reducer"] = reducer(cache)
    for name, case in [
        ("equipment-base", "nominal"),
        ("equipment-base-opposite", "opposite_side"),
        ("equipment-base-grazing", "near_threshold"),
    ]:
        if name in keys:
            d[name] = base_pose(case)
    specs = (
        json.loads((TARGET / "mechanisms.json").read_text(encoding="utf8"))
        if (TARGET / "mechanisms.json").exists()
        else []
    )
    for spec in specs:
        key = VARIANTS.get(spec["id"], spec["key"])
        if key not in keys:
            continue
        archive = TARGET / "poses" / f"{spec['id']}.npz"
        if archive.exists() and (TARGET / "cases" / f"{spec['id']}.csv").exists():
            q = np.load(archive)["reference_q"]
            force = np.loadtxt(TARGET / "cases" / f"{spec['id']}.csv", delimiter=",", skiprows=1, usecols=1)
        else:
            from planar import reference

            t = np.linspace(0, spec["duration"], 1 + round(spec["duration"] / spec["output_dt"]))
            ref = reference(spec, t, True)
            q = ref[:, 2:]
            force = ref[:, 1]
        peak = int(np.argmax(force))
        velocity = np.gradient(q, spec["output_dt"], axis=0)
        # Select a real moving pose with the direction of each active joint
        # prescribed by the experiment; the detail uses peak observed force.
        directions = {
            "tip-stop-rocker": [1],
            "opposed-rockers": [-1, 1],
            "double-stop-shuttle": [1],
            "two-shoe-beam": [1],
            "cam-rocker": [1, 1],
            "wedge-plunger": [1, 1],
            "split-jaw-press": [1, 1, 1],
        }[spec["key"]]
        if spec["id"] in ("P06", "P08"):
            directions = [-1]
        if spec["id"] == "P04":
            directions = [-1, 0]
        directions = np.array(directions)
        participating = directions != 0
        directed = velocity[:, participating] * directions[participating]
        moving = np.all(directed > 0.01 * np.max(abs(velocity[:, participating]), axis=0), axis=1)
        if spec["key"] in ("cam-rocker", "wedge-plunger", "split-jaw-press"):
            engaged = moving & (force > max(force) * 0.02)
            if np.any(engaged):
                moving = engaged
        if spec["id"] == "P04":
            moving &= abs(velocity[:, 1]) < 0.08
        valid = np.flatnonzero(moving)
        # Use the first uninterrupted passage in the indicated direction.
        if len(valid):
            splits = np.flatnonzero(np.diff(valid) > 1)
            passage = valid[: splits[0] + 1] if len(splits) else valid
            idx = int(passage[round((len(passage) - 1) * 0.73)])
        else:
            idx = 0
        record = {
            "initial": q[0].tolist(),
            "peak": q[peak].tolist(),
            "motion": q[idx].tolist(),
            "directions": (np.sign(velocity[idx]) * participating).tolist(),
            "peak_force": float(force[peak]),
            "motion_time": float(idx * spec["output_dt"]),
            "peak_time": float(peak * spec["output_dt"]),
        }
        d[key] = {"model": spec, "pose": record}
    return d
