"""Cross-engine tests of the driven train and one- and six-station cam mechanisms."""

from pathlib import Path
import json
import subprocess

import numpy as np


K = 5000.0
STEP = 0.0005
SAMPLE = 0.001
DURATION = 2.0


class Mechanism:
    def __init__(self, case):
        self.case = case
        self.train = case == "M03"
        self.count = {"M03": 12, "M04": 1, "M05": 6}[case]
        i = np.arange(self.count)
        if self.train:
            self.n = self.count
            self.q0 = np.zeros(self.n)
            self.v0 = np.zeros(self.n)
            self.mass = 0.65 + 0.035 * i
        else:
            self.n = 2 * self.count
            self.phase = 0.35 * i
            self.height = 0.115 + 0.024 * np.sin(self.phase)
            self.q0 = np.column_stack([self.phase, np.zeros(self.count)]).ravel()
            self.v0 = np.column_stack([4.0 * np.ones(self.count), 0.096 * np.cos(self.phase)]).ravel()
            self.mass = np.column_stack([np.full(self.count, 0.007), 0.48 + 0.035 * i]).ravel()

    def smooth(self, t, q, v):
        if self.train:
            f = -0.24 * v
            f[0] += 5.5 * np.sin(7.5 * t) + 2.5 * np.sin(18 * t)
            return f
        angle, y = q[::2], q[1::2]
        w, vy = v[::2], v[1::2]
        f = np.empty(self.n)
        drive = -1.8 * (angle - self.phase - 4.0 * t) - 0.1 * (w - 4.0)
        follower = -3.2 - 70 * y - 0.65 * vy
        # Newton's third law for both torsional and translational neighbor links.
        links = -0.30 * (np.diff(angle) - 0.35) - 0.016 * np.diff(w)
        drive[1:] += links
        drive[:-1] -= links
        links = -95 * np.diff(y) - 0.45 * np.diff(vy)
        follower[1:] += links
        follower[:-1] -= links
        f[::2], f[1::2] = drive, follower
        return f

    def analytic_contact(self, q):
        if self.train:
            # Surface-to-surface gaps are 10 mm at both ends and between neighbors.
            force = K * np.maximum(0.0, np.r_[0.002 - q[0], 0.002 - np.diff(q), 0.002 + q[-1]])
            return -np.diff(force), force[-1]
        angle, y = q[::2], q[1::2]
        force = K * np.maximum(0.0, 0.117 + 0.024 * np.sin(angle) - self.height - y)
        generalized = np.empty(self.n)
        generalized[::2], generalized[1::2] = -0.024 * np.cos(angle) * force, force
        return generalized, force[-1]

    def observe(self, q, f):
        return 1000 * q[-1] if self.case == "M05" else f

    def reference(self, times, tolerance):
        from scipy.integrate import solve_ivp

        def derivative(t, state):
            q, v = np.split(state, 2)
            contact, _ = self.analytic_contact(q)
            return np.r_[v, (self.smooth(t, q, v) + contact) / self.mass]

        sol = solve_ivp(
            derivative,
            (0.0, DURATION),
            np.r_[self.q0, self.v0],
            method="DOP853",
            rtol=tolerance,
            atol=tolerance * 0.01,
            max_step=0.005,
            t_eval=times,
        )
        if not sol.success or not np.array_equal(sol.t, times):
            raise RuntimeError(sol.message)
        poses = sol.y[: self.n].T
        self.validate_profile(poses)
        return np.array([self.observe(q, self.analytic_contact(q)[1]) for q in poses])

    def validate_profile(self, poses):
        if self.train:
            centers = poses + 0.120 * np.arange(self.count)
            # Non-neighbor contacts and collisions with a distant stop stay inactive.
            assert np.min(centers[:, 2:] - centers[:, :-2]) > 0.122
            assert np.min(np.diff(centers, axis=1)) > 0.110
            assert np.min(centers[:, 1] + 0.065) > 0.067
            assert np.min(1.385 - centers[:, -2]) > 0.067
        else:
            # Across the motion the cylinder support lies on the follower's finite face.
            assert np.max(abs(0.024 * np.cos(poses[:, ::2]))) < 0.172

    def xml(self, matched):
        body, pairs = [], []

        def geom(name, shape, size, pos):
            return f'<geom name="{name}" type="{shape}" size="{size}" pos="{pos}" contype="0" conaffinity="0"/>'

        def slider(name, mass, pos, axis, surface):
            return (
                f'<body pos="{pos}"><joint name="{name}" type="slide" axis="{axis}"/>'
                f'<inertial pos="0 0 0" mass="{mass}" diaginertia=".01 .01 .01"/>{surface}</body>'
            )

        def pair(a, b, minv):
            # With gap=1 m MuJoCo still computes narrow-phase contacts but leaves
            # all these contacts inactive for its constraint solver.
            gap = 1 if matched else 0
            pairs.append(
                f'<pair geom1="{a}" geom2="{b}" condim="1" margin="0" gap="{gap}" '
                f'solref="{-K*minv:.16g} 0" solimp=".9 .9 .001 .5 2"/>'
            )

        if self.train:
            body += [
                geom("left", "box", ".01 .095 .095", "-.069 0 0"),
                geom("right", "box", ".01 .095 .095", "1.389 0 0"),
            ]
            for i, mass in enumerate(self.mass):
                name = f"ball{i}"
                body.append(
                    slider(name, mass, f"{.120*i:.17g} 0 0", "1 0 0", geom(name, "sphere", ".061", "0 0 0"))
                )
                pair("left", name, 1 / mass)
                pair(name, "right", 1 / mass)
                for j in range(i):
                    pair(f"ball{j}", name, 1 / self.mass[j] + 1 / mass)
            target = ("ball11", "right")
        else:
            for i in range(self.count):
                cam, follower = f"cam{i}", f"follower{i}"
                x = 0.38 * i
                # A single sphere represents the cylinder's exact circular support in
                # the guided x-y section; the finite flat face spans the whole contact.
                disk = geom(cam, "sphere", ".117", ".024 0 0")
                body.append(
                    f'<body pos="{x} 0 0"><joint type="hinge" axis="0 0 1"/>'
                    f'<inertial pos="0 0 0" mass="1" diaginertia=".007 .007 .007"/>{disk}</body>'
                )
                plate = geom(follower, "box", ".172 .01 .050", "0 .01 0")
                mass = self.mass[2 * i + 1]
                body.append(slider(follower, mass, f"{x} {self.height[i]:.17g} 0", "0 1 0", plate))
                pair(cam, follower, 1 / mass + 0.024**2 / 0.007)
            target = (f"cam{self.count-1}", f"follower{self.count-1}")
        return (
            f'<mujoco><option gravity="0 0 0" timestep="{STEP}" integrator="RK4" solver="Newton" '
            f'tolerance="1e-12"/><worldbody>{"".join(body)}</worldbody><contact>{"".join(pairs)}</contact></mujoco>'
        ), target

    def mujoco(self, times, matched):
        import mujoco

        xml, target = self.xml(matched)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        data.qpos[:], data.qvel[:] = self.q0, self.v0
        ids = {model.geom(name).id for name in target}
        zero = np.zeros(3)
        force6 = np.zeros(6)

        def apply_loads(m, d):
            d.qfrc_applied[:] = self.smooth(d.time, d.qpos, d.qvel)
            if matched:
                for contact in d.contact:
                    load = max(0.0, -contact.dist) * K
                    if load:
                        force = contact.frame[:3] * load
                        ia, ib = m.geom_bodyid[contact.geom]
                        mujoco.mj_applyFT(m, d, -force, zero, contact.pos, ia, d.qfrc_applied)
                        mujoco.mj_applyFT(m, d, force, zero, contact.pos, ib, d.qfrc_applied)

        mujoco.set_mjcb_control(apply_loads)
        values, poses, residuals = [], [], []
        try:
            for i, t in enumerate(times):
                if i:
                    mujoco.mj_step(model, data, nstep=round(SAMPLE / STEP))
                if abs(data.time - t) > 3e-12:
                    raise RuntimeError("MuJoCo output time mismatch")
                mujoco.mj_forward(model, data)
                force = 0.0
                for j, c in enumerate(data.contact):
                    if set(c.geom) == ids:
                        if matched:
                            force += max(0.0, -c.dist) * K
                        else:
                            mujoco.mj_contactForce(model, data, j, force6)
                            force += force6[0]
                if matched and data.nefc != 0:
                    raise RuntimeError("The custom normal load overlaps a native contact constraint")
                _, analytical = self.analytic_contact(data.qpos)
                residuals.append(abs(analytical - force))
                values.append(self.observe(data.qpos, force))
                poses.append(data.qpos.copy())
        finally:
            mujoco.set_mjcb_control(None)
        self.validate_profile(np.array(poses))
        if matched and max(residuals) > 2e-9:
            raise RuntimeError(f"Collision-force law mismatch: {max(residuals)}")
        return np.array(values), max(residuals)


def coupled(out, case, exe, work, root, identity):
    import mujoco
    import scipy
    from common import write_case

    m = Mechanism(case)
    times = SAMPLE * np.arange(round(DURATION / SAMPLE) + 1)
    ref = m.reference(times, 2e-10)
    refined = m.reference(times, 1e-11)
    change = float(np.max(np.abs(refined - ref)))
    if change > 1e-4:
        raise RuntimeError(f"DOP853 refinement changed by {change}")
    scene = {"M03": "ball-train", "M04": "cam", "M05": "cam-array"}[case]
    prefix = work / scene
    subprocess.run(
        [
            str(exe),
            "run",
            scene,
            "brep",
            "24",
            str(STEP),
            str(DURATION),
            str(root / "results/hht/models"),
            str(prefix),
            "1",
        ],
        check=True,
        capture_output=True,
    )
    frames = np.genfromtxt(prefix.with_suffix(".csv"), delimiter=",", names=True)[:: round(SAMPLE / STEP)]
    np.testing.assert_allclose(frames["time"], times, rtol=0, atol=3e-14)
    poses = np.stack([frames[f"q{i}"] for i in range(m.n)], axis=1)
    np.testing.assert_allclose(poses[0], m.q0, rtol=0, atol=1e-14)
    m.validate_profile(poses)
    force = frames["solver_peak_force"] if case == "M04" else [m.analytic_contact(q)[1] for q in poses]
    measured = np.array([m.observe(q, f) for q, f in zip(poses, force, strict=True)])
    matched, matched_residual = m.mujoco(times, True)
    builtin, builtin_residual = m.mujoco(times, False)
    curves = {"STEP / HHT": measured, "MuJoCo spring": matched, "MuJoCo constraint": builtin}
    drake_csv = out / "cases" / (case + "-sources") / "drake.csv"
    drake_trace = np.genfromtxt(drake_csv, delimiter=",", names=True)
    np.testing.assert_allclose(drake_trace["time_s"], times, rtol=0, atol=2e-14)
    curves["Drake point contact"] = drake_trace["response"]
    source = [
        "benchmarks/hht/scene.cpp",
        "benchmarks/hht/contact.cpp",
        "results/hht/models",
        "benchmarks/aes/candidate_curves/legacy_coupled.py",
        "benchmarks/aes/candidate_curves/legacy_drake.py",
        "results/aes/candidate-curves/cases/" + case + "-sources/drake.csv",
    ]
    extra = {
        "duration_s": DURATION,
        "output_dt_s": SAMPLE,
        "solver_dt_s": STEP,
        "native": identity,
        "scipy": scipy.__version__,
        "mujoco": mujoco.__version__,
        "reference_max_abs_refinement": change,
        "reference_rtol": 1e-11,
        "reference_atol": 1e-13,
        "reference_max_step_s": 0.005,
        "mu_spring_collision_force_max_residual_N": matched_residual,
        "mu_native_constraint_force_max_difference_from_spring_at_own_poses_N": builtin_residual,
        "output_grid": "0 to 2 s inclusive at 1 ms. No external/native trace interpolation.",
        "native_contact_channel": (
            "Right-end spring evaluated at the native end-ball coordinate."
            if case == "M03"
            else "Single-pair native solver peak." if case == "M04" else "Native sixth follower coordinate."
        ),
    }
    title, family, quantity, config = {
        "M03": (
            "Driven ball train between end stops",
            "Guided ball train",
            "Right-stop force (N)",
            "Twelve guided balls, 55 mm nominal radius, 120 mm pitch. A two-frequency force acts on the first ball. Both ends encounter fixed stops.",
        ),
        "M04": (
            "Eccentric cam and flat follower",
            "Cam and follower",
            "Normal force (N)",
            "A 105 mm radius cam with 24 mm eccentricity turns about a compliant driven hinge. A preloaded spring and damper act on the 0.48 kg follower.",
        ),
        "M05": (
            "Six spring-coupled cam followers",
            "Cam and follower",
            "End follower displacement (mm)",
            "Six eccentric cams at 380 mm pitch with phase increments of 0.35 rad. Neighboring hinges and neighboring followers are coupled by springs and dampers.",
        ),
    }[case]
    extra["drake"] = json.loads(drake_csv.with_suffix(".json").read_text(encoding="utf-8"))
    evidence = "Fresh STEP/HHT, Drake native point contact and two MuJoCo RK4 runs. The reference integrates the analytic gap and generalized normal forces with independent adaptive DOP853."
    note = "Drake uses native point contact with a matched 5 kN/m spring. MuJoCo spring uses MuJoCo narrow-phase distances and the same spring. MuJoCo constraint uses its native regularized contact with pairwise isolated-mass calibration."
    if case != "M03":
        note += " A padded circular-section proxy reproduces the cylinder support on the finite flat face."
    return write_case(
        out,
        case,
        title,
        family,
        "dynamics",
        times,
        refined,
        curves,
        x_label="Time (s)",
        y_label=quantity,
        reference_name="Analytic gap / DOP853",
        configuration=config,
        evidence=evidence,
        note=note,
        sources=source,
        extra=extra,
    )
