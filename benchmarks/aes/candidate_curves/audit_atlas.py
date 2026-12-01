"""Independently audit the 25 contact histories, source channels, units and mechanism inventory.

Run from the repository root with python benchmarks/aes/candidate_curves/audit_atlas.py.
The archived curves and metadata are sufficient for the portable checks. If present,
the original planar solver logs under build/candidate-curves are checked as well.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / "results/aes/candidate-curves"
IDS = [
    *(f"M{i:02d}" for i in range(1, 7)),
    *(f"B{i:02d}" for i in range(1, 4)),
    "F01",
    "L01",
    *(f"P{i:02d}" for i in range(1, 15)),
]
MECHANISMS = {
    "M01": "guided sphere and plane",
    "M02": "opposed guided spheres",
    "M03": "guided ball train",
    "M04": "single eccentric cam/follower",
    "M05": "six coupled cams/followers",
    "M06": "two-stage shared-shaft reducer",
    "B01": "three feet with a fourth stop",
    "B02": "three feet with a fourth stop",
    "B03": "three feet with a fourth stop",
    "F01": "freely rotating two-crown rocker",
    "L01": "unilateral spring oscillator",
}
UNITS = {
    "M03": "Right-stop force (N)",
    "M05": "End follower displacement (mm)",
    "M06": "Output contact torque (N m)",
    "F01": "Body contact moment about y (N m)",
    "L01": "Unilateral spring force (N)",
}
PLANAR = {"native": "NurbsCONTACT HHT", "mujoco": "MuJoCo matched law", "drake": "Drake point contact"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    def nonfinite(x):
        raise ValueError(f"nonfinite JSON number {x}")

    def unique(pairs):
        out = dict(pairs)
        require(len(out) == len(pairs), "duplicate JSON key")
        return out

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=nonfinite, object_pairs_hook=unique)


def difference(a, b):
    a, b = np.asarray(a), np.asarray(b)
    require(a.shape == b.shape, f"shape mismatch {a.shape} vs {b.shape}")
    require(np.isfinite(a).all() and np.isfinite(b).all(), "nonfinite comparison")
    return float(np.max(abs(a - b)))


def close(a, b, atol=1e-12, rtol=1e-12, label="quantity"):
    diff = difference(a, b)
    scale = float(np.max(abs(np.asarray(b))))
    require(diff <= atol + rtol * scale, f"{label}: difference {diff:.6g} exceeds {atol+rtol*scale:.6g}")
    return diff


def checked_grid(t, end, step):
    count = round(end / step) + 1
    require(len(t) == count, "incomplete output sample count")
    require(np.all(np.diff(t) > 0), "duplicate or decreasing physical time")
    close(t, np.arange(count) * step, 2e-11, 0, "physical time grid")


def main_stats(a, ref):
    # fsum and the standard library provide an independent route to the population RMS.
    d = a - ref
    return {
        "max_abs": float(max(abs(d))),
        "rms": math.sqrt(math.fsum(float(v) * float(v) for v in d) / len(d)),
        "sampled_max": float(max(a)),
        "sampled_min": float(min(a)),
    }


def gap_force(spec, q):
    pair = spec["pairs"][spec["watch"]]

    def world(feature):
        x, z = feature["centre"]
        i = feature["body"]
        if i < 0:
            return np.broadcast_to([x, z], (len(q), 2))
        b = spec["bodies"][i]
        if b["joint"] == "hinge":
            c, s = np.cos(q[:, i]), np.sin(q[:, i])
            v = np.column_stack((x * c + z * s, -x * s + z * c))
        else:
            v = np.asarray([x, z]) + q[:, i, None] * np.asarray(b["axis"])
        return v + np.asarray(b["anchor"])

    fa, fb = [spec["features"][i] for i in pair]
    d = world(fb) - world(fa)
    if fa["kind"] == "plane":
        require(
            fa["body"] < 0 or spec["bodies"][fa["body"]]["joint"] == "slide", "rotating plane not covered"
        )
        n = np.array(fa["normal"])
        # Signed Euclidean distance to the actual finite box in the section of motion.
        # Its top lies at the specified plane point, half width .18 m and depth .02 m.
        yz = np.column_stack((d @ np.array([-n[1], n[0]]), d @ n + 0.01))
        box = np.abs(yz) - [0.18, 0.01]
        distance = np.linalg.norm(np.maximum(box, 0), axis=1) + np.minimum(np.max(box, axis=1), 0)
        gap = distance - fb["radius"]
    else:
        gap = np.linalg.norm(d, axis=1) - fa["radius"] - fb["radius"]
    return np.maximum(-gap, 0.0) * spec["k"]


def audit_planar(folder, work, d, s, t, series):
    code = d["id"]
    info = d["extra"]
    require(s["family"] == d["family"] and info["model"] == s["key"], "mismatched planar mechanism")
    artifact = folder / "poses" / (code + ".npz")
    results = {}
    with np.load(artifact, allow_pickle=False) as poses:
        close(poses["time_s"], t, label="source pose time")
        for k, label in {"reference": d["reference_name"], **PLANAR}.items():
            q = poses[k + "_q"]
            require(q.shape == (len(t), len(s["bodies"])), "pose dimensions")
            close(
                q[0], np.array([b["q0"] for b in s["bodies"]]), atol=1e-11, label="initial mechanism pose"
            )
            results[label] = close(
                series[label], gap_force(s, q), atol=3e-6, rtol=1e-10, label=label + " force at own pose"
            )
    ref = series[d["reference_name"]]
    rr = info["reference"]
    close(rr["peak_N"], max(ref), label="reference peak")
    close(rr["peak_time_s"], t[ref.argmax()], label="reference peak time")
    close(rr["impulse_Ns"], np.trapezoid(ref, t), label="reference impulse")
    windows = int(np.count_nonzero((ref > 1e-6) & ~np.r_[False, (ref > 1e-6)[:-1]]))
    require(rr["loaded_windows"] == windows, "reference window count")
    origin = {
        label: {"scope": scope}
        for label, scope in [
            (PLANAR["native"], "native analytic feature contact and HHT"),
            (PLANAR["mujoco"], "native engine distance query, prescribed compliant force and RK4 dynamics"),
            (PLANAR["drake"], "native multibody point-contact force"),
        ]
    }
    for k, label in PLANAR.items():
        rr = info["engines"][k]
        curve = series[label]
        close(rr["fine_peak_N"], max(curve), label=label + " source peak")
        close(rr["fine_impulse_Ns"], np.trapezoid(curve, t), label=label + " source impulse")
        if k != "native":
            origin[label]["version"] = info["versions"][k]
            require(bool(origin[label]["version"]), "external solver version")
        if work is not None and work.is_dir():
            prefix = work if k == "native" else work / "external"
            cases = []
            for level in ("base", "fine"):
                archive = prefix / f"{code}-{k}-{level}.csv"
                a = np.loadtxt(archive, delimiter=",", skiprows=int(k == "native"), ndmin=2)
                close(a[:, 0], t, atol=1e-10, rtol=0, label="solver raw time")
                cases.append(a)
            fine = cases[1]
            close(fine[:, 1], curve, label="raw solver force channel")
            with np.load(artifact, allow_pickle=False) as p:
                close(fine[:, 2:], p[k + "_q"], label="solver pose channels")
            close(
                rr["refinement_max_N"], max(abs(fine[:, 1] - cases[0][:, 1])), label="raw step refinement"
            )
            origin[label]["raw_fine_sha256"] = sha(prefix / f"{code}-{k}-fine.csv")
            if k != "native":
                identity = hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()
                require(
                    (prefix / f"{code}-{k}.sha256").read_text().strip() == identity,
                    "raw solver configuration hash",
                )
    rec = [v for v in series if "recurdyn" in v.lower()]
    commercial = folder / "commercial" / (code + ".csv")
    require(bool(rec) == commercial.exists(), "commercial archive/published trace mismatch")
    if rec:
        from commercial_shuttle import plot_channels

        raw = np.genfromtxt(commercial, delimiter=",", names=True)
        manifest = read_json(commercial.with_suffix(".json"))
        field = manifest["measured"]
        shaft = "angle_rad" if field == "normal_N" else "position_m"
        channel = manifest.get("raw_force_channel")
        if channel is None:
            channel = manifest["raw_force_channels"][1]
        tree = plot_channels(commercial.with_suffix(".rplt"))
        close(tree[channel], raw[field], label="native RPLT normal force")
        close(tree["TIME"], t, 1e-11, 0, "native RPLT time")
        close(raw["time_s"], t, 1e-11, 0, "RecurDyn native time")
        close(raw[field], series[rec[0]], label="RecurDyn observed contact channel")
        close(
            raw[field],
            gap_force(s, raw[shaft][:, None]),
            2e-7,
            0,
            "RecurDyn own-pose force",
        )
        for name, expected in manifest["artifact_sha256"].items():
            require(sha(commercial.parent / name) == expected, "vendor artifact checksum " + name)
        origin[rec[0]] = {
            "scope": "native solid contact, named binary RPLT channel",
            "rplt_channel": channel,
            "version": manifest["solver"],
            "source_sha256": sha(commercial),
        }
    return {
        "engines": origin,
        "archived_pose_sha256": sha(artifact),
        "own_pose_max_force_discrepancy_N": results,
        "raw_planar_solver_files_checked": bool(work and work.is_dir()),
    }


def audit_sphere(folder, d, t, series):
    md = d["extra"]
    mass = 1 if d["id"] == "M01" else 0.5
    k = 5000.0
    omega = math.sqrt(k / mass)
    phase = (t - 0.04) * omega
    exact = np.where((phase > 0) & (phase < math.pi), 0.45 * math.sqrt(k * mass) * np.sin(phase), 0.0)
    close(exact, series[d["reference_name"]], 1e-11, 0, "closed-form impact")
    origin = {
        "MuJoCo RK4": {
            "version": md["mujoco"],
            "scope": "native constraint contact; published simulation history",
        },
        "STEP / HHT": {"scope": "native STEP/HHT", "native_program_sha256": md["native"]["sha256"]},
    }
    for key, label in [("drake", "Drake RK3"), ("recurdyn", "RecurDyn")]:
        p = folder / "cases" / (d["id"] + "-sources") / (key + ".csv")
        record = md["archived_engines"][key]
        require(sha(p) == record["source_sha256"], "individual solver-source checksum")
        a = np.genfromtxt(p, delimiter=",", names=True)
        close(a["time_s"], t, 2e-14, 0, "original engine time")
        close(a["force_N"], series[label], label="original engine normal force")
        close(a["ref_force_N"], exact, 1e-11, 0, "original reference")
        archive = read_json(
            ROOT
            / (
                "results/aes/drake-analytic-linux.json"
                if key == "drake"
                else "results/aes/recurdyn-analytic-windows.json"
            )
        )
        job = next(
            x
            for x in archive["runs"]
            if x["case"] == ("plane" if d["id"] == "M01" else "spheres")
            and abs(x["step_s"] - 0.0005) < 1e-15
        )
        close(
            main_stats(series[label], exact)["rms"],
            job["force_rms_N"],
            1e-12,
            1e-9,
            label + " archived RMS",
        )
        require(archive["version"] == record["version"], "solver version disagreement")
        origin[label] = {
            "scope": "archived native engine contact channel",
            "version": record["version"],
            "source_sha256": sha(p),
        }
    return {"engines": origin, "closed_form_peak_N": float(max(exact))}


def audit_coupled(folder, d, t, series):
    info = d["extra"]
    origin = {
        "STEP / HHT": {
            "scope": info["native_contact_channel"],
            "native_program_sha256": info["native"]["sha256"],
        },
        "MuJoCo spring": {"version": info["mujoco"], "scope": "engine geometry with supplied spring law"},
        "MuJoCo constraint": {"version": info["mujoco"], "scope": "native regularized contact constraints"},
    }
    require(
        info["mu_spring_collision_force_max_residual_N"] < 1e-6
        and info["reference_max_abs_refinement"] < 1e-4,
        "source matched-force or DOP853 refinement test",
    )
    label = "Drake point contact"
    require(label in series, "Drake point-contact history pending")
    path = folder / "cases" / (d["id"] + "-sources") / "drake.csv"
    raw = np.genfromtxt(path, delimiter=",", names=True)
    close(raw["time_s"], t, atol=2e-13, rtol=0, label="Drake time")
    close(raw["response"], series[label], label="Drake source history")
    meta = read_json(path.with_suffix(".json"))
    require(meta["max_force_law_error_N"] < 2e-8, "Drake own-pose law")
    origin[label] = {
        "scope": meta["native_contact"],
        "version": meta["version"],
        "source_sha256": sha(path),
    }
    return {"engines": origin}


def audit_oscillator(folder, work, d, t, series):
    p = math.pi
    loaded_frequency = math.sqrt(1.1)
    half_contact = p / (2 * loaded_frequency)
    period = 2 * half_contact + p
    end = 50 * period
    full_steps = math.ceil(end / 0.0025)
    checked_grid(t, end, 20 * end / full_steps)
    # Start each phase at compression onset; the published initial release is
    # one quarter-turn later with zero velocity and unit displacement.
    phase = np.remainder(t + half_contact, period)
    q = np.where(
        phase < 2 * half_contact,
        np.sin(loaded_frequency * phase),
        -loaded_frequency * np.sin(phase - 2 * half_contact),
    )
    f = 0.1 * np.maximum(0, q)
    close(f, series[d["reference_name"]], 3e-14, 0, "piecewise harmonic unilateral force")
    require(d["extra"]["cycles"] == 50 and d["extra"]["events"] == 100, "oscillator period/event metadata")
    require(any("10.1007/978-3-540-89105-5_15" in s for s in d["sources"]), "missing chapter DOI")
    events = (np.arange(50)[:, None] * period + [half_contact, half_contact + p]).ravel()

    def measured_events(time, state):
        ix = np.flatnonzero((state[:-1] > 0) != (state[1:] > 0))
        require(len(ix) == 100 and np.all(state[ix[::2]] > 0), "release-onset sequence over fifty periods")
        return time[ix] - state[ix] * (time[ix + 1] - time[ix]) / (state[ix + 1] - state[ix])

    producers = {}
    for k, label in (("mujoco", "MuJoCo RK4"), ("drake", "Drake RK2")):
        path = folder / "cases/L01-sources" / (k + ".csv")
        raw = np.genfromtxt(path, delimiter=",", names=True)
        close(raw["time_s"], t, 1e-12, 0, "external oscillator time")
        fine = 0.1 * np.maximum(raw["fine_q_m"], 0)
        coarse = 0.1 * np.maximum(raw["coarse_q_m"], 0)
        close(fine, series[label], label="one-sided spring law at original engine position")
        close(
            difference(fine, coarse),
            d["extra"]["engines"][k]["max_refinement_N"],
            label="oscillator solver refinement",
        )
        manifest = read_json(path.with_suffix(".json"))
        require(
            manifest["version"] == d["extra"]["engines"][k]["version"], "oscillator source engine version"
        )
        roots = measured_events(t, raw["fine_q_m"])
        producers[label] = {
            "scope": "native slider dynamics with supplied unilateral generalized spring",
            "version": manifest["version"],
            "source_sha256": sha(path),
            "switches_from_published_positions": len(roots),
            "sampled_switch_max_error_s": difference(roots, events),
        }
    label = "NurbsCONTACT HHT"
    require(np.count_nonzero(np.diff(series[label] > 0)) == 100, "published HHT force-switch count")
    producers[label] = {
        "scope": "native HHT integration of scalar unilateral spring",
        "switches_from_published_force": 100,
    }
    if work and work.is_dir():
        rawfile = work / "published-oscillator.csv"
        raw = np.loadtxt(rawfile, delimiter=",", skiprows=1, usecols=(0, 1, 3))
        close(raw[::20, 0], t, 3e-8, 0, "native oscillator time")
        close(raw[::20, 2], series[label], label="original native oscillator force")
        roots = measured_events(raw[:, 0], raw[:, 1])
        close(
            difference(roots, events),
            d["extra"]["max_native_event_error_s"],
            1e-11,
            0,
            "native switch timing error",
        )
        producers[label]["raw_solver_sha256"] = sha(rawfile)
    return {"engines": producers, "analytical_switch_count": len(events), "analytical_period_s": period}


def audit_reducer(d, t, series):
    x = ROOT / "results/aes/cpu-bezier/responses.npz"
    y = ROOT / "results/aes/cpu-foundation/reducer-physics/closed-loop.npz"
    with np.load(x, allow_pickle=False) as a, np.load(y, allow_pickle=False) as b:
        close(a["time_s"], t, label="recorded reducer clock")
        close(a["RecurDyn_output_torque_Nm"], b["rd_output_torque_Nm"], 0, 0, "two commercial archives")
        close(
            series[d["reference_name"]],
            b["rd_output_torque_Nm"],
            0,
            0,
            "reference is original vendor channel",
        )
        labels = ["STEP / Bézier", "STEP patches", "Mesh OBB"]
        for label, k in zip(labels, ["cad-bezier", "cad-patch", "mesh-obb"]):
            close(series[label], a[k + "_output_torque_Nm"], 0, 0, label + " original torque")
    require(d["extra"]["reference_is_experimental"] is False, "vendor baseline described as experiment")
    return {
        "engines": {
            "RecurDyn": {
                "role": "plotted reference",
                "scope": "archived vendor contact simulation",
                "commercial_source_sha256": sha(y),
            }
        },
        "all_torque_channels_source_sha256": sha(x),
    }


def audit_free(d, t, series):
    is_base = d["id"].startswith("B")
    info = d["extra"]
    r = info["physical_reference"]
    origin = {}
    require(
        len(r["events_s"]) == ({"B01": 2, "B02": 2, "B03": 6, "F01": 2}[d["id"]]), "reference event count"
    )
    require(
        (r["min_primary_N"] > 0 if is_base else r["max_primary_gap_m"] < 0), "primary support persistence"
    )
    prior = ROOT / "results/aes/contact-research"
    old = read_json(prior / ("support-base/results.json" if is_base else "rotating-events/free-rigid.json"))
    anchor = (
        old["cases"][{"B01": "nominal", "B02": "near_threshold", "B03": "opposite_side"}[d["id"]]][
            "reference"
        ]
        if is_base
        else old["reference"]
    )
    close(r["events_s"], anchor["events_s"], 1e-8, 0, "previous independent physical switch")
    key = "peak_stop_N" if is_base else "peak_secondary_N"
    close(r[key], anchor[key], 1e-4, 0, "previous independent peak force")
    value = series[d["reference_name"]]
    if is_base:
        require(info["reference_refinement"]["common_grid_max_N"] < 1e-4, "reference force refinement")
    else:
        require(info["reference_refinement"]["My_common_time_max_Nm"] < 1e-6, "reference moment refinement")
        j = r["body_angular_impulse_Nms"][1]
        require(
            j < 0 and info["runs"]["HHT endpoint"]["body_angular_impulse_Nms"][1] > 0,
            "coarse impulse-sign reversal",
        )
        close(np.trapezoid(value, t), j, 2e-7, 0, "independent signed reference impulse")
    for label, run in info["runs"].items():
        y = series[label]
        if label in ("Drake", "MuJoCo"):
            require(
                label in run["engine"] and info["software"][label] == run["engine"],
                "external engine identity",
            )
            require(run["wrench_evaluations"] > len(t), "engine stage-force records")
            coarse = (
                info["external_step_refinements"][label]
                if is_base
                else info["coarse_external_controls"][label]
            )
            ct = coarse["coarse_time_s"] if is_base else coarse["time_s"]
            cy = coarse["coarse_stop_N"] if is_base else coarse["body_My_Nm"]
            oldrow = coarse["coarse"] if is_base else coarse["summary"]
            checked_grid(np.asarray(ct), t[-1], oldrow["dt_s"])
            change = difference(np.interp(ct, t, y), cy)
            close(
                change,
                coarse["coarse_vs_fine_at_coarse_times_max_N" if is_base else "common_time_My_change_Nm"],
                1e-8,
                0,
                "external step refinement at shared times",
            )
            if is_base:
                close(max(y), run["peak_stop_N"], 2e-8, 0, "fine trajectory native-observation peak")
                close(np.trapezoid(y, t), run["stop_impulse_Ns"], 1e-10, 0, "external reaction impulse")
            else:
                close(
                    np.trapezoid(y, t),
                    run["body_angular_impulse_Nms"][1],
                    1e-11,
                    0,
                    "external pitch impulse",
                )
                close(
                    np.asarray(run["body_angular_impulse_Nms"])
                    - run["world_body_angular_momentum_change_Nms"],
                    run["impulse_minus_momentum_change_Nms"],
                    1e-12,
                    0,
                    "angular momentum cross-check",
                )
            origin[label] = {
                "scope": "native free-joint dynamics with externally supplied exact trimmed-crown spring wrench",
                "version": run["engine"],
                "integrator": run["integrator"],
                "step_s": run["dt_s"],
                "force_evaluations": run["wrench_evaluations"],
                "step_refinement_at_common_times": change,
            }
        else:
            times = run["accepted_endpoint_times_s"] if is_base else run["accepted_time_s"]
            vals = run["accepted_endpoint_stop_N"] if is_base else run["accepted_body_My_Nm"]
            require(
                len(times) == len(vals)
                and times[0] == 0
                and abs(times[-1] - t[-1]) < 1e-12
                and np.all(np.diff(times) > 0),
                "incomplete original HHT trace",
            )
            close(np.interp(t, times, vals), y, 1e-8, 0, "accepted native trace at published coordinates")
            if not is_base:
                close(
                    np.trapezoid(vals, times),
                    run["body_angular_impulse_Nms"][1],
                    1e-12,
                    0,
                    "HHT accepted signed impulse",
                )
            origin[label] = {
                "scope": "reconstructed from original accepted HHT endpoints",
                "endpoint_count": len(times),
            }
        if is_base:
            fail = [
                key
                for key, bound in info["limits"].items()
                if run["errors"][key] is not None and run["errors"][key] > bound
            ]
            if len(r["events_s"]) != len(run["events_s"]):
                fail.append("event_count")
            require(set(fail) == set(run["failed"]), "recorded error-limit decision")
    if d["id"] == "B02":
        require(
            max(series["HHT 2 ms"]) == 0 and len(info["runs"]["HHT 2 ms"]["events_s"]) == 0,
            "near-grazing missed pulse",
        )
        require(info["runs"]["CAD event"]["failed"] == ["event_time_s"], "grazing macrostep threshold")
        require(
            all(not row["failed"] for row in info["grazing_refinements"].values()),
            "grazing time refinement",
        )
    return {
        "engines": origin,
        "independent_reference_source": "prior closed-loop DOP853 archive and a fresh two-level integration",
        "duration_s": t[-1],
        "reference_switches_s": r["events_s"],
    }


def inventory(d, folder, cache):
    out = {}
    for source in d["sources"]:
        if source.startswith("https://"):
            out[source] = "external software documentation"
            continue
        stem = "results/aes/candidate-curves/"
        p = (folder / source[len(stem) :]) if source.startswith(stem) else ROOT / source
        require(p.exists(), "missing source: " + source)
        if p.is_dir():
            require(any(p.iterdir()), "empty source directory: " + source)
            out[source] = "directory"
        else:
            if p not in cache:
                cache[p] = sha(p)
            out[source] = cache[p]
    return out


def audit_case(folder, work, key, definitions, cache):
    fp = folder / "cases" / (key + ".json")
    cp = fp.with_suffix(".csv")
    d = read_json(fp)
    headers = [d["x_label"], d["reference_name"], *d["methods"]]
    require(d["id"] == key and d["kind"] == "dynamics", "case id or case kind")
    require(
        len(set(headers)) == len(headers) and len(d["methods"]) >= 2, "solver or reference column names"
    )
    require(
        all(
            isinstance(d[k], str) and d[k].strip()
            for k in ("title", "family", "configuration", "evidence", "note")
        ),
        "missing case description",
    )
    checksum = sha(cp)
    require(checksum == d["csv_sha256"], "published CSV checksum")
    with cp.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        require(next(reader) == headers, "column name/order differs from metadata")
        values = np.asarray([[float(x) for x in row] for row in reader], dtype=np.float64)
    require(
        values.shape == (d["samples"], len(headers)) and np.isfinite(values).all(),
        "CSV shape or nonfinite values",
    )
    require(set(d["metrics"]) == set(d["methods"]), "metric/solver channel mismatch")
    x = values[:, 0]
    timers = {"Time (s)": 1.0, "Time (ms)": 0.001}
    require(d["x_label"] in timers, "missing/undocumented time unit")
    t = x * timers[d["x_label"]]
    series = dict(zip(headers[1:], values[:, 1:].T, strict=True))
    ref = series[d["reference_name"]]
    dims = UNITS.get(key, "Stop normal force (N)" if key.startswith("B") else "Normal force (N)")
    require(d["y_label"] == dims, f"unit/output mismatch: {d['y_label']!r}, expected {dims!r}")
    require(max(ref) > min(ref), "constant reference channel")
    close([min(ref), max(ref)], d["reference_range"], label="reference sample range")
    stats = {}
    for label in d["methods"]:
        stats[label] = main_stats(series[label], ref)
        for k, y in stats[label].items():
            close(y, d["metrics"][label][k], 1e-13, 1e-12, label + " " + k)
    if key.startswith("P"):
        s = definitions[key]
        checked_grid(t, s["duration"], s["output_dt"])
        details = audit_planar(folder, work, d, s, t, series)
        mech = s["key"]
    elif key in ("M01", "M02"):
        checked_grid(t, 0.16, 0.0005)
        details = audit_sphere(folder, d, t, series)
        mech = MECHANISMS[key]
    elif key in ("M03", "M04", "M05"):
        checked_grid(t, 2.0, 0.001)
        details = audit_coupled(folder, d, t, series)
        mech = MECHANISMS[key]
    elif key == "M06":
        checked_grid(t, 5.0, 0.0001)
        details = audit_reducer(d, t, series)
        mech = MECHANISMS[key]
    elif key == "L01":
        details = audit_oscillator(folder, work, d, t, series)
        mech = MECHANISMS[key]
    else:
        checked_grid(t, *((0.02, 0.000025) if key == "F01" else (0.12, 0.0000625)))
        details = audit_free(d, t, series)
        mech = MECHANISMS[key]
    ext = sorted(
        {
            engine
            for name in (*d["methods"], d["reference_name"])
            for engine in ("Drake", "MuJoCo", "RecurDyn")
            if engine.lower() in name.lower()
        }
    )
    require(bool(ext), "no external engine history")
    duplicates = [
        list(pair)
        for pair in itertools.combinations(series, 2)
        if np.array_equal(series[pair[0]], series[pair[1]])
    ]
    return dict(
        case=key,
        title=d["title"],
        mechanism=mech,
        family=d["family"],
        external_engines=ext,
        reference=d["reference_name"],
        time_unit=d["x_label"],
        duration_s=float(t[-1]),
        samples=len(t),
        observable=d["y_label"],
        curve_csv_sha256=checksum,
        case_metadata_sha256=sha(fp),
        recomputed_metrics=stats,
        identical_channels=duplicates,
        sources=inventory(d, folder, cache),
        source_crosschecks=details,
    )


def run(folder, work):
    cache = {}
    rows = []
    problems = {}
    defs = read_json(folder / "mechanisms.json")
    ds = {d["id"]: d for d in defs}
    require(
        set(ds) == set(k for k in IDS if k.startswith("P")) and len(ds) == len(defs),
        "invalid planar mechanism inventory",
    )
    for code in IDS:
        try:
            rows.append(audit_case(folder, work, code, ds, cache))
        except (ValueError, KeyError, TypeError, StopIteration, FileNotFoundError, IndexError) as e:
            problems[code] = str(e)
    available = {f.stem for pat in ("*.csv", "*.json") for f in (folder / "cases").glob(pat)}
    extras = sorted(available - set(IDS))
    if extras:
        problems["unexpected_ids"] = extras
    repeats = [
        r["case"] for r in rows if sum(s["curve_csv_sha256"] == r["curve_csv_sha256"] for s in rows) > 1
    ]
    if repeats:
        problems["duplicate_complete_histories"] = repeats
    mechanism_counts = Counter(r["mechanism"] for r in rows)
    if any(v > 3 for v in mechanism_counts.values()):
        problems["mechanism_case_cap"] = dict(mechanism_counts)
    return dict(
        status="passed" if len(rows) == len(IDS) and not problems else "incomplete or failed",
        expected_case_count=len(IDS),
        verified_case_count=len(rows),
        verified_comparison_curves=sum(len(row["recomputed_metrics"]) for row in rows),
        verified_reference_curves=len(rows),
        physical_time_rows_across_cases=sum(row["samples"] for row in rows),
        unique_mechanisms=len(mechanism_counts),
        cases_per_mechanism=dict(sorted(mechanism_counts.items())),
        cases_per_editorial_family=dict(sorted(Counter(r["family"] for r in rows).items())),
        cases_by_external_engine={
            e: [r["case"] for r in rows if e in r["external_engines"]]
            for e in ("Drake", "MuJoCo", "RecurDyn")
        },
        checks="All CSV numeric cells, complete physical time grid, headers, SHA-256, independent RMS/max/range, case identity, local source inventory and engine-specific records. Documentation links identify software; recorded numeric histories provide the engine evidence.",
        problems=problems,
        cases=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    parser.add_argument(
        "--work",
        type=Path,
        default=ROOT / "build/candidate-curves",
        help="planar original run directory when available",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.folder, args.work)
    dest = args.output or args.folder / "audit.json"
    temp = dest.with_suffix(".tmp")
    temp.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temp.replace(dest)
    print(
        result["status"],
        result["verified_case_count"],
        "/",
        result["expected_case_count"],
        result["problems"],
    )
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
