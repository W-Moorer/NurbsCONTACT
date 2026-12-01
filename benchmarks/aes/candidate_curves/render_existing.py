"""Existing benchmark mechanisms. Lengths and archived positions are in SI units."""

import csv
import math
from pathlib import Path

import numpy as np

from render_studio import View, arc, box, mesh, prism, rod, sphere


ROOT = Path(__file__).resolve().parents[3]
EST = ROOT / "results/engine-comparison/nurbs"
RUNS = ROOT / "results/hht/runs"


def read(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def section(shape, coords, mat, y=-0.001):
    o = prism(shape, coords, 0.001, mat)
    o.location.y = y
    return o


def circular_cap(name, z, r, upper, mat):
    xx = np.linspace(-r, r, 181)
    dz = np.sqrt(np.maximum(0.0, r * r - xx * xx))
    zz = z - dz if upper else z + dz
    far = z + r if upper else z - r
    section(name, list(zip(xx, zz)) + [(r, far), (-r, far)], mat)


def impacts(key, stage):
    flat = key == "sphere-plane"
    # Commercial-comparison AES fixtures from benchmarks/engines/rigid.py.
    # The 12 mm skin moves the plane or is divided between two spheres.
    r = 0.055 if flat else 0.061
    fraction = 0.55 if stage == 1 else 1.0
    if flat:
        lower = 0.012
        z = 0.085 if stage == 0 else lower + r - fraction * 0.45 / math.sqrt(5000.0)
    else:
        spacing = 0.140 if stage == 0 else 2 * r - fraction * 0.45 / math.sqrt(5000.0 / 0.5)
        lower = 0.070 - spacing / 2
        z = 0.070 + spacing / 2
    interface = (lower + z - r) / 2 if flat else (lower + z) / 2
    if stage < 2:
        sphere("Moving sphere", (0, 0, z), r, "moving")
        if flat:
            box("Floor", (0, 0, 0.007), (1, 1, 0.010), "fixed")
        else:
            sphere("Receiving sphere", (0, 0, lower), r, "second")
        if stage == 0:
            view = View(
                (0, 0, 0.009 if flat else 0.070),
                1.39 if flat else 0.37,
                (0.44, -1, 0.63) if flat else (0.35, -1, 0.16),
                (
                    "A guided sphere approaches the fixed plane."
                    if flat
                    else "Both spheres translate on the same vertical axis."
                ),
            )
            if flat:
                view.label((0, 0, z + r), "Sphere", (0.76, 0.16))
            else:
                view.label((0, 0, z + r * 0.7), "Incident sphere", (0.73, 0.15))
            view.label(
                (0.29, -0.23, 0.012) if flat else (0, 0, lower - r * 0.6),
                "Fixed plane" if flat else "Receiving sphere",
                (0.19, 0.77),
            )
            return view
        view = View(
            (0, 0, 0.066 if flat else interface),
            0.240 if flat else 0.37,
            (0.19, -1, 0.12),
            (
                "The ball approaches along the plane normal."
                if flat
                else "Equal and opposite velocities bring the moving spheres together."
            ),
        )
        view.arrow([(0.073, 0, z + 0.034), (0.073, 0, z - 0.005)])
        if not flat:
            view.arrow([(-0.073, 0, lower - 0.023), (-0.073, 0, lower + 0.014)])
        return view
    circular_cap("Incident section", z, r, True, "moving")
    if flat:
        section(
            "Plane section",
            [(-0.090, lower - 0.010), (0.090, lower - 0.010), (0.090, lower), (-0.090, lower)],
            "fixed",
        )
    else:
        circular_cap("Receiver section", lower, r, False, "second")
    contact = math.sqrt(r * r - (z - lower) ** 2) if flat else math.sqrt(r * r - ((z - lower) / 2) ** 2)
    x = np.linspace(-contact, contact, 121)
    bottom = z - np.sqrt(r * r - x * x)
    top = np.full(len(x), lower) if flat else lower + np.sqrt(r * r - x * x)
    section(
        "Positive normal overlap", list(zip(x, bottom)) + list(zip(x[::-1], top[::-1])), "accent", -0.0035
    )
    view = View(
        (0, 0, interface),
        0.078 if flat else 0.081,
        (0, -1, 0),
        "The section exposes the overlap that sets the normal force.",
    )
    view.label((0, -0.004, interface), "Normal overlap", (0.73, 0.77))
    return view


def train(stage):
    trace = read(RUNS / "train-brep-finest.csv")
    i = 0 if stage == 0 else int(np.argmax(trace["q11"]))
    row = trace[i]
    x = np.array([0.120 * j + row[f"q{j}"] for j in range(12)])
    for j, p in enumerate(x):
        sphere("Driven ball" if j == 0 else "Ball", (p, 0, 0), 0.055, "moving" if j == 0 else "second")
    for j, end in enumerate([-0.065, 1.385]):
        # The HHT STEP surface is an open planar face. Extrude its visible
        # backing away from the measured gap without moving the face.
        box("Fixed stop", (end + (-0.003 if not j else 0.003), 0, 0), (0.006, 0.190, 0.190), "fixed")
    if stage < 2:
        guide_z = -math.sqrt((0.055 + 0.007) ** 2 - 0.035**2)
        for y in [-0.035, 0.035]:
            rod("Schematic linear guide", (-0.065, y, guide_z), (1.385, y, guide_z), 0.007, "dark")
        for px in [-0.042, 0.38, 0.91, 1.36]:
            box("Guide saddle", (px, 0, guide_z - 0.013), (0.042, 0.125, 0.018), "fixed", 0.002)
    if stage == 0:
        v = View(
            (0.66, 0, 0),
            1.82,
            (0.27, -1, 0.42),
            "A harmonic force drives the first slider along the ball train. The guide rails are schematic.",
        )
        v.label((x[0], 0, 0.041), "Driven ball", (0.17, 0.18))
        v.label((1.385, 0, 0.07), "Right stop", (0.85, 0.24))
    elif stage == 1:
        v = View(
            (0.66, 0, 0),
            1.78,
            (0.11, -1, 0.21),
            "Motion along the common guide loads successive neighbours.",
        )
        v.arrow([(x[0] - 0.015, -0.06, 0.087), (x[0] + 0.18, -0.06, 0.087)])
    else:
        v = View(
            (1.366, 0, 0),
            0.113,
            (0, -1, 0),
            "The last ball’s clearance from the right stop sets its reaction.",
        )
        v.label((1.385, 0, 0.035), "Stop face", (0.79, 0.22))
        a = x[-1] + 0.055
        v.line((a, -0.001, 0), (1.385, -0.001, 0))
    return v


def pivot(p, r, depth):
    x, y, z = p
    rod("Hinge location marker", (x, y - depth / 2, z), (x, y + depth / 2, z), r, "dark")


def cam(stage, array, pose):
    count = 6 if array else 1
    angles, slides = pose["cam_array" if array else "cam"][0 if stage == 0 else 1]
    tips = []
    for j, (theta, q) in enumerate(zip(angles, slides)):
        ox = 0.38 * j
        cx = ox + 0.024 * math.cos(theta)
        cz = 0.024 * math.sin(theta)
        rod("Cam", (cx, -0.030, cz), (cx, 0.030, cz), 0.105, "moving" if j % 2 == 0 else "second")
        pivot((ox, -0.031, 0), 0.007, 0.003)
        low = 0.115 + 0.024 * math.sin(0.35 * j) + q
        # Show the back of the open STEP follower behind its active face.
        box("Follower", (ox, 0, low + 0.003), (0.344, 0.10, 0.006), "fixed")
        if stage < 2:
            from render_carriers import stand, journal

            stand(ox, 0.052, -0.137, 0, 0.039, 0.029)
            journal(ox, 0, 0.052, 0.018)
            box("Station bed", (ox, 0.022, -0.142), (0.343, 0.159, 0.015), "fixed", 0.002)
            stand(ox - 0.147, 0.070, -0.135, 0.203, 0.021, 0.023)
            box("Guide arm", (ox - 0.059, 0.067, 0.205), (0.197, 0.024, 0.017), "fixed", 0.0016)
            box("Guide bracket", (ox + 0.034, 0.032, 0.205), (0.024, 0.080, 0.017), "fixed", 0.0016)
            rod(
                "Follower shank",
                (ox + 0.034, 0, low + 0.004),
                (ox + 0.034, 0, low + 0.130),
                0.009,
                "second",
            )
            rod("Fixed guide bush", (ox + 0.034, 0, 0.191), (ox + 0.034, 0, 0.218), 0.017, "fixed")
        tips.append((cx, cz + 0.105, low))
    j = count - 1
    ox = 0.38 * j
    cx, top, bottom = tips[j]
    if stage == 0:
        v = View(
            (0.38 * (count - 1) / 2, 0, 0.047),
            2.64 if array else 0.68,
            (0.23, -1, 0.31),
            (
                "Neighbouring cam and follower stations share spring couplings. Supports and guides are schematic."
                if array
                else "The eccentric cam lifts a guided flat follower. The bearing support and guide are schematic."
            ),
        )
        v.label((ox, -0.032, 0), "Hinge", (0.88, 0.72) if array else (0.26, 0.78))
        if array:
            v.label((ox, 0, bottom), "Last follower", (0.82, 0.22))
            # Generalized spring/damper couplings are drawn as dashed
            # annotations between adjacent hinge/slider coordinates.
            v.marks.insert(0, ("construction", (0.38, -0.033, 0), (0.76, -0.033, 0)))
            v.marks.insert(0, ("construction", (0.76, -0.051, tips[2][2]), (1.14, -0.051, tips[3][2])))
            v.label((0.57, -0.033, 0), "Coupled hinges", (0.27, 0.75))
            v.label((0.95, -0.051, (tips[2][2] + tips[3][2]) / 2), "Coupled followers", (0.41, 0.21))
        else:
            v.label((-0.10, 0, bottom), "Flat follower", (0.72, 0.17))
    elif stage == 1:
        v = View(
            (0.38 * (count - 1) / 2, 0, 0.049),
            2.52 if array else 0.63,
            (0.13, -1, 0.18),
            (
                "The phase-shifted cams produce different follower displacements."
                if array
                else "Rotation raises and lowers the guided follower."
            ),
        )
        for j0 in [0, 5] if array else [0]:
            v.arrow(arc((0.38 * j0, -0.042, 0), 0.065, -2.7, -1.1))
            v.arrow(
                [
                    (0.38 * j0 + 0.134, -0.052, tips[j0][2] - 0.024),
                    (0.38 * j0 + 0.134, -0.052, tips[j0][2] + 0.024),
                ]
            )
    else:
        v = View(
            (cx, 0, (top + bottom) / 2),
            0.14,
            (0.03, -1, 0.01),
            (
                "The final cam–follower clearance drives the measured follower."
                if array
                else "Normal clearance above the crown determines the contact load."
            ),
        )
        v.line((cx, -0.030, top), (cx, -0.030, bottom))
        v.label((cx + 0.031, 0, bottom), "Follower face", (0.74, 0.14))
    return v


def reducer(stage, prepared):
    parts = prepared["reducer"]
    for j, p in enumerate(parts):
        with np.load(p["mesh"]) as a:
            o = mesh(
                f"Gear {j}",
                a["points"].tolist(),
                a["triangles"].tolist(),
                ["moving", "fixed", "second", "moving"][j],
            )
        o.location = (p["x"], 0, p["z"])
        o.rotation_euler.z = p["angles"][0 if stage == 0 else 1]
    if stage < 2:
        # The four radial fits follow the bores in the published STEP solids.
        # A stepped intermediate shaft seats its two unequal bores.
        centers = [parts[0]["x"], parts[1]["x"], parts[3]["x"]]
        box("Open bearing frame", (0.100, 0, -0.043), (0.305, 0.103, 0.012), "fixed", 0.003)
        for x, r, top in zip(centers, [0.0096, 0.0192, 0.02277865], [0.043, 0.019, 0.080]):
            box("Bearing support", (x, 0, -0.032), (r * 2.9, r * 2.85, 0.013), "fixed", 0.002)
            rod("Bearing collar", (x, 0, -0.031), (x, 0, -0.017), r * 1.13, "second")
            rod("Gear shaft", (x, 0, -0.038), (x, 0, top), r * 0.997, "dark")
        rod(
            "Intermediate shaft upper journal",
            (centers[1], 0, 0.017),
            (centers[1], 0, 0.077),
            0.01136,
            "dark",
        )
    if stage == 0:
        v = View(
            (0.113, 0, 0.013),
            0.398,
            (0.49, -1, 0.87),
            "The intermediate shaft carries both a wheel and a pinion. Shafts and bearing supports are schematic.",
        )
        v.label((0.09, 0, 0.076), "Intermediate shaft", (0.55, 0.15))
        v.label((0.197, 0.04, 0.049), "Output gear", (0.82, 0.77))
    elif stage == 1:
        v = View(
            (0.120, 0, 0.019),
            0.35,
            (0.12, -0.36, 1.3),
            "The intermediate shaft transmits rotation to the helical output pair.",
        )
        for x, z, r, sig in [(0, 0.016, 0.023, 1), (0.09, 0.059, 0.027, -1), (0.197, 0.059, 0.051, 1)]:
            v.arrow(arc((x, 0, z), r, 1.1, 1.1 + sig * 1.35, "xy"))
    else:
        v = View(
            (0.1256, 0, 0.041),
            0.035,
            (0.34, -1.00, 1.15),
            "The engaged helical flanks transmit the output-shaft torque.",
        )
    return v


def equipment(stage, key, prepared):
    name = prepared[key]
    c = np.array(name["centres"])
    pos, r = name["poses"][0 if stage == 0 else 1]
    rot = np.array(r)
    pos = np.array(pos)
    floor = 0.0

    def transform(p):
        return pos + np.asarray(p) @ rot.T

    stop = transform(c[3])
    side = 1 if c[3, 0] > 0 else -1
    if stage < 2:
        # Bearing faces occupy the material footprint; the envelope is
        # connected to each crown by a thin vertical skirt for visibility.
        from mathutils import Matrix

        o = box("Equipment body envelope", (0, 0, 0), (0.64, 0.48, 0.30), "moving", 0.004)
        o.rotation_euler = Matrix(r).to_euler()
        o.location = pos
        for i, base in enumerate(c):
            ring = np.array(
                [[-0.006, -0.006], [0.006, -0.006], [0.006, 0.003], [0.003, 0.006], [-0.006, 0.006]]
            )
            verts = [transform(base + [0, 0, 0])]
            n = 18
            for j in range(1, n + 1):
                for u, v in ring * j / n:
                    verts.append(transform(base + [u, v, 30 * (u * u + v * v)]))
            faces = [(0, 1 + (k + 1) % 5, 1 + k) for k in range(5)]
            for j in range(1, n):
                for k in range(5):
                    ka = 1 + (j - 1) * 5 + k
                    kb = 1 + (j - 1) * 5 + (k + 1) % 5
                    faces.append((ka, kb, kb + 5, ka + 5))
            top0 = len(verts)
            for u, v in ring:
                verts.append(transform([base[0] + u, base[1] + v, -0.15]))
            for k in range(5):
                faces.append((top0 - 5 + k, top0 - 5 + (k + 1) % 5, top0 + (k + 1) % 5, top0 + k))
            mesh(
                "Auxiliary stop" if i == 3 else "Preloaded crown",
                verts,
                faces,
                "accent" if i == 3 else "dark",
            )
        if stage == 0:
            box("Support plane", (0, 0, -0.003), (1, 0.8, 0.006), "fixed")
            v = View(
                (0, 0, 0.10),
                1.43,
                (side * 1.0, 0.95, 0.63),
                "Three preloaded feet support the rigid body over a fixed plane.",
            )
            v.label(tuple(transform([0, 0, 0.15])), "Rigid body", (0.29, 0.20))
            v.label((0.37 * side, 0.24, 0), "Ground", (0.79, 0.70))
        else:
            v = View(
                (0, 0, 0.095),
                1.13,
                (side * 0.51, 1.00, -0.76),
                (
                    "Ground removed to show the primary feet and right-side auxiliary stop during rocking."
                    if side > 0
                    else "Ground removed to show how rocking engages the relocated stop on the left."
                ),
            )
            v.label(tuple(stop), "Auxiliary stop", (0.80, 0.21))
            v.label(tuple(transform(c[0])), "Primary foot", (0.20, 0.82))
            pitch = np.sign(rot[0, 2] - rot[2, 0])
            start = -1.75 + pitch * 0.65
            v.arrow(arc((-0.28, 0.25, 0.15), 0.07, start, start - pitch * 1.3))
        return v
    if key == "equipment-base-grazing":
        # Look along the pad normal at its peak lower-than-ground footprint.
        # The rigid transform makes height a quadratic with circular contours
        # in material coordinates. Zoom the lens without changing aspect.
        from render_free import trim_disk

        uv = np.array([[-0.006, -0.006], [0.006, -0.006], [0.006, 0.003], [0.003, 0.006], [-0.006, 0.006]])

        def point(p):
            return transform(c[3] + np.r_[p, 30 * (p @ p)])

        station = -rot[2, :2] / (60 * rot[2, 2])
        g = point(station)[2]
        if g >= 0:
            raise ValueError("near-threshold stop should engage")
        radius = np.sqrt(-g / (30 * rot[2, 2]))
        active = trim_disk(station, radius, uv)
        # Material-coordinate plan view. At fine scale the whole footprint
        # occupies only a few pixels, so display the same polygon in a
        # separate magnification alongside the complete trim.
        left = np.array([-0.0046, 0.0])
        right = np.array([0.0048, 0.0])
        section("Full material footprint", (0.52 * uv + left).tolist(), "moving")
        section("Small loaded footprint", (0.52 * active + left).tolist(), "accent", -0.003)
        s = 0.00170 / radius
        section(
            "Magnified chart",
            [(0.0015, -0.0031), (0.0081, -0.0031), (0.0081, 0.0031), (0.0015, 0.0031)],
            "moving",
        )
        section("Magnified loaded footprint", ((active - station) * s + right).tolist(), "accent", -0.003)
        v = View(
            (0, 0, 0),
            0.0195,
            (0, -1, 0),
            "The whole auxiliary crown and an enlargement show its small below-plane footprint at peak stop load.",
        )
        v.flat = True
        v.label(
            (left[0] + 0.52 * station[0], -0.003, left[1] + 0.52 * station[1]), "Whole crown", (0.24, 0.81)
        )
        v.label((right[0], -0.003, right[1]), "Magnified footprint", (0.76, 0.19))
        return v
    normal = rot[2]
    v0 = float(np.clip(-normal[1] / (60 * normal[2]), -0.006, 0.006))
    u = np.linspace(-0.005, 0.005, 251)
    pts = transform(c[3] + np.column_stack([u, np.full(len(u), v0), 30 * (u * u + v0 * v0)]))
    x = pts[:, 0]
    z = pts[:, 2]
    minidx = np.argmin(z)
    cx = x[minidx]
    gap = z[minidx]
    # This is an independently framed physical section through the minimum,
    # plotted as Blender meshes in the common world frame at natural aspect.
    section("Crowned surface", list(zip(x, z)) + [(x[-1], 0.006), (x[0], 0.006)], "moving")
    section(
        "Floor section",
        [(cx - 0.009, -0.006), (cx + 0.009, -0.006), (cx + 0.009, 0), (cx - 0.009, 0)],
        "fixed",
    )
    active = z < 0
    if active.any():
        overlap = list(zip(x[active], z[active])) + list(
            zip(x[active][::-1], np.zeros(np.count_nonzero(active)))
        )
        section("Loaded crown area", overlap, "accent", -0.003)
    w = 2.75 * np.sqrt(-gap / 30) if gap < 0 else 0.0025
    v = View(
        (cx, 0, gap * 0.5),
        w,
        (0, -1, 0),
        (
            "The auxiliary crown compresses against the plane during rocking."
            if gap <= 0
            else "At its closest approach the opposite-side crown retains clearance."
        ),
    )
    if gap > 0:
        v.line((cx, 0, 0), (cx, 0, gap))
    v.label((cx, -0.003, gap * 0.55), "Crown overlap" if gap <= 0 else "Remaining gap", (0.76, 0.74))
    return v
