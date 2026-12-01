"""Schematic mechanical hardware for the prescribed planar joints and material sites."""

import numpy as np

from render_studio import box, path, prism, rod


def spring(name, left, right, y, z, radius=0.006, turns=7):
    t = np.linspace(0, 1, 36 * turns + 1)
    phase = 2 * np.pi * turns * t
    x = left + (right - left) * (0.05 + 0.90 * t)
    points = [(left, y, z), *zip(x, y + radius * np.sin(phase), z + radius * np.cos(phase)), (right, y, z)]
    path(name, points, radius * 0.19, "dark")


def stand(x, y, bottom, top, width, depth):
    box(
        "Fixed bearing pedestal",
        (x, y, (top + bottom) / 2),
        (width, depth, top - bottom),
        "fixed",
        width * 0.06,
    )
    box("Pedestal foot", (x, y, bottom), (width * 1.55, depth * 1.6, width * 0.27), "fixed", width * 0.04)


def journal(x, z, y, radius):
    rod("Fixed bearing housing", (x, y - 0.008, z), (x, y + 0.008, z), radius, "fixed")
    rod("Pivot shaft", (x, -radius * 0.88, z), (x, y + 0.010, z), 0.49 * radius, "dark")


def slide(x0, x1, y, z, r):
    rod("Linear guide", (x0, y, z), (x1, y, z), r, "dark")


def horizontal_carriage(name, x, y, z, width, depth, height):
    box(name, (x, y, z), (width, depth, height), "second", min(height, width) * 0.10)


def hinge_carrier(key, spec, parts):
    bodies = spec["bodies"]
    if key == "opposed-rockers":
        # The two suspended arms share a fixed overhead member but retain
        # independent revolute joints and the original body coordinates.
        for x in [-0.082, 0.082]:
            stand(x, 0.035, 0.012, 0.169, 0.010, 0.015)
        box("Footplate", (0, 0.032, 0.010), (0.196, 0.072, 0.009), "fixed", 0.0015)
        box("Overhead bearing bridge", (0, 0.035, 0.170), (0.177, 0.016, 0.012), "fixed", 0.0015)
        for b in bodies:
            x, z = b["anchor"]
            stand(x, 0.035, z, 0.169, 0.014, 0.015)
            journal(x, z, 0.035, 0.009)
    else:
        if key == "cam-rocker":
            box("Open cam base", (0.052, 0.027, 0.040), (0.174, 0.102, 0.010), "fixed", 0.002)
            floor = 0.045
            y = 0.045
        elif key == "two-shoe-beam":
            floor = -0.009
            y = 0.020
        else:
            floor = 0.071
            y = 0.026
        for b in bodies:
            x, z = b["anchor"]
            stand(x, y, floor, z, 0.014, 0.017)
            journal(x, z, y, 0.009)
        if key == "cam-rocker":
            p = np.asarray(parts[1][1])
            anchor = np.array(bodies[1]["anchor"])
            angle = np.arctan2(p[1] - anchor[1], p[0] - anchor[0])
            phase = np.linspace(angle, angle + 6 * np.pi, 121)
            helix = list(
                zip(
                    anchor[0] + 0.007 * np.cos(phase),
                    np.linspace(-0.015, -0.007, len(phase)),
                    anchor[1] + 0.007 * np.sin(phase),
                )
            )
            tip = anchor + 0.022 * (p - anchor) / np.linalg.norm(p - anchor)
            path(
                "Follower torsion spring",
                [(tip[0], -0.006, tip[1]), *helix, (anchor[0] + 0.004, 0.014, anchor[1] - 0.015)],
                0.0008,
                "dark",
            )


def shuttle(parts):
    x, z = parts[2][1]
    # The guide and the spring sit in front of the two tall plane backings.
    # Only the prescribed spherical nose enters the space between stop faces.
    y = -0.061
    box("Stop bed", (-0.019, 0, -0.130), (0.249, 0.168, 0.012), "fixed", 0.002)
    for end in [-0.125, 0.086]:
        stand(end, y, -0.124, 0.025, 0.013, 0.034)
    box("Transverse guide beam", (-0.019, y, 0.022), (0.230, 0.044, 0.008), "fixed", 0.0012)
    for gy in [y - 0.012, y + 0.012]:
        slide(-0.130, 0.093, gy, 0.033, 0.0022)
    horizontal_carriage("Moving shuttle carrier", x, y, 0.040, 0.029, 0.039, 0.012)
    rod("Ball stud", (x, y, z), (x, 0, z), 0.0051, "moving")
    box("Shuttle nose holder", (x, y, z - 0.004), (0.016, 0.018, 0.025), "moving", 0.0014)
    box("Centring spring anchor", (-0.127, y - 0.015, 0.046), (0.008, 0.018, 0.031), "fixed", 0.001)
    spring("Centring spring", -0.123, x - 0.008, y - 0.015, 0.051, 0.0073)


def wedge(parts):
    p = parts[0][1]
    n = parts[0][2]
    t = np.array([n[1], -n[0]])
    left, right = p - 0.18 * t - 0.019 * n, p + 0.18 * t - 0.019 * n
    bottom = min(left[1], right[1]) - 0.015
    outline = [(left[0], bottom), (right[0], bottom), tuple(right), tuple(left)]
    prism("Wedge carriage", outline, 0.060, "moving")
    for y in [-0.023, 0.023]:
        slide(-0.260, 0.255, y, bottom - 0.004, 0.0035)
    box("Wedge bed", (0, 0.006, bottom - 0.013), (0.530, 0.079, 0.012), "fixed", 0.002)
    x, z = parts[1][1]
    rod("Plunger stem", (x, 0, z + 0.005), (x, 0, z + 0.095), 0.007, "second")
    rod("Fixed plunger guide", (x, 0, 0.130), (x, 0, 0.153), 0.014, "fixed")
    stand(-0.205, 0.054, bottom - 0.006, 0.143, 0.013, 0.019)
    box("Guide bridge", (-0.103, 0.052, 0.143), (0.218, 0.020, 0.014), "fixed", 0.0015)
    box("Guide bridge arm", (x, 0.026, 0.143), (0.018, 0.052, 0.013), "fixed", 0.0013)


def jaws(parts):
    punch = parts[0][1]
    box("Press bed", (0, 0.009, 0.041), (0.252, 0.083, 0.014), "fixed", 0.003)
    for side in [-1, 1]:
        stand(side * 0.114, 0.034, 0.046, 0.214, 0.014, 0.020)
    box("Press crosshead", (0, 0.034, 0.216), (0.243, 0.023, 0.014), "fixed", 0.002)
    box("Ram guide support", (0, 0.018, 0.214), (0.025, 0.044, 0.018), "fixed", 0.002)
    rod("Ram guide barrel", (0, 0, 0.198), (0, 0, 0.228), 0.014, "fixed")
    rod(
        "Moving punch ram", (punch[0], 0, punch[1] + 0.011), (punch[0], 0, punch[1] + 0.12), 0.008, "moving"
    )
    for y in [-0.013, 0.014]:
        slide(-0.113, 0.113, y, 0.056, 0.0032)
    for i in [1, 2]:
        x, z = parts[i][1]
        side = -1 if i == 1 else 1
        horizontal_carriage("Jaw carriage", x, 0, 0.063, 0.032, 0.045, 0.017)
        box("Jaw seat", (x, 0.002, 0.079), (0.019, 0.027, 0.024), "second", 0.002)
        rod("Rounded jaw holder", (x, 0.002, 0.080), (x, 0, z), 0.0092, "second")
        box("Spring anchor", (side * 0.109, -0.005, 0.064), (0.008, 0.046, 0.030), "fixed", 0.0012)
        ends = sorted([side * 0.105, x + side * 0.015])
        spring("Jaw return spring", *ends, -0.008, 0.069, 0.0054, 6)


FRAMES = {
    "tip-stop-rocker": ((0.090, 0.101), 0.465, 0.215, (0.36, -1, 0.34)),
    "opposed-rockers": ((0, 0.092), 0.294, 0.238, (0.36, -1, 0.25)),
    "double-stop-shuttle": ((-0.010, 0.053), 0.700, 0.33, (0.55, -1, 0.36)),
    "two-shoe-beam": ((0, 0.023), 0.462, 0.31, (0.43, -1, 0.25)),
    "cam-rocker": ((0.050, 0.100), 0.272, 0.220, (0.29, -1, 0.27)),
    "wedge-plunger": ((-0.005, 0.062), 0.63, 0.34, (0.41, -1, 0.30)),
    "split-jaw-press": ((0, 0.139), 0.398, 0.29, (0.39, -1, 0.20)),
}

CAPTIONS = {
    "tip-stop-rocker": "A bearing pedestal locates the hinged arm above its stop. Supports are schematic.",
    "opposed-rockers": "Independent shafts suspend both arms from the bearing bridge. Supports are schematic.",
    "double-stop-shuttle": "The spherical nose runs between fixed stops on a spring-centred carriage. Guides are schematic.",
    "two-shoe-beam": "The bearing pedestal holds the beam above two rounded shoes. Supports are schematic.",
    "cam-rocker": "The eccentric cam drives a pivoted follower with a torsion spring. Bearing supports are schematic.",
    "wedge-plunger": "The sliding wedge lifts a guided plunger through its rounded tip. Supports and guides are schematic.",
    "split-jaw-press": "A guided ram presses on two spring-return jaws. The frame and guides are schematic.",
}


def carriers(key, spec, parts):
    if key == "double-stop-shuttle":
        shuttle(parts)
    elif key == "wedge-plunger":
        wedge(parts)
    elif key == "split-jaw-press":
        jaws(parts)
    else:
        hinge_carrier(key, spec, parts)
