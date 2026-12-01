"""Manufactured contact mechanisms. All native and external programs consume these SI definitions."""

from copy import deepcopy
import json
from pathlib import Path


def hinge(name, anchor, inertia, spring, damping, speed=0.0, angle=0.0, rest=0.0):
    return dict(
        name=name,
        joint="hinge",
        anchor=anchor,
        axis=[0.0, 0.0],
        mass=1.0,
        inertia=inertia,
        spring=spring,
        damping=damping,
        q0=angle,
        v0=speed,
        rest=rest,
        bias=0.0,
        amplitude=0.0,
        pulse_s=0.09,
    )


def slide(name, anchor, axis, mass, spring, damping, speed=0.0):
    return dict(
        name=name,
        joint="slide",
        anchor=anchor,
        axis=axis,
        mass=mass,
        inertia=0.002,
        spring=spring,
        damping=damping,
        q0=0.0,
        v0=speed,
        rest=0.0,
        bias=0.0,
        amplitude=0.0,
        pulse_s=0.09,
    )


def sphere(name, body, centre, radius):
    return dict(name=name, body=body, kind="sphere", centre=centre, radius=radius, normal=[0.0, 0.0])


def plane(name, body, centre, normal):
    return dict(name=name, body=body, kind="plane", centre=centre, radius=0.0, normal=normal)


def case(key, title, bodies, features, pairs, watch, k, duration, description):
    return dict(
        key=key,
        family=title,
        bodies=bodies,
        features=features,
        pairs=pairs,
        watch=watch,
        k=k,
        duration=duration,
        description=description,
        dt=0.000125,
        output_dt=0.0005,
    )


def designs():
    return [
        case(
            "tip-stop-rocker",
            "Hinged arm and hard stop",
            [hinge("arm", [0.0, 0.115], 0.004, 2.0, 0.045, 3.5, 0.08)],
            [plane("stop", -1, [0.105, 0.090], [0.0, 1.0]), sphere("tip", 0, [0.105, 0.0], 0.012)],
            [[0, 1]],
            0,
            24000.0,
            0.30,
            "A hinged arm strikes a fixed horizontal stop with its spherical tip.",
        ),
        case(
            "opposed-rockers",
            "Opposed hinged arms",
            [
                hinge("left arm", [-0.048, 0.14], 0.0035, 1.25, 0.021, -3.2, -0.25, -0.20),
                hinge("right arm", [0.048, 0.14], 0.0052, 1.65, 0.030, 1.5, 0.25, 0.20),
            ],
            [sphere("left tip", 0, [0.0, -0.10], 0.021), sphere("right tip", 1, [0.0, -0.10], 0.021)],
            [[0, 1]],
            0,
            21000.0,
            0.30,
            "Two independently hinged arms exchange momentum through their rounded tips.",
        ),
        case(
            "double-stop-shuttle",
            "Shuttle between two stops",
            [slide("shuttle", [0.0, 0.055], [1.0, 0.0], 0.65, 36.0, 0.21, 0.85)],
            [
                plane("left stop", -1, [-0.047, 0.055], [1.0, 0.0]),
                plane("right stop", -1, [0.047, 0.055], [-1.0, 0.0]),
                sphere("shuttle nose", 0, [0.0, 0.0], 0.020),
            ],
            [[0, 2], [1, 2]],
            1,
            17500.0,
            0.32,
            "A spring-centred carriage rebounds between fixed end stops. The measured load acts at the right stop.",
        ),
        case(
            "two-shoe-beam",
            "Pivoted beam on two shoes",
            [hinge("beam", [0.0, 0.042], 0.006, 0.72, 0.018, 2.15)],
            [
                plane("bed", -1, [0.0, 0.0], [0.0, 1.0]),
                sphere("left shoe", 0, [-0.092, -0.023], 0.012),
                sphere("right shoe", 0, [0.092, -0.023], 0.012),
            ],
            [[0, 1], [0, 2]],
            1,
            26000.0,
            0.28,
            "The central pivot fixes the beam height. Opposite shoes seat in turn on the bed; the right shoe is observed.",
        ),
        case(
            "cam-rocker",
            "Eccentric cam and pivoted follower",
            [
                hinge("rotor", [0.0, 0.09], 0.0014, 0.0, 0.0009, 23.0, 0.6),
                hinge("follower", [0.108, 0.125], 0.003, 1.8, 0.022, 0.0, 0.0, -0.035),
            ],
            [
                sphere("cam profile", 0, [0.011, 0.0], 0.037),
                sphere("follower tip", 1, [-0.102, 0.016], 0.012),
            ],
            [[0, 1]],
            0,
            19000.0,
            0.32,
            "An eccentric spherical cam drives a sprung articulated follower. Both angular motions respond to the contact torque.",
        ),
        case(
            "wedge-plunger",
            "Translating wedge and plunger",
            [
                slide("wedge", [-0.01, 0.058], [1.0, 0.0], 0.8, 380.0, 1.2, 0.32),
                slide("plunger", [0.0, 0.080], [0.0, 1.0], 0.32, 650.0, 0.55),
            ],
            [
                plane("inclined face", 0, [0.0, 0.0], [0.33035042472810605, 0.9438583563660174]),
                sphere("plunger tip", 1, [0.0, 0.0], 0.013),
            ],
            [[0, 1]],
            0,
            14500.0,
            0.28,
            "An inclined working face pushes the spherical end of a vertically guided plunger.",
        ),
        case(
            "split-jaw-press",
            "Plunger and two sliding jaws",
            [
                slide("punch", [0.0, 0.138], [0.0, -1.0], 0.84, 620.0, 1.45, 0.25),
                slide("left jaw", [-0.035, 0.097], [-1.0, 0.0], 0.42, 850.0, 0.75),
                slide("right jaw", [0.035, 0.097], [1.0, 0.0], 0.60, 1050.0, 0.83),
            ],
            [
                sphere("punch", 0, [0.0, 0.0], 0.023),
                sphere("left jaw", 1, [0.0, 0.0], 0.017),
                sphere("right jaw", 2, [0.0, 0.0], 0.017),
            ],
            [[0, 1], [0, 2], [1, 2]],
            1,
            18000.0,
            0.40,
            "A central punch drives two spring-return jaws on opposed slides. The measured load acts on the right jaw.",
        ),
    ]


def configurations():
    cases = []
    for index, design in enumerate(designs()):
        # Each pair shares its geometry; change one initial speed, direction or imposed pulse.
        names = [
            ("Moderate entry", "Fast entry"),
            ("Closing arms", "Single moving arm"),
            ("Rightward launch", "Leftward launch"),
            ("Right shoe first", "Left shoe first"),
            ("Nominal rotation", "Faster rotation"),
            ("Light actuation", "Heavy actuation"),
            ("Light stroke", "Heavy stroke"),
        ][index]
        for variant, name in enumerate(names):
            s = deepcopy(design)
            b = s["bodies"]
            if index == 0:
                b[0]["v0"] = (3.5, 5.25)[variant]
            elif index == 1:
                b[1]["v0"] = (1.5, 0.0)[variant]
            elif index == 2:
                b[0]["v0"] = (0.85, -0.85)[variant]
            elif index == 3:
                b[0]["v0"] = (2.15, -2.15)[variant]
            elif index == 4:
                b[0]["v0"] = (23.0, 33.0)[variant]
            elif index == 5:
                b[0]["amplitude"] = (15.0, 26.0)[variant]
                b[1]["bias"] = -1.8
            else:
                b[0]["amplitude"] = (24.0, 42.0)[variant]
            s.update(id=f"P{index*2+variant+1:02d}", title=name)
            cases.append(s)
    return cases


if __name__ == "__main__":
    out = Path("results/aes/candidate-curves")
    out.mkdir(parents=True, exist_ok=True)
    (out / "mechanisms.json").write_text(json.dumps(configurations(), indent=2) + "\n", encoding="utf-8")
