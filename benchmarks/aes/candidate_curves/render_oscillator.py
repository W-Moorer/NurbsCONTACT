"""Mechanical realization of Junca and Rousselet's scalar unilateral oscillator."""

import numpy as np
from render_studio import View, box, path


def coil(name, x0, x1, z, mat):
    # The spring ends sit against the two support faces; its free length
    # exceeds the complete positive excursion of the published motion.
    radius = 0.165
    tail = 0.10
    phase = np.linspace(0, 2 * np.pi * 7, 421)
    x = np.linspace(x0 + tail, x1 - tail, len(phase))
    vertices = [(x0, 0, z), (x0 + tail * 0.5, 0, z)]
    vertices.extend(zip(x, radius * np.sin(phase), z + radius * np.cos(phase)))
    vertices.extend([(x1 - tail * 0.5, 0, z), (x1, 0, z)])
    path(name, vertices, 0.032, mat)


def oscillator(stage):
    # q=a>0 at release, q=-sqrt(1.1) at the negative turning point.
    # The middle frame is on that leftward branch after the spring opens.
    q = [1.0, -np.sqrt(1.1 / 2), 1.0][stage]
    half = 0.43
    z = 0.49
    box("Frictionless guide", (0, 0, 0.085), (6.8, 0.78, 0.17), "fixed", 0.025)
    for side in [-1, 1]:
        box("Spring anchor", (side * 3.26, 0, 0.47), (0.20, 0.66, 0.75), "fixed", 0.025)
    box("Guided slider", (q, 0, 0.50), (2 * half, 0.66, 0.66), "moving", 0.028)
    coil("Two-sided centring spring", -3.16, q - half, z, "dark")
    end = half + max(0.0, q)
    coil("Unilateral spring", end, 3.16, z, "accent")
    # A light end cap is part of the free spring, so that release leaves
    # a visible gap instead of a stretched spring tracking the slider.
    box("Unilateral spring cap", (end + 0.025, 0, z), (0.05, 0.38, 0.40), "accent", 0.012)
    if stage == 0:
        v = View(
            (0, 0, 0.42),
            8.2,
            (0.26, -1, 0.34),
            "Schematic realization of the published scalar oscillator. The slider starts with the right spring compressed.",
        )
        v.label((-1.6, 0, z + 0.15), "Centring spring", (0.22, 0.74))
        v.label((2.2, 0, z + 0.15), "Unilateral spring", (0.77, 0.22))
    elif stage == 1:
        v = View(
            (0, 0, 0.42),
            7.75,
            (0.12, -1, 0.22),
            "The slider travels left. Once it leaves the free spring end, only the centring spring acts.",
        )
        v.arrow([(q + 0.37, 0, 1.05), (q - 0.53, 0, 1.05)])
        v.label(((q + half + end) / 2, -0.24, z), "Open gap", (0.62, 0.75))
    else:
        v = View(
            (1.99, 0, 0.49),
            3.29,
            (0.06, -1, 0.19),
            "At the positive turning point the slider face bears against the spring cap at maximum compression.",
        )
        v.label((end, -0.19, z + 0.10), "Contact face", (0.33, 0.20))
        v.label((2.51, -0.10, z + 0.11), "Compressed spring", (0.77, 0.72))
    return v
