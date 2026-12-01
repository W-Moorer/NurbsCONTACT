"""Articulated and sliding benchmark bodies, with sections through the observed pair."""

import math
import numpy as np

from render_studio import View, arc, box, rod, sphere
from render_existing import section
from render_carriers import CAPTIONS, FRAMES, carriers


def world(spec, q):
    out = []
    for f in spec["features"]:
        p = np.array(f["centre"], float)
        n = np.array(f["normal"], float)
        i = f["body"]
        if i >= 0:
            b = spec["bodies"][i]
            if b["joint"] == "hinge":
                cs, sn = math.cos(q[i]), math.sin(q[i])
                R = np.array([[cs, sn], [-sn, cs]])
                p = R @ p
                n = R @ n
            else:
                p += np.array(b["axis"]) * q[i]
            p += b["anchor"]
        out.append((f, p, n))
    return out


def xyz(p, y=0):
    return (p[0], y, p[1])


def material(f):
    return "fixed" if f["body"] < 0 else ("moving" if f["body"] == 0 else "second")


def contact_detail(spec, parts, peak_force):
    # Section plane spans the common normal and the in-plane tangent.
    ia, ib = spec["pairs"][spec["watch"]]
    fa, pa, n = parts[ia]
    fb, pb, _ = parts[ib]
    if fa["kind"] == "sphere":
        n = (pb - pa) / np.linalg.norm(pb - pa)
    elif fb["kind"] != "sphere":
        raise ValueError("expected a spherical follower")
    ra = fa["radius"]
    rb = fb["radius"]
    gap = (pb - pa) @ n - ra - rb
    if gap >= 0:
        raise ValueError(f"{spec['id']} measured pair at peak has clearance {gap}")
    if not np.isclose(-gap * spec["k"], peak_force, rtol=1e-8, atol=1e-8):
        raise ValueError(f"{spec['id']} section does not reproduce the archived peak load")
    tangent = np.array([n[1], -n[0]])

    def upper(x):
        return (-ra + np.sqrt(np.maximum(0, ra * ra - x * x))) if ra else np.zeros_like(x)

    def lower(x):
        return rb + gap - np.sqrt(np.maximum(0, rb * rb - x * x))

    lo, hi = 0.0, min(ra or rb, rb)
    for _ in range(56):
        mid = (lo + hi) / 2
        if lower(mid) < upper(mid):
            lo = mid
        else:
            hi = mid
    half = (lo + hi) / 2
    width = 4.85 * half

    def shape(name, xx, zz, mat, depth=-0.001):
        coords = np.outer(xx, tangent) + np.outer(zz, n)
        section(name, coords.tolist(), mat, depth)

    for f, r, func, away in [(fa, ra, upper, -1), (fb, rb, lower, 1)]:
        limit = min(r or width, width)
        x = np.linspace(-limit, limit, 401)
        z = func(x)
        shape(f["name"], np.r_[x, x[::-1]], np.r_[z, np.repeat(away * 2 * width, len(x))], material(f))
    x = np.linspace(-half, half, 301)
    shape("Positive normal overlap", np.r_[x, x[::-1]], np.r_[lower(x), upper(x[::-1])], "accent", -0.003)
    caption = f"The {fb['name']} loads the {fa['name']}. The section shows their normal overlap."
    if fa["name"] == "punch":
        caption = (
            "The right jaw carries the observed reaction. The section shows its overlap with the punch."
        )
    v = View(xyz(n * (gap / 2)), width, (0, -1, 0), caption)
    v.label(xyz(n * (gap / 2), -0.003), "Normal overlap", (0.76, 0.78))
    return v


MOTION = {
    "tip-stop-rocker": "The rotating arm brings its rounded tip down onto the stop.",
    "opposed-rockers": "The left and right hinges bring the two tips together.",
    "double-stop-shuttle": "The spring-centred shuttle travels toward the observed right stop.",
    "two-shoe-beam": "As the beam rocks, its right shoe seats and its left shoe lifts.",
    "cam-rocker": "The eccentric spherical cam raises the tip of the sprung follower.",
    "wedge-plunger": "A horizontal wedge stroke lifts the vertically guided plunger.",
    "split-jaw-press": "The descending punch spreads the two spring-return jaws.",
}


def planar(key, stage, prepared):
    spec = prepared[key]["model"]
    record = prepared[key]["pose"]
    key = spec["key"]
    q = record[["initial", "motion", "peak"][stage]]
    parts = world(spec, q)
    if stage == 2:
        return contact_detail(spec, parts, record["peak_force"])
    carriers(key, spec, parts)
    for f, p, n in parts:
        mat = material(f)
        if f["kind"] == "plane":
            o = box(f["name"], xyz(p - 0.01 * n), (0.36, 0.07, 0.02), mat)
            o.rotation_euler.y = math.atan2(n[0], n[1])
        else:
            r = f["radius"]
            sphere(f["name"], xyz(p), r, mat)
            b = spec["bodies"][f["body"]]
            if b["joint"] == "hinge":
                base = np.array(b["anchor"])
                edge = p - base
                length = np.linalg.norm(edge)
                if length > 1.15 * r:
                    o = box(b["name"], xyz((p + base) / 2), (length, 0.75 * r, 0.60 * r), mat, r * 0.14)
                    o.rotation_euler.y = -math.atan2(edge[1], edge[0])
                # On the eccentric sphere, mark where the pivot pierces its front.
                depth = r * 1.04 if length <= r else 0.62 * r
                rod("Hinge axis", xyz(base, -depth), xyz(base, depth), r * 0.23, "dark")
    center, overview, motion, direction = FRAMES[key]
    w = overview if stage == 0 else motion
    v = View(xyz(center), w, direction, CAPTIONS[key] if stage == 0 else MOTION[key])
    if stage == 1 and spec["id"] in ("P04", "P06", "P08"):
        v.caption = {
            "P04": "The left arm starts the collision. The right arm initially rests at its hinge.",
            "P06": "The shuttle first approaches the left stop, then rebounds toward the measured right stop.",
            "P08": "The left shoe seats first. The measured right shoe loads on the return swing.",
        }[spec["id"]]
    if stage == 0:
        first, second = spec["pairs"][spec["watch"]]
        for idx, loc in [(first, (0.22, 0.77)), (second, (0.80, 0.22))]:
            f, p, n = parts[idx]
            location = p
            if f["kind"] == "plane":
                t = np.array([n[1], -n[0]])
                location = p - 0.4 * 0.18 * t
            v.label(xyz(location, -min(f["radius"] * 0.8, 0.018)), f["name"].capitalize(), loc)
        if key == "double-stop-shuttle":
            v.label((-0.084, -0.076, 0.051), "Centring spring", (0.20, 0.31))
        if key == "split-jaw-press":
            v.label((-0.082, -0.008, 0.069), "Return spring", (0.24, 0.89))
    else:
        for i, b in enumerate(spec["bodies"]):
            d = record["directions"][i]
            if abs(d) < 1e-9:
                continue
            own = next((p for f, p, n in parts if f["body"] == i and f["kind"] == "sphere"), None)
            bpos = np.array(b["anchor"])
            sign = math.copysign(1.0, d)
            if b["joint"] == "hinge":
                radial = own - bpos
                start = math.atan2(radial[1], radial[0]) + 0.54 * sign
                r = max(np.linalg.norm(radial) * 0.66, w * 0.11)
                v.arrow(arc(xyz(bpos, -0.036), r, start, start - sign * 1.0))
            else:
                axis = np.array(b["axis"]) * sign
                origin = own if own is not None else bpos + q[i] * np.array(b["axis"])
                if key == "split-jaw-press":
                    origin += [0, 0.24 * w] if i == 0 else [0, -0.19 * w]
                elif key == "wedge-plunger":
                    origin += [-0.19 * w, -0.11 * w] if i == 0 else [0.16 * w, 0.03 * w]
                elif key == "double-stop-shuttle":
                    origin = np.array([0, origin[1] + 0.18 * w])
                v.arrow([xyz(origin - 0.060 * w * axis, -0.03), xyz(origin + 0.060 * w * axis, -0.03)])
    return v
