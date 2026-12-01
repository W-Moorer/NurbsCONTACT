"""Place both physical crowns and their schematic rigid carrier in the six-DOF pose."""

import numpy as np
from render_studio import View, box, mesh, path


def patch(name, polygon, position, mat):
    """Triangulate the convex trim as a fan of barycentrically refined triangles."""
    verts = []
    faces = []
    origin = np.mean(polygon, axis=0)
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        indices = {}
        for i in range(19):
            for j in range(19 - i):
                uv = origin + (a - origin) * i / 18 + (b - origin) * j / 18
                indices[i, j] = len(verts)
                verts.append(position(uv))
        for i in range(18):
            for j in range(18 - i):
                faces.append((indices[i, j], indices[i + 1, j], indices[i, j + 1]))
                if i + j < 17:
                    faces.append((indices[i + 1, j], indices[i + 1, j + 1], indices[i, j + 1]))
    return mesh(name, verts, faces, mat, True)


def trim_disk(center, radius, poly):
    theta = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    active = center + radius * np.column_stack([np.cos(theta), np.sin(theta)])
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        edge = b - a

        def signed(p):
            return edge[0] * (p[1] - a[1]) - edge[1] * (p[0] - a[0])

        pts = []
        for u, v in zip(active, np.roll(active, -1, axis=0)):
            f0, f1 = signed(u), signed(v)
            if f0 >= 0:
                pts.append(u)
            if (f0 < 0) != (f1 < 0):
                pts.append(u + (v - u) * (f0 / (f0 - f1)))
        active = np.array(pts)
        if not len(active):
            break
    return active


def free_rocker(stage, prepared):
    data = prepared["free-rocker"]
    p, R = data["poses"][0 if stage == 0 else 1]
    p = np.array(p)
    R = np.array(R)
    centers = []
    for i, (c, a, uv) in enumerate(data["pads"]):
        c = np.array(c)
        poly = np.array(uv)

        def position(u):
            return p + R @ (c + np.r_[u, a * (u @ u)])

        centers.append(position(np.zeros(2)))
        if stage < 2 or i == 1:
            patch("Secondary trim" if i else "Primary trim", poly, position, "second" if i else "moving")
        if stage < 2:
            outline = [
                position(u + t * (v - u))
                for u, v in zip(poly, np.roll(poly, -1, axis=0))
                for t in np.arange(12) / 12
            ]
            path("Trim outline", outline + [outline[0]], 0.00012, "dark")
            # A skirt climbs from the exact trim perimeter to the carrier.
            # The original curved surface remains the only working face.
            rim = list(outline)
            land = [
                p + R @ (c + np.r_[u + t * (v - u), -0.041 - c[2]])
                for u, v in zip(poly, np.roll(poly, -1, axis=0))
                for t in np.arange(12) / 12
            ]
            n = len(rim)
            mesh(
                "Pad mounting shoe",
                rim + land,
                [(j, (j + 1) % n, n + (j + 1) % n, n + j) for j in range(n)],
                "second" if i else "moving",
            )
        if stage < 2 or i == 0:
            continue
        station = -R[2, :2] / (2 * a * R[2, 2])
        height = position(station)[2]
        active = trim_disk(station, np.sqrt(-height / (a * R[2, 2])), poly)
        # The coloured material is viewed from underneath; the epsilon is
        # solely a drawing offset to separate it from the coincident base.
        patch("Material below the ground", active, lambda u: position(u) - R[:, 2] * 0.000003, "accent")
        low = position(station)
        v = View(
            position(poly.mean(axis=0)),
            0.0158,
            tuple(R @ np.array([0.10, -0.22, -1.0])),
            "The cutaway shows the material below the plane. The lowest point sets the secondary force.",
        )
        v.flat = True
        v.label(low, "Lowest point", (0.25, 0.82))
        v.label(position((poly[2] + poly[3]) / 2), "Trim edge", (0.78, 0.21))
        return v
    # A schematic one-piece rocker connects the prescribed contact shoes.
    # All of its points use the same full rigid pose as the physical pads.
    profile = [
        (-0.012, -0.044),
        (0.043, -0.044),
        (0.043, -0.035),
        (0.026, -0.031),
        (0.012, -0.010),
        (0.012, 0.006),
        (-0.012, 0.006),
        (-0.012, -0.010),
        (0.001, -0.031),
        (-0.012, -0.033),
    ]
    n = len(profile)
    verts = [p + R @ np.array([x, y, z]) for y in [-0.008, 0.008] for x, z in profile]
    faces = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    faces += [(j, (j + 1) % n, (j + 1) % n + n, j + n) for j in range(n)]
    carrier = mesh("Schematic rigid rocker housing", verts, faces, "moving")
    bevel = carrier.modifiers.new("Housing edges", "BEVEL")
    bevel.width = 0.0008
    bevel.segments = 3
    carrier.modifiers.new("Housing normals", "WEIGHTED_NORMAL")
    ground_edge = min(q[1] for q in centers) - 0.011
    box("Common ground", (0.035, ground_edge + 0.023, -0.0010), (0.091, 0.046, 0.002), "fixed", 0.0005)
    v = View(
        (0.030, -0.005, 0.026),
        0.124 if stage == 0 else 0.115,
        (0.46, -1, 0.24) if stage == 0 else (0.42, -1, 0.12),
        (
            "A schematic rigid housing connects both crowned pads. The assembly moves freely above the common plane."
            if stage == 0
            else "The free body rolls as it advances. The secondary pad joins the loaded primary pad."
        ),
    )
    if stage == 0:
        v.label(tuple(p + R @ np.array([0.003, -0.008, -0.020])), "Rocker housing", (0.74, 0.14))
        v.label(tuple(centers[0]), "Primary pad", (0.19, 0.79))
        v.label(tuple(centers[1]), "Secondary pad", (0.80, 0.77))
    else:
        th = np.linspace(-0.9, 0.7, 26)
        v.arrow([tuple(p + np.array([0.016, 0.014 * np.cos(t), 0.014 * np.sin(t)])) for t in th])
        v.label(tuple(centers[1]), "Secondary contact", (0.75, 0.82))
    return v
