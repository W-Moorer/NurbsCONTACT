"""Quasi-static support on linear and six-node triangles of the same eccentric cam."""

import argparse
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from ciulli_cam import R, E, K, KC, REST, mesh, require_site


def edge(p, q, m):
    # p + b*u + a*u^2 interpolates both vertices and the true spherical midpoint.
    a = 2 * (p + q - 2 * m)
    b = q - p - a
    u = np.divide(-b, 2 * a, out=np.zeros_like(b), where=a < 0)
    u = np.clip(u, 0, 1)
    return np.maximum.reduce([p, q, p + u * (b + a * u)])


def quadratic_max(h):
    p, q, r, m, n, o = h.T
    d = 2 * (p + q - 2 * m)
    f = 2 * (p + r - 2 * o)
    b = q - p - d
    c = r - p - f
    e = 4 * (n - p - 0.5 * (b + c) - 0.25 * (d + f))
    det = 4 * d * f - e**2
    interior = (d < 0) & (det > 0)
    s = np.divide(e * c - 2 * f * b, det, out=np.zeros_like(b), where=interior)
    t = np.divide(e * b - 2 * d * c, det, out=np.zeros_like(c), where=interior)
    interior &= (s >= 0) & (t >= 0) & (s + t <= 1)
    inside = np.where(
        interior, p + b * s + c * t + d * s * s + e * s * t + f * t * t, -np.inf
    )
    return np.maximum.reduce(
        [edge(p, q, m), edge(q, r, n), edge(r, p, o), inside]
    ).max()


def run(w, n):
    mesh(w, n)
    vertices = np.loadtxt(w / "cam.obj", comments="f", usecols=(1, 2, 3))
    triangles = vertices[ConvexHull(vertices).simplices]
    mid = triangles + np.roll(triangles, -1, axis=1)
    nodes = np.concatenate(
        (triangles, R * mid / np.linalg.norm(mid, axis=2, keepdims=True)), axis=1
    )
    rows = []
    for angle in np.arange(-180, 181, dtype=float):
        theta = np.radians(angle + 180.0)
        normal = np.array([-np.sin(theta), 0.0, np.cos(theta)])
        h = nodes @ normal
        heights = np.array([R, h[:, :3].max(), quadratic_max(h)]) - E * np.cos(theta)
        forces = (heights - REST) * (K * KC / (K + KC))
        rows.append([angle, *heights, *forces])
    a = np.array(rows)
    if (
        np.max(abs(a[:, 1] - a[:, 3])) >= np.max(abs(a[:, 1] - a[:, 2]))
        or np.min(a[:, 6] - a[:, 5]) < -1e-8
    ):
        raise ValueError("Quadratic support check failed")
    np.savetxt(
        w / f"quadratic-{n}.csv",
        a,
        delimiter=",",
        comments="",
        header="angle_deg,exact_m,linear_m,quadratic_m,exact_N,linear_N,quadratic_N",
    )


if __name__ == "__main__":
    require_site("reference")
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    for n in [32, 64]:
        run(a.work, n)
