"""Blender primitives, cameras and projected annotations for candidate-model plates."""

import math
from dataclasses import dataclass, field
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector


COLORS = {
    "moving": (0.13, 0.42, 0.51, 1),
    "second": (0.32, 0.58, 0.58, 1),
    "fixed": (0.57, 0.62, 0.64, 1),
    "dark": (0.13, 0.20, 0.24, 1),
    "accent": (0.85, 0.33, 0.10, 1),
    "light": (0.75, 0.80, 0.79, 1),
    "inactive": (0.67, 0.73, 0.72, 1),
}
MATS = {}


def init():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "BLENDER_WORKBENCH"
    s.render.film_transparent = True
    s.render.resolution_x = 900
    s.render.resolution_y = 630
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.color_mode = "RGBA"
    s.view_settings.view_transform = "Standard"
    sh = s.display.shading
    sh.light = "STUDIO"
    sh.color_type = "MATERIAL"
    sh.studio_light = "paint.sl"
    sh.show_shadows = True
    sh.show_cavity = True
    sh.cavity_type = "WORLD"
    sh.cavity_ridge_factor = 1.05
    sh.cavity_valley_factor = 0.65
    sh.show_specular_highlight = True
    sh.show_object_outline = False
    s.display.render_aa = "16"
    MATS.clear()
    for name, col in COLORS.items():
        m = bpy.data.materials.new(name)
        m.diffuse_color = col
        m.metallic = 0.16
        m.roughness = 0.37
        MATS[name] = m


def clear():
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for pool in (bpy.data.meshes, bpy.data.curves, bpy.data.cameras):
        for data in list(pool):
            if data.users == 0:
                pool.remove(data)


def style(obj, name, mat):
    obj.name = name
    obj.data.materials.append(MATS[mat])
    return obj


def sphere(name, p, r, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=72, ring_count=48, radius=r, location=p)
    o = bpy.context.object
    for poly in o.data.polygons:
        poly.use_smooth = True
    return style(o, name, mat)


def box(name, p, dim, mat, bevel=0.0):
    sx, sy, sz = (v / 2 for v in dim)
    verts = [(x, y, z) for z in (-sz, sz) for y in (-sy, sy) for x in (-sx, sx)]
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    o = mesh(name, verts, faces, mat)
    o.location = p
    if bevel:
        mod = o.modifiers.new("Edge finish", "BEVEL")
        mod.width = bevel
        mod.segments = 3
        o.modifiers.new("Face normals", "WEIGHTED_NORMAL")
    return o


def mesh(name, verts, faces, mat, smooth=False):
    data = bpy.data.meshes.new(name)
    data.from_pydata(verts, [], faces)
    data.update()
    o = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(o)
    if smooth:
        for poly in data.polygons:
            poly.use_smooth = True
    return style(o, name, mat)


def rod(name, a, b, r, mat):
    a, b = Vector(a), Vector(b)
    axis = b - a
    bpy.ops.mesh.primitive_cylinder_add(vertices=72, radius=r, depth=axis.length, location=(a + b) / 2)
    o = bpy.context.object
    o.rotation_euler = axis.to_track_quat("Z", "Y").to_euler()
    for f in o.data.polygons:
        f.use_smooth = len(f.vertices) == 4
    return style(o, name, mat)


def prism(name, outline, width, mat):
    n = len(outline)
    vertices = [(x, y, z) for y in (-width / 2, width / 2) for x, z in outline]
    faces = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    faces += [(j, (j + 1) % n, (j + 1) % n + n, j + n) for j in range(n)]
    return mesh(name, vertices, faces, mat)


def path(name, vertices, radius, mat):
    data = bpy.data.curves.new(name, "CURVE")
    data.dimensions = "3D"
    data.resolution_u = 1
    data.bevel_depth = radius
    data.bevel_resolution = 3
    poly = data.splines.new("POLY")
    poly.points.add(len(vertices) - 1)
    for p, xyz in zip(poly.points, vertices):
        p.co = (*xyz, 1)
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    return style(obj, name, mat)


@dataclass
class View:
    center: tuple
    width: float
    direction: tuple
    caption: str
    marks: list = field(default_factory=list)
    flat: bool = False

    def label(self, point, text, at):
        """Label location is normalized in the view; point is an actual surface point."""
        self.marks.append(("label", point, text, at))

    def arrow(self, points):
        self.marks.append(("arrow", points))

    def line(self, a, b):
        self.marks.append(("interface", a, b))


def arc(center, r, start, end, plane="xz"):
    pts = []
    for i in range(22):
        phi = start + (end - start) * i / 21
        a, b = math.cos(phi) * r, math.sin(phi) * r
        delta = (a, 0, b) if plane == "xz" else (a, b, 0)
        pts.append(tuple(x + y for x, y in zip(center, delta)))
    return pts


def render(view, path):
    scene = bpy.context.scene
    scene.display.shading.show_shadows = view.direction != (0, -1, 0) and not view.flat
    scene.display.shading.light = "FLAT" if view.flat else "STUDIO"
    data = bpy.data.cameras.new("Orthographic")
    camera = bpy.data.objects.new("View", data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    target = Vector(view.center)
    camera.location = target + Vector(view.direction).normalized() * (3 * view.width)
    camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
    data.type = "ORTHO"
    data.ortho_scale = view.width
    data.clip_start = view.width * 0.0001
    data.clip_end = view.width * 50
    bpy.context.view_layer.update()

    def proj(p):
        uv = world_to_camera_view(scene, camera, Vector(p))
        return [float(uv.x), 1 - float(uv.y)]

    marks = []
    for m in view.marks:
        if m[0] == "label":
            marks.append(["label", proj(m[1]), m[2], m[3]])
        elif m[0] == "arrow":
            marks.append(["arrow", [proj(p) for p in m[1]]])
        else:
            marks.append([m[0], proj(m[1]), proj(m[2])])
    scene.render.filepath = str(Path(path).resolve())
    bpy.ops.render.render(write_still=True)
    return {"caption": view.caption, "marks": marks}
