"""Blender assembly and exposed contact detail for the equivalent cam test fixture."""

import json
import math
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "aes/robot_comparison"))
from execution_site import require_site

require_site("render")
out = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
out.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 12
scene.cycles.use_denoising = True
scene.render.threads_mode = "FIXED"
scene.render.threads = 2
scene.world = bpy.data.worlds.new("Studio")
scene.world.use_nodes = True
scene.world.node_tree.nodes["Background"].inputs[0].default_value = (
    0.82,
    0.87,
    0.94,
    1,
)
scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.8


def material(name, rgb, metal):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    s = m.node_tree.nodes.get("Principled BSDF")
    s.inputs["Base Color"].default_value = (*rgb, 1)
    s.inputs["Metallic"].default_value = metal
    s.inputs["Roughness"].default_value = 0.34
    return m


cam = material("Cam", (0.085, 0.32, 0.48), 0.70)
plate = material("Follower", (0.84, 0.42, 0.12), 0.62)
frame = material("Fixture", (0.28, 0.33, 0.38), 0.62)
silver = material("Steel", (0.65, 0.70, 0.75), 0.78)


def finish(name, mat):
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(mat)
    return obj


def block(name, loc, size, mat):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    obj = finish(name, mat)
    obj.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return obj


def cylinder(name, loc, radius, length, mat, transverse=False):
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=72,
        radius=radius,
        depth=length,
        location=loc,
        rotation=(math.pi / 2 if transverse else 0, 0, 0),
    )
    return finish(name, mat)


def wire(name, points, rad, mat):
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = rad
    curve.bevel_resolution = 4
    spline = curve.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for vertex, pt in zip(spline.points, points):
        vertex.co = (*pt, 1)
    obj = bpy.data.objects.new(name, curve)
    scene.collection.objects.link(obj)
    curve.materials.append(mat)
    return obj


# Millimetres, mid lift. At this orientation the sphere centre is offset along x.
bpy.ops.mesh.primitive_uv_sphere_add(
    segments=128, ring_count=64, radius=20, location=(-2, 0, 0)
)
sphere = finish("Working sphere", cam)
for poly in sphere.data.polygons:
    poly.use_smooth = True
moving = block("Plate", (0, 0, 25), (100, 100, 10), plate)
shaft = cylinder("Drive shaft", (0, 0, 0), 3.3, 99, silver, True)
guides = []
for x in (-43, 43):
    guides.append(cylinder("Guide post", (x, 36, 16), 1.6, 92, silver))
support = block("Spring support", (0, 30, 63), (90, 18, 4), frame)
anchor = block("Spring seat", (0, 5.5, 63), (20, 31, 4), frame)
for y in (-40, 40):
    guides.append(block("Shaft bearing support", (0, y, -12), (15, 8, 24), frame))
base = block("Base", (0, 0, -27), (101, 99, 5), frame)
angle = [i * 2 * math.pi * 6 / 480 for i in range(481)]
spring = wire(
    "Preload spring",
    [
        (7 * math.cos(a), 7 * math.sin(a), 31 + 29 * i / 480)
        for i, a in enumerate(angle)
    ],
    1.05,
    silver,
)


def light(pos, energy, size):
    bpy.ops.object.light_add(type="AREA", location=pos)
    lamp = bpy.context.object
    lamp.data.energy = energy
    lamp.data.shape = "DISK"
    lamp.data.size = size
    lamp.rotation_euler = (
        (Vector((0, 0, 12)) - lamp.location).to_track_quat("-Z", "Y").to_euler()
    )


light((55, -120, 180), 220000, 110)
light((-105, -40, 65), 125000, 85)
bpy.ops.object.camera_add()
camera = bpy.context.object
scene.camera = camera
camera.data.type = "ORTHO"
camera.data.clip_end = 1000
scene.render.resolution_x = 880
scene.render.resolution_y = 760
scene.render.resolution_percentage = 100
marks = {}


def render(name, focus, offset, scale, targets):
    camera.location = Vector(focus) + Vector(offset)
    camera.rotation_euler = (-Vector(offset)).to_track_quat("-Z", "Y").to_euler()
    camera.data.ortho_scale = scale
    bpy.context.view_layer.update()
    scene.render.filepath = str(out / (name + ".png"))
    bpy.ops.render.render(write_still=True)
    marks[name] = {}
    for key, point in targets.items():
        xy = world_to_camera_view(scene, camera, Vector(point))
        marks[name][key] = [xy.x, xy.y]


render(
    "assembly",
    (0, 0, 16),
    (110, -210, 58),
    161,
    {
        "Spring": (7, 0, 46),
        "Follower": (-32, -49, 23),
        "Cam": (-8, -13, -3),
        "Driven shaft": (0, -48, 0),
    },
)
for obj in [moving, shaft, *guides, support, anchor, base, spring]:
    obj.hide_render = True
# Display the far half of the plate from its true contact plane; the cam is intact.
block("Sectioned plate", (0, 25, 25), (100, 50, 10), plate)
render(
    "detail",
    (-1, 0, 9),
    (0, -125, 2),
    54,
    {"Contact": (-2, 0, 20), "Sphere center": (-2, 0, 0), "Shaft axis": (0, 0, 0)},
)
(out / "labels.json").write_text(json.dumps(marks))
