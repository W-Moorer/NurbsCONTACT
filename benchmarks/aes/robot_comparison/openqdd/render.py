"""Blender Python overview and cutaway of the actual placed OpenQDD STEP instances."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import require_site

require_site("render")

import json
from mathutils import Vector,Matrix
import bpy


ROOT=Path(__file__).resolve().parents[4]
work=ROOT/"build/robot-comparison/openqdd"
out=ROOT/"results/aes/robot-comparison/openqdd"
out.mkdir(exist_ok=True,parents=True)
parts=json.loads((work/"assembly.json").read_text())["parts"]
bpy.ops.object.select_all(action="SELECT");bpy.ops.object.delete(use_global=False)
mat={}
for key,color in {"housing":(.24,.34,.41),"carrier":(.35,.62,.61),"sun":(.92,.50,.13),"planet":(.22,.48,.72),
                  "ring":(.55,.59,.62),"fastener":(.27,.29,.30),"motor":(.38,.43,.44),"circuit":(.15,.42,.29)}.items():
    m=bpy.data.materials.new(key);m.diffuse_color=(*color,1.);mat[key]=m
objs=[]
for p in parts:
    n=p["name"].lower()
    key=("sun" if "sun_gear" in n else "planet" if "planet_gear" in n else "ring" if "gearbox(64" in n else
         "carrier" if "carrier" in n else "fastener" if any(s in n for s in ("screw","standoff","insert","nut","bearing")) else
         "motor" if any(s in n for s in ("stator","rotar","magnet")) else "circuit" if "odrive" in n and "cover" not in n else "housing")
    bpy.ops.wm.ply_import(filepath=str(work/"parts"/(p["id"]+".ply")))
    obj=bpy.context.selected_objects[0];obj.name=p["id"]+" "+p["name"]
    obj.data.materials.append(mat[key]);objs.append((obj,key,p))
scene=bpy.context.scene
scene.render.engine="BLENDER_WORKBENCH"
shade=scene.display.shading;shade.light="STUDIO";shade.color_type="MATERIAL";shade.show_shadows=True
shade.show_cavity=True;shade.cavity_type="WORLD";shade.cavity_ridge_factor=1.1;shade.cavity_valley_factor=1.4
shade.background_type="VIEWPORT";shade.background_color=(.94,.95,.95);shade.show_specular_highlight=True
scene.display.render_aa="16";scene.render.film_transparent=True;scene.render.image_settings.color_mode="RGBA"
scene.view_settings.view_transform="Standard";scene.view_settings.look="None";scene.view_settings.exposure=.8
cam=bpy.data.cameras.new("Orthographic camera");obj=bpy.data.objects.new("Camera",cam)
scene.collection.objects.link(obj);scene.camera=obj;cam.type="ORTHO";cam.clip_end=2000
scene.render.resolution_x=1200;scene.render.resolution_y=900;scene.render.resolution_percentage=100

def take(filename,target,direction,width):
    focus=Vector(target);obj.location=focus+Vector(direction).normalized()*330
    obj.rotation_euler=(focus-obj.location).to_track_quat("-Z","Y").to_euler()
    cam.ortho_scale=width;scene.render.filepath=str(out/filename)
    bpy.ops.render.render(write_still=True)


take("assembly.png",(0,14,0),(1.,1.7,1.),187)
phases=json.loads((work/"registration.json").read_text())["phase_rad"]
indices=["part009","part004","part010","part011","part012"]
for ob,key,p in objs:
    ob.hide_render=key not in ("sun","planet","ring")
    if p["id"] in indices:
        idx=indices.index(p["id"])
        center=p["cylinders"][0][2] if idx>=2 else [0.,53.5,0.]
        c=Vector((center[0],53.5,center[2]));ob.matrix_world=Matrix.Translation(c)@Matrix.Rotation(phases[idx],4,"Y")@Matrix.Translation(-c)
take("gearset.png",(0,54,0),(.24,1.9,.5),167)
take("tooth-detail.png",(-4.2,54,7.7),(.48,1.18,.25),46)
