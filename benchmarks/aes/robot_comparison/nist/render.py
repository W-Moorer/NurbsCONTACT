"""Scientific render of the official board and the same peg pose, using Blender's Python."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import require_site

require_site("render")
import argparse,math,sys,zipfile,tempfile
import bpy
from mathutils import Vector,Quaternion
import numpy as np
p=argparse.ArgumentParser();p.add_argument("archive",type=Path);p.add_argument("geo",type=Path);p.add_argument("trace",type=Path);p.add_argument("out",type=Path)
a=p.parse_args(sys.argv[sys.argv.index("--")+1:]);a.out.mkdir(exist_ok=True,parents=True)
trace=np.genfromtxt(a.trace,delimiter=",",names=True);i=int(np.argmax(trace["axial_reaction_N"]))
q=Quaternion([trace[x][i] for x in ["qw","qx","qy","qz"]]);org=Vector([trace[x][i] for x in ["wrist_x_m","wrist_y_m","wrist_z_m"]])
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene;scene.render.engine="CYCLES";scene.cycles.samples=20;scene.cycles.use_denoising=True;scene.render.threads_mode="FIXED";scene.render.threads=2
scene.world=bpy.data.worlds.new("Neutral daylight");scene.world.use_nodes=True;scene.world.node_tree.nodes["Background"].inputs[0].default_value=(.70,.76,.83,1);scene.world.node_tree.nodes["Background"].inputs[1].default_value=.55
def mat(n,col,metal=0.,rough=.36):
    m=bpy.data.materials.new(n);m.diffuse_color=(*col,1);m.use_nodes=True;b=m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value=(*col,1);b.inputs["Metallic"].default_value=metal;b.inputs["Roughness"].default_value=rough;return m
al=mat("Brushed plate",(.52,.62,.68),.40);edge=mat("Cut edges",(.25,.35,.39),.5);gold=mat("Peg",(.93,.50,.12),.65);jaws=mat("Wrist body",(.10,.17,.23),.6);lime=mat("Wrist jaw pads",(.16,.32,.37),.28)
def assign(o,m):o.data.materials.append(m);return o
def box(n,ctr,size,m):
    bpy.ops.mesh.primitive_cube_add(size=1,location=ctr);o=bpy.context.object;o.name=n;o.dimensions=size;bpy.ops.object.transform_apply(location=False,rotation=False,scale=True);return assign(o,m)
def pegmesh(path,n,material):
    verts=[];faces=[]
    for line in path.read_text().splitlines():
        b=line.split()
        if b and b[0]=="v":verts.append(tuple(map(float,b[1:4])))
        if b and b[0]=="f":faces.append(tuple(int(x.split('/')[0])-1 for x in b[1:4]))
    me=bpy.data.meshes.new(n);me.from_pydata(verts,[],faces);me.update();o=bpy.data.objects.new(n,me);scene.collection.objects.link(o);return assign(o,material)
def place(o,c=None):
    o.location=org+q@(Vector(c) if c is not None else Vector((0,0,0)));o.rotation_mode="QUATERNION";o.rotation_quaternion=q;return o
with tempfile.TemporaryDirectory() as td:
    f=Path(td)/"board.stl"
    with zipfile.ZipFile(a.archive) as z:f.write_bytes(z.read("GMC_Laser_Plate_Virtual.STL"))
    bpy.ops.wm.stl_import(filepath=str(f),global_scale=.001)
full=bpy.context.selected_objects[0];full.name="Official NIST ATB1 plate"
import json
geo=json.loads((a.geo.parent/"geometry.json").read_text());cx,cy=np.asarray(geo["hole_center_board_xy_mm"])*.001;h=geo["board_dimensions_mm"][2]/1000
full.location=(-cx,-cy,-h);assign(full,al)
peg=place(pegmesh(a.geo/"peg.obj","KET4",gold))
hand=[place(box("Compliant wrist housing",(0,0,0),(.040,.032,.018),jaws),(0,0,.011))]
for s in (-1,1):
    hand.append(place(box("Gripper finger",(0,0,0),(.007,.010,.021),jaws),(s*.006,0,-.007)))
    hand.append(place(box("Jaw insert",(0,0,0),(.001,.007,.010),lime),(s*.0025,0,-.009)))
ground=box("Bench",(0,0,-.038),(.55,.55,.020),mat("Bench",(.67,.70,.73),.0,.6))
bolts=[]
for x,y in ((.017,.017),(.367,.017),(.017,.367),(.367,.367)):
    bpy.ops.mesh.primitive_cylinder_add(vertices=32,radius=.007,depth=.021,location=(x-cx,y-cy,-h-.0105))
    bolts.append(assign(bpy.context.object,jaws))
def camera(center,direction,scale):
    target=Vector(center);bpy.ops.object.camera_add();cam=bpy.context.object
    cam.location=target+Vector(direction).normalized()*scale*2.5
    cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.type='ORTHO';cam.data.ortho_scale=scale;cam.data.clip_start=.0001;scene.camera=cam
def light(pos,power,size):
    bpy.ops.object.light_add(type='AREA',location=pos);l=bpy.context.object;l.data.energy=power;l.data.shape='DISK';l.data.size=size;l.rotation_euler=(-l.location).to_track_quat('-Z','Y').to_euler()
light((-.30,-.28,.45),12,.32);light((.24,.16,.40),8,.27)
def render(name):
    scene.render.resolution_x=1100;scene.render.resolution_y=800;scene.render.resolution_percentage=100
    scene.render.filepath=str((a.out/name).resolve());bpy.ops.render.render(write_still=True)
camera((0,0,0),(.30,-.45,.45),.54);render("assembly.png")
for o in [full,ground,*bolts,*hand]:o.hide_render=True
# Remove the near wall from the view to reveal the real hole, intact far wall and actual tilted chamfer.
for j in (0,1,3):pegmesh(a.geo/f"wall{j}.obj",f"Local board wall {j}",edge if j!=3 else al)
camera((0,0,-.003),(.007,-.021,.006),.021);render("section.png")
(a.out/"render-pose.json").write_text(json.dumps({"source_time_s":float(trace["time_s"][i]),"source_trace":a.trace.name,
    "whole_assembly":"Official complete board, CAD peg and illustrative gripping hardware.",
    "section":"Three local board pieces; the camera-facing fourth wall is hidden for visibility."},indent=2))
