"""Render authored CAD instances, the joint subassembly, and a pin/bore cutaway with Blender."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_site import require_site

if __name__ == "__main__":
    require_site("render")
import json
import subprocess
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
BUILD=ROOT/"build/robot-comparison/moveo";OUT=ROOT/"results/aes/robot-comparison/moveo"


def draw():
    require_site("render")
    import bpy
    from mathutils import Matrix
    sys.path.insert(0,str(ROOT/"benchmarks/aes/candidate_curves"))
    from render_studio import init,clear,View,render,mesh,rod,MATS
    init();bpy.context.scene.render.resolution_x=1100;bpy.context.scene.render.resolution_y=850
    rec=json.loads((BUILD/"assembly.json").read_text());geo=json.loads((OUT/"geometry.json").read_text(encoding="utf8"))
    metadata=[];cache={}
    for idx,section in enumerate(["robot","wrist","section"]):
        clear();cache={}
        if section=="section":
            # The front 120 degrees of each ring are removed. Show the outer
            # housing envelope and the measured inner cylindrical land plus chamfers.
            for x in [-.0365,.0365]:
                th=np.linspace(-.52,3.66,140)
                profile=[(-.0035,.011),(.0035,.011),(.0035,.0045),(.003,.004),(-.003,.004),(-.0035,.0045)]
                pts=[(x+z,r*np.cos(t),r*np.sin(t)) for z,r in profile for t in th]
                n=len(th);tri=[]
                for j in range(len(profile)):
                    k=(j+1)%len(profile)
                    for l in range(n-1):tri.append((j*n+l,k*n+l,k*n+l+1,j*n+l+1))
                tri.extend([tuple(j*n for j in range(len(profile))),tuple(j*n+n-1 for j in reversed(range(len(profile))))])
                mesh("Sectioned bearing envelope",pts,tri,"second")
            th=np.linspace(0,2*np.pi,160,endpoint=False)
            profile=[(-.040,.00345),(-.0395,.00395),(.0395,.00395),(.040,.00345)]
            pts=[(x,r*np.cos(t),r*np.sin(t)) for x,r in profile for t in th];n=len(th)
            faces=[(j*n+l,(j+1)*n+l,(j+1)*n+(l+1)%n,j*n+(l+1)%n) for j in range(3) for l in range(n)]
            faces.extend([tuple(range(n)),tuple(reversed(range(3*n,4*n)))])
            mesh("Test pin",pts,faces,"accent")
            v=View((0,0,0),.105,(.53,-1,.48),"The two 608ZZ envelopes are cut away to expose the 80 mm pin and the separated inner-ring lands.")
            v.label((0,-.0035,.001),"Clearance pin",(.51,.78))
            v.label((.0365,.002,.004),"Inner-ring land",(.72,.23))
        else:
            entries=rec[section]
            if section=="wrist":
                basis=np.array(geo["basis_columns_in_author"]);origin=np.array(geo["origin_author_m"])
                orientation=np.array([[0,0,1],[0,-1,0],[1,0,0]])@basis.T
            else:
                board=next(a for a in entries if "base fusta" in a["name"].lower())
                m=np.array(board["matrix"]);v=np.load(BUILD/"author-meshes"/(Path(board["name"]).stem+".npz"))["v"]@m[:3,:3].T+m[:3,3]
                origin=v.mean(axis=0);w,e=np.linalg.eigh(np.cov(v.T));up=e[:,0]
                gripper=next(a for a in entries if a["name"]=="Gripper Left B.SLDPRT")
                if np.dot(up,np.array(gripper["matrix"])[:3,3]-origin)<0:up=-up
                across=e[:,-1];orientation=np.array([across,np.cross(up,across),up])
            bounds=[];special={}
            for info in entries:
                name=Path(info["name"]).stem;chain=info["path"];M=np.array(info["matrix"])
                q=np.eye(4);q[:3,:3]=orientation@M[:3,:3];q[:3,3]=orientation@(M[:3,3]-origin)
                xp=BUILD/"author-meshes"/(name+".npz")
                moving=("Gripper B Assembly" in chain or "/4M2#" in chain or "/2#" in chain and (section=="wrist" or "/4M#" in chain))
                mat="moving" if moving else "fixed"
                if name=="Barra llisa 8mm x 80mm":mat="accent"
                elif "Bearing" in name:mat="second"
                elif name.startswith(("Nema","M3","M4","M5","Servo Futaba")):mat="dark"
                elif name=="Base fusta":mat="light"
                slot=(name,mat)
                if slot not in cache:
                    with np.load(xp) as a:verts=a["v"];f=a["f"]
                    o=mesh(name,verts.tolist(),f.tolist(),mat)
                    lo,hi=verts.min(0),verts.max(0)
                    corners=np.array([[x,y,z] for x in [lo[0],hi[0]] for y in [lo[1],hi[1]] for z in [lo[2],hi[2]]])
                    cache[slot]=(o.data,corners)
                else:
                    model,corners=cache[slot];o=bpy.data.objects.new(name,model);bpy.context.scene.collection.objects.link(o)
                o.matrix_world=Matrix(q.tolist());corners=cache[slot][1];bounds.extend(corners@q[:3,:3].T+q[:3,3])
                if name=="Barra llisa 8mm x 80mm":special["pin"]=q[:3,3]+q[:3,:3]@np.array([0,.04,0])
            bounds=np.array(bounds);lo=bounds.min(axis=0);hi=bounds.max(axis=0);ctr=(hi+lo)/2
            if section=="robot":
                v=View(ctr,max(hi-lo)*1.62,(.68,-1,.47),
                     "The original BCN3D assembly locates the selected wrist between the forearm and gripper.")
                v.label(special["pin"],"Joint 4",(.74,.24))
            else:
                v=View(ctr,max(hi-lo)*1.57,(.84,-1,.39),
                      "The wrist fork supports both bearing outer rings. The moving gripper and pin form one test body.")
                v.label(special["pin"],"Pin axis",(.25,.78))
        metadata.append(render(v,BUILD/f"model-{idx}.png"))
    (BUILD/"render-meta.json").write_text(json.dumps(metadata))


def compose():
    from PIL import Image,ImageDraw,ImageFont
    meta=json.loads((BUILD/"render-meta.json").read_text());w,h=750,580
    im=Image.new("RGB",(3*w+100,820),"white");d=ImageDraw.Draw(im)
    def font(size,b=False):
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if b else "DejaVuSans.ttf",size)
    d.text((30,15),"BCN3D Moveo wrist under load reversal",font=font(39,True),fill="#263c44")
    for j,(head,p) in enumerate(zip(["Original robot assembly","Wrist and tool","Bearing cutaway"],meta)):
        left=28+j*(w+18);top=108;d.text((left,69),head,font=font(24,True),fill="#263c44")
        a=Image.open(BUILD/f"model-{j}.png").convert("RGBA").resize((w,h),Image.Resampling.LANCZOS)
        im.paste(a,(left,top),a)
        for typ,pt,text,pos in p["marks"]:
            aa=(left+pt[0]*w,top+pt[1]*h);bb=(left+pos[0]*w,top+pos[1]*h)
            d.line([aa,bb],fill="#46636a",width=2);d.text(bb,text,font=font(20),fill="#23363e",anchor="mm",stroke_width=3,stroke_fill="white")
        import textwrap
        d.multiline_text((left,706),"\n".join(textwrap.wrap(p["caption"],54)),font=font(23),fill="#45595f",spacing=5)
    im.save(OUT/"mechanism.png",dpi=(250,250))


if __name__=="__main__":
    if "--blender-worker" in sys.argv:draw()
    else:
        exe="blender"
        subprocess.run([str(exe),"--background","--threads","2","--factory-startup","--python-exit-code","1","--python",str(Path(__file__).resolve()),"--","--blender-worker"],check=True)
        compose()
