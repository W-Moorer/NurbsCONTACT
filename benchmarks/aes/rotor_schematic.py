"""Draw the rotating-pad mechanism and its closed-loop footprint sequence."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Polygon, Rectangle
import numpy as np


ROOT=Path(__file__).resolve().parents[2]
INK="#25353a"
PAD="#65868c"
PLANE="#e2ebeb"
TRIM="#43666b"
CONTACT="#ad4d28"


def project(x,y,z):
    """Oblique projection in millimetres with vertical z."""
    x,y,z=np.broadcast_arrays(x,y,z)
    return np.stack(np.broadcast_arrays(y+.48*x, z-.36*x+.16*y),axis=-1)


def world(u,v,theta,pad,curvature,height):
    y,r=pad
    z=-r+curvature*(u*u+v*v)
    c,s=np.cos(theta),np.sin(theta)
    return c*u+s*z,y+v,height-s*u+c*z


def footprint(theta,pad,curvature,height,trim):
    """Projected positive-depth disk, clipped by the actual plane edge."""
    yc,r=pad
    c,s=np.cos(theta),np.sin(theta)
    u0=np.tan(theta)/(2*curvature)
    D=r*c-height+s*s/(4*curvature*c)
    centre=world(u0,0.,theta,pad,curvature,height)[0]
    if D<=0:
        return centre,None
    radius=np.sqrt(D/(curvature*c))
    h=(trim-yc)/radius
    if h<=-1:
        return centre,None
    a=np.arcsin(min(h,1.0))
    # Start and end on the trim line, traversing the occupied lower arc.
    t=np.linspace(np.pi-a,2*np.pi+a,181)
    u,v=u0+radius*np.cos(t),radius*np.sin(t)
    x,y,_=world(u,v,theta,pad,curvature,height)
    return centre,np.column_stack([x,y])


def mechanical_view(ax,g):
    plane_x,plane_y=np.array(g["fixed_plane_x"])*1000,np.array(g["fixed_plane_y"])*1000
    x0,x1=plane_x
    y0,y1=plane_y
    outline=project([x0,x1,x1,x0],[y0,y0,y1,y1],0)
    ax.add_patch(Polygon(outline,facecolor=PLANE,edgecolor=TRIM,lw=.8))
    trim_edge=project([x0,x1],y1,0)
    ax.plot(*trim_edge.T,color=TRIM,lw=1.8)

    mm_pads=np.array(g["pad_y_radius_pairs"])*1000
    H=g["rotor_pivot"][2]*1000
    for yc,r in mm_pads:
        attach=project(0,yc,H)
        bottom=project(0,yc,H-r)
        ax.plot([attach[0],bottom[0]],[attach[1],bottom[1]],color="#90a3a4",lw=.65,
                ls=(0,(3,2.4)),zorder=2)
        ax.plot(*attach,marker="o",ms=2.6,color=TRIM,zorder=3)
    axis=project(0,[y0-1,52],H)
    ax.annotate("",xy=axis[1],xytext=axis[0],arrowprops={"arrowstyle":"-|>","lw":1.3,"color":INK})
    ax.text(*project(0,-37,H+11),"Rotor pivot axis,  y",ha="left",fontsize=7.2,color=INK)
    # An offset circular arrow identifies the degree of freedom around y.
    phi=np.linspace(.24*np.pi,1.70*np.pi,56)
    arrow=project(8*np.cos(phi),-45,H+8*np.sin(phi))
    ax.plot(*arrow.T,color=CONTACT,lw=1.1)
    ax.annotate("",xy=arrow[-1],xytext=arrow[-6],arrowprops={"arrowstyle":"-|>","lw":.9,
                "color":CONTACT,"mutation_scale":7})
    ax.text(*project(0,-57,H+1),r"$\theta$",fontsize=8,ha="right",color=CONTACT)

    # Paint the actual curved material strips, far tiles first, with their
    # true vertical extent and material boundaries visible at the neutral pose.
    half=g["pad_uv_half_extent"]*1000
    k=g["curvature_per_m"]/1000
    u=np.linspace(-half,half,21)
    v=np.linspace(-half,half,21)
    for yc,r in mm_pads:
        faces=[]
        for i in range(len(u)-1):
            for j in range(len(v)-1):
                uu=np.array([u[i],u[i+1],u[i+1],u[i]])
                vv=np.array([v[j],v[j],v[j+1],v[j+1]])
                xx,yy,zz=world(uu,vv,0,(yc,r),k,H)
                norm=np.array([-2*k*np.mean(uu),-2*k*np.mean(vv),1.])
                norm/=np.linalg.norm(norm)
                shade=.30+.48*max(0,np.dot(norm,np.array([-.43,.17,.89])))
                color=np.array(mpl.colors.to_rgb(PAD))*(1-shade)+shade*np.ones(3)
                faces.append((np.mean(uu)-.38*np.mean(vv),project(xx,yy,zz),color))
        faces.sort(key=lambda row:row[0])
        ax.add_collection(PolyCollection([f[1] for f in faces],facecolors=[f[2] for f in faces],
                                         linewidths=0,edgecolors="face",zorder=4))
        for uu,vv in [(u,np.full_like(u,-half)),(u,np.full_like(u,half)),
                      (np.full_like(v,-half),v),(np.full_like(v,half),v)]:
            ax.plot(*project(*world(uu,vv,0,(yc,r),k,H)).T,color=PAD,lw=.65,zorder=5)
    for label,(yc,r) in zip(["Primary","Interior","Edge"],mm_pads):
        ax.text(*project(0,yc,31),label,ha="center",va="bottom",color=INK,fontsize=6.2,
                bbox={"facecolor":"white","edgecolor":"none","pad":.6},zorder=6)
    target=project(18,y1,0)
    ax.annotate("Plane trim",xy=target,xytext=(44,-17),ha="center",fontsize=7,color=TRIM,
                arrowprops={"arrowstyle":"-","color":TRIM,"lw":.6})
    ax.text(-39,-24,"Fixed plane",ha="center",fontsize=7,color=TRIM)
    ax.plot([-42,-32],[-33,-33],color=INK,lw=1)
    ax.text(-37,-35.5,"10 mm",ha="center",va="top",fontsize=6.2,color=INK)
    ax.set(xlim=(-66,64),ylim=(-43,120),aspect="equal")
    ax.axis("off")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"results/aes/contact-research/rotating-events/chen.json")
    parser.add_argument("--output",type=Path,default=ROOT/"docs/AES/figures/rotor-support-model.pdf")
    parser.add_argument("--preview",type=Path)
    args=parser.parse_args()
    data=json.loads(args.source.read_text())
    geometry,ref=data["geometry_m"],data["reference"]["closed_loop"]
    mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
        "font.size":7,"pdf.fonttype":42,"ps.fonttype":42,"text.color":INK,
        "mathtext.fontset":"dejavusans","axes.linewidth":.7})
    fig=plt.figure(figsize=(183/25.4,96/25.4),facecolor="white")
    fig.text(.015,.96,"a",fontsize=10,weight="bold",va="top")
    fig.text(.043,.955,"Rotor and trimmed plane",fontsize=8.5,weight="bold",va="top")
    a=fig.add_axes([.005,.045,.38,.855])
    mechanical_view(a,geometry)
    fig.text(.399,.96,"b",fontsize=10,weight="bold",va="top")
    fig.text(.426,.955,"Contact footprints during free rotation",fontsize=8.5,weight="bold",va="top")
    pads=geometry["pad_y_radius_pairs"]
    k,H=geometry["curvature_per_m"],geometry["rotor_pivot"][2]
    trim=geometry["fixed_plane_y"][1]
    indices=[0,9,20,31,40]
    angles=np.linspace(data["mechanics"]["initial_angle_rad"],data["mechanics"]["final_angle_rad"],41)
    dx,dy=.091,.135
    x0,top=.535,.785
    fig.text(.423,top+.032,"Time (ms)",size=6.6,ha="left",va="center")
    for col,index in enumerate(indices):
        fig.text(x0+col*dx+.042,top+.032,f"{ref['sampled_times_s'][index]*1000:.2f}",
                 size=6.6,ha="center",va="center")
        mask=[]
        for row,pad in enumerate(pads):
            y=top-(row+1)*dy
            if col==0:
                fig.text(.423,y+dy/2,["Primary","Interior","Edge"][row],ha="left",va="center",fontsize=7.4)
            ax=fig.add_axes([x0+col*dx,y+.008,.085,dy-.016])
            span=7.0
            cutoff=np.clip(1000*(trim-pad[0]),-span,span)
            ax.add_patch(Rectangle((-span,-span),2*span,span+cutoff,facecolor=PLANE,lw=0))
            if cutoff<span:
                ax.plot([-span,span],[cutoff,cutoff],color=TRIM,lw=.8)
            center,poly=footprint(angles[index],pad,k,H,trim)
            mask.append(poly is not None)
            if poly is not None:
                local=(poly-np.array([center,pad[0]]))*1000
                ax.add_patch(Polygon(local,facecolor=CONTACT,edgecolor="#87391f",lw=.4))
            ax.set(xlim=(-span,span),ylim=(-span,span),aspect="equal")
            ax.axis("off")
        expected=[[1,0,0],[1,1,0],[1,1,1],[1,1,0],[1,0,0]][col]
        if mask!=expected: raise AssertionError("footprint sequence changed")
    fig.text(.423,.335,"Plan views follow each pad. Each window spans 14 mm.",size=6.4)
    events=np.array(ref["event_times_s"])*1000
    fig.text(.423,.238,"Entry",size=7.4,weight="bold")
    fig.text(.516,.238,f"Interior  {events[0]:.3f} ms     →     Edge  {events[1]:.3f} ms",size=7.4)
    fig.text(.423,.151,"Release",size=7.4,weight="bold")
    fig.text(.516,.151,f"Edge  {events[2]:.3f} ms        →     Interior  {events[3]:.3f} ms",size=7.4)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,metadata={"Title":"Rotating support at a trimmed plane"})
    if args.preview:
        args.preview.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(args.preview,dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
