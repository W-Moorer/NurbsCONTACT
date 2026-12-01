"""Native Drake mesh and RecurDyn sphere-to-box solvers for the conditional two-row model."""
import sys
import numpy as np
from gb2_rows import ROOT,K,M,BALL,C,DT,cycle,export
sys.path.insert(0,str(ROOT/"benchmarks/aes/robot_comparison"))
from execution_site import local_recurdyn_slot


def drake(work,key,rec):
    from pydrake.geometry import Convex, ProximityProperties, AddContactMaterial
    from pydrake.math import RigidTransform
    from pydrake.multibody.plant import AddMultibodyPlantSceneGraph, ContactModel, CoulombFriction
    from pydrake.multibody.tree import SpatialInertia, UnitInertia, PrismaticJoint
    from pydrake.systems.analysis import Simulator
    from pydrake.systems.framework import DiagramBuilder
    ts,h=cycle(rec)
    w=rec["weight"]
    b=DiagramBuilder()
    p,_=AddMultibodyPlantSceneGraph(b,time_step=DT)
    p.set_contact_model(ContactModel.kPoint)
    p.mutable_gravity_field().set_gravity_vector(np.zeros(3))
    prop=ProximityProperties()
    AddContactMaterial(point_stiffness=2*K,friction=CoulombFriction(0.,0.),properties=prop)
    prop.AddProperty("material","relaxation_time",0.)
    def sliding(label,m,damping):
        body=p.AddRigidBody(label,SpatialInertia(m,np.zeros(3),UnitInertia(1,1,1)))
        joint=p.AddJoint(PrismaticJoint(label+"_z",p.world_frame(),body.body_frame(),[0.,0.,1.],damping=damping))
        return body,joint
    bar,jbar=sliding("bar",M,C)
    up,jup=sliding("up",1e8,0.)
    ids=[]
    for name,body,loc,shape in [("u",bar,-.06,"roller"),("d",bar,.06,"roller"),
                                ("upper",up,-.06,"pad"),("lower",p.world_body(),.06,"pad")]:
        ids.append(p.RegisterCollisionGeometry(body,RigidTransform([loc,0.,0.]),Convex(str(work/(shape+".obj"))),name,prop))
    p.Finalize()
    diagram=b.Build()
    sim=Simulator(diagram)
    ctx=p.GetMyMutableContextFromRoot(sim.get_mutable_context())
    bi,ui=jbar.position_start(),jup.position_start()
    q=np.zeros(2)
    q[bi]=BALL+.5*(h[0]-w/K)
    q[ui]=h[0]
    p.SetPositions(ctx,q)
    load=np.zeros(2)
    load[bi]=-w
    p.get_applied_generalized_force_input_port().FixValue(ctx,load)
    contact=p.get_contact_results_output_port()
    rows=[]
    for i in range(round(ts[-1]/DT)+1):
        t=i*DT
        q=p.GetPositions(ctx).copy()
        v=p.GetVelocities(ctx).copy()
        q[ui]=np.interp(t,ts,h)
        j=min(len(h)-2,max(0,np.searchsorted(ts,t)-1))
        v[ui]=(h[j+1]-h[j])/(ts[j+1]-ts[j])
        p.SetPositions(ctx,q)
        p.SetVelocities(ctx,v)
        sim.AdvanceTo((i+1)*DT)
        if i%10:
            continue
        result=contact.Eval(ctx)
        values=[0.,0.]
        for n in range(result.num_point_pair_contacts()):
            item=result.point_pair_contact_info(n)
            pair=item.point_pair()
            side=0 if ids[0] in (pair.id_A,pair.id_B) else 1
            values[side]+=abs(item.contact_force()[2])
        rows.append([t,*values])
    export(work,key,"drake",rec,*np.array(rows).T)


def commercial(work,key,rec):
    from commercial import INSTALLED, marker, part, guide, native, tail
    ts,h=cycle(rec)
    T=ts[-1]/2
    w=rec["weight"]
    qmm=1000*(BALL+.5*(h[0]-w/K))
    up=1000*h[0]
    vals=1000*np.array(rec["height_m"])
    coeff=np.fft.rfft(vals)/len(vals)
    terms=[f"({coeff[0].real-vals[0]:.15g})"]
    for j,c in enumerate(coeff[1:],1):
        scale=1 if j==len(vals)//2 else 2
        arg=f"({2*np.pi*j/T:.15g}*TIME)"
        terms.extend([f"({scale*c.real:.15g})*COS{arg}",f"({-scale*c.imag:.15g})*SIN{arg}"])
    rows=["! GB2 conditional row support\nPART / 1, GROUND\n, NAME = 'Ground'\n, TYPEENTITY = GENERAL",
          marker(1,"Ground.CM",1),part(2,"Bar",M,2,0,1e5),marker(2,"Bar.CM",2,z=qmm),
          marker(3,"Ground.Guide",1,z=qmm),guide(1,"BarGuide",2,3),
          part(3,"Up",1,4,0,100.),marker(4,"Up.CM",3,z=up),
          marker(5,"Ground.PadGuide",1,z=up),guide(2,"PadGuide",4,5),
          "MOTION / 1\n, NAME = 'RimSignal'\n, JOINT = 2\n, TRANSLATION\n, DISPLACEMENT\n, FUNCTION = "
          +"+".join(terms)+"\\\n",marker(8,"Ground.Anchor",1,z=-100),
          f"SPRINGDAMPER / 1\n, NAME = 'Mode'\n, I = 2\n, J = 8\n, TRANSLATION\n, K = 0\n, C = {C/1000}\n, LENGTH = 100\n, FORCE = 0\n"]
    for i,(label,body,z,x) in enumerate([("Upper",3,up,-60.),("Lower",1,0.,60.)]):
        rows.extend([marker(10+i,"Bar."+label,2,x=x,z=qmm),marker(12+i,label+".Box",body,x=x-35,y=-35,z=z-10),
            f"STOBOCONTACT / {i+1}\n, NAME = '{label}'\n, I = {10+i}\n, J = {12+i}\n, IRADIUS = {BALL*1000}\n"
            f", EPARAMETER = 1\n, HPARAMETER = 1\n, K = {K/1000}\n, KORDER = 1\n, C = 0\n, D_F_C = 0\n"
            ", S_F_C = 0\n, S_T_V = 100\n, D_T_V = 150\n, LENGTH = 70, 70, 10\n"])
    rows.append(tail("GB2",.0005).replace("KGRAV = 0",f"KGRAV = {-1000*w/M}"))
    path=work/"decks"/key
    path.mkdir(exist_ok=True,parents=True)
    y=native(INSTALLED/"Solver/RDSolverRun.exe",path,"rows","\n".join(rows),ts[-1],ts[-1]/2400,timeout=240)
    t=y["TIME"]
    actual=y["Bodies/Up/Pos_TZ"]
    np.testing.assert_allclose(np.interp(ts,t,actual-actual[0]),1000*(h-h[0]),atol=.0002)
    forces=[y["Contact/Sphere To Box Contact/"+label+"/ContactPoints/ContactPoint1/NormalForce1"] for label in ("Upper","Lower")]
    export(work,key,"recurdyn",rec,t,*forces)
