#include "../comparison_host.hpp"
#include "nurbscontact/compiled_part.hpp"
#include "nurbscontact/free_rigid.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <numbers>
#ifdef NIST_PLANAR
#include "planar.hpp"
#endif

using namespace nc;
using namespace nc::dynamics;
using Clock=std::chrono::steady_clock;
constexpr double mass=.25,diag=.00014,drive=.5,span=.18,k=60000.,mu=.12,spring=1050.,damp=3.;
struct InsertionModel {
    FreeRigidBody free{0,{diag,diag,diag},{}};
    std::vector<ContactBodyState> bodies{2};
    std::vector<ContactPair> pairs;
    ContactWork work{};
    std::array<Vec,8> anchors;
    Vector q0;
    size_t calls{};
    InsertionModel(const std::filesystem::path& source,double bias,double theta) {
        for(auto& b:bodies)b.derivative.resize(7);
        double a=theta*std::numbers::pi/180.;
        ContactPose initial{{},{0,1,0},a};
        auto quat=free.initial_attitude(initial);
        Vec tip{bias*.001,0,.00025+.0016*std::abs(std::sin(a))};
        Vec origin=sub(tip,initial.rotate({0,0,-.055}));
        q0={origin[0],origin[1],origin[2],quat[0],quat[1],quat[2],quat[3]};
        std::array<Vec,4> side{{{span,0,0},{-span,0,0},{0,span,0},{0,-span,0}}};
        for(size_t i=0;i<8;++i)anchors[i]=add(add(origin,initial.rotate({0,0,i<4?0.:-.020})),side[i%4]);
#ifdef NIST_PLANAR
        auto peg=nist::read_part(source/"peg.ncpart");
#else
        auto peg=compiled::load_solid(source/"peg.ncpart",compiled::DiscoverySites::trim_boundary);
#endif
        for(int i=0;i<4;++i) {
            ContactPair p{};p.a=0;p.b=1;p.material={k,1,0,mu,.0005,.005};
#ifdef NIST_PLANAR
            p.regions=std::make_shared<nist::PlanarQuery>(nist::read_part(source/("wall"+std::to_string(i)+".ncpart")),peg);
#else
            auto board=compiled::load_solid(source/("wall"+std::to_string(i)+".ncpart"),compiled::DiscoverySites::trim_boundary);
            p.regions=compiled::region_query(board,peg,.005);
#endif
            pairs.push_back(p);
        }
    }
    Forces evaluate(const Vector& q,const Vector& v, std::array<double,7>* observation=nullptr) {
        ++calls;
        Forces f{Vector(7),Vector(49),Vector(49)};
        free.kinematics(q,{},bodies[1]);
        std::vector<ContactSample> samples;
        if(!add_contact_forces(&f,bodies,pairs,v,work,observation?&samples:nullptr)) throw std::runtime_error("unresolved native CAD load");
        const auto& b=bodies[1];const auto& pose=b.pose; Vec omega=pose.rotate(free.body_angular_velocity(q,v));
        if(observation) {
            Vec m{};
            double n=q[3]*q[3]+q[4]*q[4]+q[5]*q[5]+q[6]*q[6];
            for(int j=3;j<7;++j)m=add(m,scale(b.derivative[j].angular,.25*n*f.value[j]));
            double count=std::count_if(samples.begin(),samples.end(),[](const auto& s){return s.normal_force>0;});
            *observation={f.value[0],f.value[1],f.value[2],m[0],m[1],m[2],count};
            return f;
        }
        Vec total{},torque{},vc{v[0],v[1],v[2]};
        for(size_t i=0;i<8;++i) {
            Vec arm=pose.rotate({0,0,i<4?0.:-.020}),p=add(pose.origin,arm),dv=add(vc,cross3(omega,arm)),delta=sub(anchors[i],p);
            double len=length(delta);auto unit=scale(delta,1./len);
            auto s=scale(unit,spring*(len-span)-damp*dot3(unit,dv));
            total=add(total,s);torque=add(torque,cross3(arm,s));
        }
        total[2]-=drive;
        for(int j=0;j<3;++j)f.value[j]+=total[j];
        for(int j=3;j<7;++j)f.value[j]+=dot3(torque,b.derivative[j].angular);
        free.apply_euler_equations(q,v,f);
        return f;
    }
};
int main(int argc,char**argv)try {
    require_comparison_server();
    if(argc!=7)throw std::invalid_argument("nist_native geo bias_mm tilt_deg dt duration output.csv");
    double dt=std::stod(argv[4]),end=std::stod(argv[5]);
    auto t=Clock::now();InsertionModel model(argv[1],std::stod(argv[2]),std::stod(argv[3]));
    HhtOptions o;o.alpha=0;o.nonsymmetric_tangent=true;o.absolute_tolerance=1.e-6;o.relative_tolerance=1e-9;o.max_subdivisions=16;
    Hht solver({mass,mass,mass,1,1,1,1},[&](const Vector&q,const Vector&v,double){return model.evaluate(q,v);},o);
    double setup=std::chrono::duration<double>(Clock::now()-t).count();t=Clock::now();
    auto s=solver.initialize(model.q0,Vector(7));HhtStats stats;std::vector<std::vector<double>> rows;
    int steps=std::lround(end/dt),stride=std::lround(.0005/dt);
    for(int i=0;i<=steps;++i) {
        if(i%stride==0) {
            std::array<double,7> w{};model.evaluate(s.q,s.v,&w);
            auto pose=model.bodies[1].pose;auto tip=pose.point({0,0,-.055});auto axis=pose.rotate({0,0,1});
            auto& q=s.q;
            rows.push_back({s.time,-tip[2],w[2],w[3],w[4],std::hypot(w[3],w[4]),tip[0],tip[1],
                std::atan2(std::hypot(axis[0],axis[1]),axis[2]),q[0],q[1],q[2],q[3],q[4],q[5],q[6],w[0],w[1],w[2],w[5],w[6]});
        }
        if(i<steps){solver.step(s,dt,stats);model.free.normalize(s);}
    }
    double dynamics=std::chrono::duration<double>(Clock::now()-t).count();t=Clock::now();
    std::ofstream out(argv[6]);out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<std::setprecision(17)<<"time_s,depth_m,axial_reaction_N,wrist_Mx_Nm,wrist_My_Nm,bending_Nm,tip_x_m,tip_y_m,axis_tilt_rad,wrist_x_m,wrist_y_m,wrist_z_m,qw,qx,qy,qz,fx_N,fy_N,fz_N,mz_Nm,ncontacts\n";
    for(auto& row:rows){for(size_t i=0;i<row.size();++i){if(i)out<<',';out<<row[i];}out<<'\n';}out.close();
    std::cout<<std::setprecision(17)<<"{\"model_initialization_s\":"<<setup<<",\"dynamics_and_observation_s\":"<<dynamics
             <<",\"trace_export_s\":"<<std::chrono::duration<double>(Clock::now()-t).count()<<",\"force_calls\":"<<model.calls
             <<",\"newton_iterations\":"<<stats.newton_iterations<<"}\n";return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
