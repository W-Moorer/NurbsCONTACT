#include "../comparison_host.hpp"
#include "nurbscontact/free_rigid.hpp"
#include "nurbscontact/geometry.hpp"
#include <cstdio>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
using namespace nc;
using namespace nc::dynamics;
using Clock=std::chrono::steady_clock;
namespace {
constexpr double radius=.00395,bore=.004,half=.04,chamfer=.0005,k=2e5,mass=.45;
const Vec com{.052,0,.004};
struct Site {Vec p{},n{};double depth=-1;};
// Exact support of a circular cylinder section in a plane normal to world z.
// Each straight land is clipped by both axial ends, with 45-degree inlet chamfers.
struct Lands final:PairRegionQuery{
    double span;
    Cylinder wall{{0,0,0},{1,0,0},{0,1,0},{0,0,1},bore};
    Cylinder journal{{0,0,0},{1,0,0},{0,1,0},{0,0,1},radius};
    explicit Lands(double s):span(s){}
    std::array<Site,2> sites(ContactPose pose)const{
        std::array<Site,2> out;
        Vec o=pose.point(scale(com,-1)),a=pose.rotate({0,0,1}),slope{a[0]/a[2],a[1]/a[2],0};
        for(int i=0;i<2;++i){
            const double c=(i-.5)*span;
            for(double end:{c-.003,c+.003}){
                double z=end;Vec v{},n{};
                for(int trim=0;trim<2;++trim){
                    Vec center=add(o,scale(a,(z-o[2])/a[2]));center[2]=0;
                    double h=length(center);n=h>1e-14?scale(center,1/h):Vec{1,0,0};
                    for(int iter=0;iter<4;++iter){
                        double d=dot3(slope,n);
                        v=add(center,scale(add(n,scale(slope,d)),radius/std::sqrt(1+d*d)));
                        n=scale(v,1/length(v));
                    }
                    Vec x{v[0],v[1],z};double u=dot3(sub(x,o),a);
                    if(trim==0)z+=(std::clamp(u,-half+chamfer,half-chamfer)-u)*a[2];
                }
                Vec pin_world{v[0],v[1],z};
                Vec pin_local=add(pose.inverse_rotate(sub(pin_world,pose.origin)),com);
                auto a_uv=wall.eval({std::atan2(n[1],n[0]),z});
                auto b_uv=journal.eval({std::atan2(pin_local[1],pin_local[0]),pin_local[2]});
                Vec wa{a_uv[0].center(),a_uv[1].center(),a_uv[2].center()};
                Vec pb=pose.point(sub({b_uv[0].center(),b_uv[1].center(),b_uv[2].center()},com));
                const double depth=dot3(sub(pb,wa),n);
                if(depth>out[i].depth)out[i]={wa,scale(n,-1),depth};
            }
        }
        return out;
    }
    std::vector<ContactRegion> regions(ContactPose,ContactPose b,ContactWork&)const override{
        std::vector<ContactRegion> result;
        for(auto &s:sites(b))if(s.depth>0)result.push_back({s.p,s.n,s.depth});
        return result;
    }
    SurfaceTransition transition(ContactPose,ContactPose,ContactPose,ContactPose,double)const override{
        throw std::logic_error("fixed-step HHT does not request a transition");
    }
};
}
int main(int argc,char**argv){try{
    require_comparison_server();
    if(argc!=7)throw std::invalid_argument("moveo_native dt span tool_x tool_y tool_z output.csv");
    auto start=Clock::now();double dt=std::stod(argv[1]),span=std::stod(argv[2]);Vec tool{std::stod(argv[3]),std::stod(argv[4]),std::stod(argv[5])};
    auto geom=std::make_shared<Lands>(span);std::vector<ContactPair> pairs(1);auto &pair=pairs.front();
    pair.a=0;pair.b=1;pair.material={k,1,0,0,.001,.01};pair.regions=geom;
    std::vector<ContactBodyState> bodies(2);for(auto &b:bodies)b.derivative.resize(7);ContactWork work;
    FreeRigidBody free(0,{.00063,.00215,.00222},{});Vec pull=add(tool,{0,0,.024}),anchor=add(pull,{.75,0,0});
    auto force=[&](const Vector&q,const Vector&v,double time){
        Forces f{Vector(7),Vector(49),Vector(49)};free.kinematics(q,{},bodies[1]);
        if(!add_contact_forces(&f,bodies,pairs,v,work))throw std::runtime_error("unresolved bore region");
        Vec p=bodies[1].pose.point(sub(pull,com)),delta=sub(anchor,p);
        Vec load=scale(delta,6.*std::sin(2*std::numbers::pi*time/.040)/length(delta));
        Vec torque=cross3(sub(p,{q[0],q[1],q[2]}),load);
        for(int j=0;j<3;++j)f.value[j]+=load[j];
        for(int j=3;j<7;++j)f.value[j]+=dot3(torque,bodies[1].derivative[j].angular);
        free.apply_euler_equations(q,v,f);return f;
    };
    HhtOptions options;options.alpha=0;options.nonsymmetric_tangent=true;options.absolute_tolerance=1e-8;options.relative_tolerance=1e-9;
    Hht engine({mass,mass,mass,1,1,1,1},force,options);auto state=engine.initialize({com[0],com[1],com[2],1,0,0,0},Vector(7));HhtStats stats;
    auto integral=Clock::now();std::vector<std::array<double,13>> rows;
    int stride=std::lround(.0001/dt),steps=std::lround(.04/dt);
    for(int j=0;j<=steps;++j){
        if(j%stride==0){
            const auto&q=state.q;free.kinematics(q,{},bodies[1]);auto b=bodies[1].pose;auto sites=geom->sites(b);
            Vec d=scale(sub(b.point(sub(tool,com)),tool),1e3);
            rows.push_back({state.time,d[0],d[1],d[2],k*std::max(0.,sites[0].depth)*sites[0].n[0],
              k*std::max(0.,sites[1].depth)*sites[1].n[0],q[0],q[1],q[2],q[4],q[5],q[6],q[3]});
        }
        if(j<steps){engine.step(state,dt,stats);free.normalize(state);}
    }
    auto writing=Clock::now();FILE* out=std::fopen(argv[6],"wb");
    if(!out)throw std::runtime_error("could not open trace file");
    for(auto&row:rows){for(int j=0;j<13;++j)std::fprintf(out,"%s%.17g",j?",":"",row[j]);std::fputc('\n',out);}
    std::fclose(out);
    auto sec=[](auto a,auto b){return std::chrono::duration<double>(b-a).count();};
    std::printf("{\"model_initialization_s\":%.9g,\"integration_s\":%.9g,\"export_s\":%.9g,\"accepted_steps\":%zu,\"force_evaluations\":%zu}\n",
      sec(start,integral),sec(integral,writing),sec(writing,Clock::now()),stats.accepted_steps,stats.evaluations);
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
