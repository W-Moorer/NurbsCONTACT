#include "../comparison_host.hpp"
#include "nurbscontact/cad_solid_contact.hpp"
#include "nurbscontact/hht.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>

using namespace nc;
using namespace nc::dynamics;
using Clock = std::chrono::steady_clock;

struct Body { Vec center; double inertia, phase; TopoDS_Shape shape; };
struct Pair { size_t a, b; std::shared_ptr<const PairRegionQuery> query; };

int main(int argc,char** argv) try {
    require_comparison_server();
    if (argc!=4) throw std::runtime_error("openqdd_cad input.txt trace.csv fixed-step|probe");
    std::ifstream file(argv[1]); std::ofstream out(argv[2]);
    double amplitude,period,step,duration,k,drag,reach;
    size_t n;
    file>>n>>amplitude>>period>>step>>duration>>k>>drag>>reach;
    if (!file || n!=5) throw std::runtime_error("Expected ring, sun and three planet solids");
    const auto start=Clock::now();
    std::vector<Body> bodies(n);
    Vector inertia(n-1);
    for (size_t i=0;i<n;++i) {
        std::string p;file>>std::quoted(p);
        for (double& v:bodies[i].center) file>>v;
        file>>bodies[i].inertia>>bodies[i].phase;
        bodies[i].shape=read_step_shape(p);
        std::cerr<<"loaded CAD body "<<i<<'\n';
        if (i) inertia[i-1]=bodies[i].inertia;
    }
    std::vector<Pair> pairs;
    for (size_t p=2;p<n;++p) for (size_t other:{1u,0u}) {
        std::array<Vec,2> centers{bodies[other].center,bodies[p].center};
        auto pair=cad_patch_region_query(bodies[other].shape,bodies[p].shape,centers,reach,false);
        pairs.push_back({other,p,std::move(pair)});
        std::cerr<<"prepared pair "<<other<<' '<<p<<'\n';
    }
    const auto prepared=Clock::now();
    const Vec axis{0,1,0};
    ContactWork work; size_t calls=0;
    std::array<double,3> carrier{};
    Vector last_q;
    auto sample=[&](const Vector& q,const Vector& v,double t) {
        ++calls;
        const size_t nd=q.size();
        Forces result{Vector(nd),Vector(nd*nd),Vector(nd*nd)};
        result.value[0]=amplitude*std::sin(2*std::numbers::pi*t/period);
        for (size_t i=0;i<nd;++i) {
            result.value[i]-=drag*v[i];result.damping[i*nd+i]=drag;
        }
        std::vector<ContactPose> poses(n);
        for (size_t i=0;i<n;++i) {
            poses[i].axis=axis; poses[i].angle=bodies[i].phase+(i?q[i-1]:0);
            poses[i].origin=sub(bodies[i].center,poses[i].rotate(bodies[i].center));
        }
        carrier.fill(0);
        for (const auto& p:pairs) {
            auto regions=p.query->regions(poses[p.a],poses[p.b],work);
            for (const auto& r:regions) {
                if (!(r.depth_m>=0 && r.depth_m<reach && std::isfinite(r.depth_m)))
                    throw std::runtime_error("Depth outside modeled range");
                const auto f=scale(r.normal,k*r.depth_m);
                carrier[p.b-2]+=dot3(axis,cross3(sub(bodies[p.b].center,bodies[0].center),f));
                const auto jac=[&](size_t body,double sign) {
                    return sign*dot3(axis,add(cross3(sub(r.point,bodies[body].center),r.normal),r.pressure_arm));
                };
                const std::array sides{std::pair{p.a,jac(p.a,-1.)},std::pair{p.b,jac(p.b,1.)}};
                for (const auto& [a,ja]:sides) if (a) {
                    result.value[a-1]+=ja*k*r.depth_m;
                    for (const auto& [b,jb]:sides) if (b)
                        result.stiffness[(a-1)*nd+b-1]+=k*ja*jb;
                }
            }
        }
        last_q=q;
        return result;
    };
    out<<std::setprecision(17)<<"time_s,motor_Nm,carrier_Nm,branch1_Nm,branch2_Nm,branch3_Nm,sun_rad,planet1_rad,planet2_rad,planet3_rad\n";
    HhtOptions options;options.absolute_tolerance=2e-6;options.relative_tolerance=1e-6;options.max_subdivisions=4;
    Hht hht(inertia,sample,options);
    const Vector initial(n-1,0.);
    HhtStats stats;
    auto s=hht.initialize(initial,initial);
    const bool probe=std::string_view(argv[3])=="probe";
    const auto count=static_cast<int>(std::round(duration/step));
    for (int j=0;j<=(probe?2:count);++j) {
        const auto t=probe?0.:s.time;
        if(probe) {s.q[0]=j==1?0.01:j==2?-.01:0.;sample(s.q,s.v,t);}
        else if(last_q!=s.q) sample(s.q,s.v,t);
        out<<t<<','<<amplitude*std::sin(2*std::numbers::pi*t/period)<<','<<carrier[0]+carrier[1]+carrier[2];
        for(auto x:carrier) out<<','<<x;
        for(auto x:s.q) out<<','<<x;
        out<<'\n';out.flush();
        if (!probe && j<count) hht.step(s,step,stats);
    }
    std::cout<<std::setprecision(9)<<"{\"prepare_s\":"<<std::chrono::duration<double>(prepared-start).count()
             <<",\"simulation_s\":"<<std::chrono::duration<double>(Clock::now()-prepared).count()
             <<",\"force_evaluations\":"<<calls<<",\"cad_queries\":"<<work.cad_patch_queries
             <<",\"hht_subdivisions\":"<<stats.subdivisions<<"}\n";
} catch(const Standard_Failure& e) {std::cerr<<e.GetMessageString()<<'\n';return 1;}
  catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
