#include "nurbscontact/secondary_contact.hpp"
#include "nurbscontact/secondary_contact_profile.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

using namespace nc;
using namespace nc::dynamics;

namespace {
using Poly = std::array<double,4>; // Ascending powers of normalized span coordinate.
double value(const Poly& c, double t) { return ((c[3]*t+c[2])*t+c[1])*t+c[0]; }

Poly p2(double left, double right, const Poly& heights) {
    // Each P2 input supplies heights at t=0, 1/2 and 1 for one surface.
    const double mid = std::midpoint(left,right);
    const Vec a{left,-1,heights[0]}, b{right,-1,heights[2]}, c{right,1,heights[2]}, d{left,1,heights[0]};
    const std::array<ProfileTriangle,2> pair{{
        {a,b,c,Vec{mid,-1,heights[1]},Vec{right,0,heights[2]},Vec{mid,0,heights[1]}},
        {a,c,d,Vec{mid,0,heights[1]},Vec{mid,1,heights[1]},Vec{left,0,heights[0]}}}};
    const auto s = compiled_triangle_strip(pair);
    const auto& z = s.height;
    return {z[0],2*(z[1]-z[0]),z[0]-2*z[1]+z[2],0};
}

struct Site { double x, height; };
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc!=2) throw std::invalid_argument("supply a profile table");
        std::ifstream in(argv[1]);
        std::string mode;
        double datum;
        if (!(in>>mode>>datum) || (mode!="p2" && mode!="source")) throw std::runtime_error("invalid profile table");
        std::vector<Site> sites;
        double a,b;
        std::size_t spans=0;
        while (in>>a>>b) {
            Poly w{}, r{}, h{};
            for (double& z:w) in>>z;
            for (double& z:r) in>>z;
            if (!in || !(a<b)) throw std::runtime_error("invalid material span");
            if (mode=="p2") { w=p2(a,b,w); r=p2(a,b,r); }
            for (int i=0;i<4;++i) h[i]=w[i]-r[i];
            std::vector<double> t{1};
            const double A=3*h[3], B=2*h[2], C=h[1];
            const auto add = [&](double root){ if (root>0 && root<1) t.push_back(root); };
            if (A==0) { if (B!=0) add(-C/B); }
            else if (B*B>=4*A*C) {
                const double s=-.5*(B+std::copysign(std::sqrt(B*B-4*A*C),B));
                if (s!=0) { add(s/A); add(C/s); }
                else add(-B/(2*A));
            }
            if (sites.empty()) sites.push_back({a,value(h,0)});
            std::sort(t.begin(),t.end());
            for (double u:t) sites.push_back({std::lerp(a,b,u),value(h,u)});
            ++spans;
        }
        if (sites.size()<3) throw std::runtime_error("empty material cover");
        std::vector<Site> turning{sites.front()};
        for (std::size_t i=1;i+1<sites.size();++i) {
            const auto h=sites[i].height;
            if ((h>sites[i-1].height && h>=sites[i+1].height) ||
                (h<sites[i-1].height && h<=sites[i+1].height)) turning.push_back(sites[i]);
        }
        turning.push_back(sites.back());
        // Absolute closure in mm relative to first contact on the source graph.
        const auto bound=[&](std::size_t i,Interval t) {
            const auto q=Interval(.012)-Interval(.010)*square((t-Interval(.005))/Interval(.005));
            return q-(Interval(datum)-Interval(turning[i].height));
        };
        auto sweep=isolate_secondary_contact(turning.size(),{0,.010},1e-10,15000,bound);
        if (!sweep.complete) throw std::runtime_error("time sweep budget");
        const auto count=[&](double q) {
            int n=0; bool prev=false;
            for (auto& p:turning) {
                const bool here=(datum-p.height<q);
                if (here&&!prev) ++n;
                prev=here;
            }
            return n;
        };
        std::cout<<std::setprecision(17)<<"{\"spans\":"<<spans<<",\"turning_sites\":"<<turning.size()
            <<",\"bounds\":"<<sweep.bounds_evaluated<<",\"endpoint_components\":"<<count(.002)
            <<",\"midpoint_components\":"<<count(.012)<<",\"nearby_critical_sites\":[";
        bool first=true;
        for (auto p:turning) if (datum-p.height<.10) {
            if (!first) std::cout<<',';
            first=false;
            std::cout<<"{\"rail_y_mm\":"<<p.x<<",\"approach_um\":"<<1000*(datum-p.height)<<"}";
        }
        std::cout<<"],\"windows_s\":[";
        for (std::size_t i=0;i<sweep.possible.size();++i) {
            if (i) std::cout<<',';
            const auto& p=sweep.possible[i];
            std::cout<<'['<<p.time.lo<<','<<p.time.hi<<']';
        }
        std::cout<<"]}\n";
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
