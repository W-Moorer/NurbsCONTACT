// Exact separating-axis directions for bounded convex polyhedra whose compiled
// CAD has planar faces and straight UV trim segments. Lengths in metres.
#pragma once
#include "nurbscontact/compiled_part.hpp"
#include <algorithm>
#include <map>
#include <set>

namespace nist {
using namespace nc;
using namespace nc::dynamics;
struct PlaneFace { Vec point, normal; };
struct Polyhedron {
    std::vector<Vec> vertices;
    std::vector<PlaneFace> faces;
    std::vector<std::array<int, 2>> edges;
    std::vector<Vec> directions;
};
inline void direction(std::vector<Vec>& out,Vec n) {
    double len=length(n); if(len<1e-12) return; n=scale(n,1/len);
    for(auto x:out) if(length(cross3(n,x))<1e-10) return;
    out.push_back(n);
}
inline Polyhedron read_part(const std::filesystem::path& file) {
    auto part=compiled::load(file); Polyhedron out;
    std::map<std::array<int,2>,int> edge_count;
    auto index=[&](Vec point) {
        for(int i=0;i<static_cast<int>(out.vertices.size());++i)
            if(length(sub(out.vertices[i],point))<1e-10)return i;
        out.vertices.push_back(point);return static_cast<int>(out.vertices.size()-1);
    };
    for(const auto& patch:part.geometry.patches) {
        auto plane=std::get_if<Plane>(&patch.surface);
        const auto& loops=part.geometry.trims.at(patch.trim_id).loops;
        if(!plane||loops.size()!=1)throw std::runtime_error("expected one straight-edged planar outer loop");
        for(const auto& c:loops[0]) {
            auto line=std::get_if<BezierCurve>(&c.geometry);
            if(!line||line->poles.size()!=2)throw std::runtime_error("nonlinear planar trim");
            std::array<int,2> e{};
            for(int j=0;j<2;++j) {
                auto uv=line->eval(j);
                e[j]=index(scale(midpoint(plane->eval({uv[0],uv[1]})),.001));
            }
            if(e[0]!=e[1]){std::sort(e.begin(),e.end()); ++edge_count[e];}
        }
        auto n=cross3(midpoint(plane->x),midpoint(plane->y));
        out.faces.push_back({scale(midpoint(plane->origin),.001),scale(n,1/length(n))});
    }
    Vec centroid{};for(auto v:out.vertices)centroid=add(centroid,v);
    centroid=scale(centroid,1./out.vertices.size());
    for(auto& f:out.faces) {
        if(dot3(f.normal,sub(centroid,f.point))>0)f.normal=scale(f.normal,-1);
        for(auto v:out.vertices)if(dot3(f.normal,sub(v,f.point))>1e-9)
            throw std::runtime_error("nonconvex compiled CAD");
    }
    for(auto [e,n]:edge_count) {
        if(n!=2)throw std::runtime_error("open compiled CAD boundary in "+file.string()+" edge "+std::to_string(e[0])+","+std::to_string(e[1])+" uses "+std::to_string(n));
        out.edges.push_back(e);direction(out.directions,sub(out.vertices[e[1]],out.vertices[e[0]]));
    }
    return out;
}
inline Polyhedron transformed(const Polyhedron& a,ContactPose pose) {
    auto p=a;
    for(auto& v:p.vertices)v=pose.point(v);
    for(auto& f:p.faces){f.point=pose.point(f.point);f.normal=pose.rotate(f.normal);}
    for(auto& d:p.directions)d=pose.rotate(d);return p;
}
inline bool contains(const Polyhedron& p,Vec v) {
    for(auto f:p.faces)if(dot3(f.normal,sub(v,f.point))>1e-11)return false;
    return true;
}
inline void collect(const Polyhedron& a,const Polyhedron& b,std::vector<Vec>& points) {
    auto add_point=[&](Vec v){for(auto p:points)if(length(sub(v,p))<1e-10)return; points.push_back(v);};
    for(auto v:a.vertices)if(contains(b,v))add_point(v);
    for(auto e:a.edges) {
        Vec u=a.vertices[e[0]],v=a.vertices[e[1]],d=sub(v,u);
        for(auto face:b.faces){
            double den=dot3(face.normal,d);if(std::abs(den)<1e-14)continue;
            double t=dot3(face.normal,sub(face.point,u))/den;
            if(t<0||t>1)continue;
            auto p=add(u,scale(d,t));if(contains(b,p))add_point(p);
        }
    }
}
class PlanarQuery final:public PairRegionQuery {
    Polyhedron board,peg;
public:
    PlanarQuery(Polyhedron b, Polyhedron p):board(std::move(b)),peg(std::move(p)){}
    std::vector<ContactRegion> regions(ContactPose ground,ContactPose moving,ContactWork&) const override {
        if(length(ground.origin)>0||ground.angle!=0)throw std::runtime_error("fixture must be fixed at origin");
        const auto p=transformed(peg,moving);
        double depth=INFINITY;Vec normal{};
        auto test=[&](Vec n) {
            double len=length(n);if(len<1e-12)return true;n=scale(n,1/len);
            double lo_a=INFINITY,hi_a=-INFINITY,lo_b=INFINITY,hi_b=-INFINITY;
            for(auto v:board.vertices){double s=dot3(v,n);lo_a=std::min(lo_a,s);hi_a=std::max(hi_a,s);}
            for(auto v:p.vertices){double s=dot3(v,n);lo_b=std::min(lo_b,s);hi_b=std::max(hi_b,s);}
            double plus=hi_a-lo_b,minus=hi_b-lo_a;if(std::min(plus,minus)<=0)return false;
            if(plus<depth){depth=plus;normal=n;}if(minus<depth){depth=minus;normal=scale(n,-1);}
            return true;
        };
        for(auto f:board.faces)if(!test(f.normal))return {};
        for(auto f:p.faces)if(!test(f.normal))return {};
        for(auto a:board.directions)for(auto b:p.directions)if(!test(cross3(a,b)))return {};
        std::vector<Vec> points;collect(board,p,points);collect(p,board,points);
        if(points.empty())throw std::runtime_error("strict intersection has no enumerated vertices");
        Vec center{};for(auto x:points)center=add(center,x);center=scale(center,1./points.size());
        return {{center,normal,depth}};
    }
    SurfaceTransition transition(ContactPose,ContactPose,ContactPose,ContactPose,double) const override {
        throw std::logic_error("This uniform-step benchmark does not request a swept transition");
    }
};
}
