// Transverse sections of the source STEP flanks for the fixed-axis OpenQDD model.
#include "../comparison_host.hpp"
#include "nurbscontact/occt.hpp"
#include <BRepAdaptor_Curve.hxx>
#include <BRepAlgoAPI_Section.hxx>
#include <GCPnts_QuasiUniformDeflection.hxx>
#include <TopExp_Explorer.hxx>
#include <TopoDS.hxx>
#include <gp_Pln.hxx>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <vector>

int main(int argc,char** argv) try {
    require_comparison_server();
    if (argc!=10) throw std::invalid_argument("input.step output cx_mm cz_mm lo_mm hi_mm rays slices ring");
    const auto shape=nc::read_step_shape(argv[1]);
    const double cx=std::stod(argv[3]),cz=std::stod(argv[4]),lo=std::stod(argv[5]),hi=std::stod(argv[6]);
    const int rays=std::stoi(argv[7]),slices=std::stoi(argv[8]);
    const bool ring=std::stoi(argv[9])!=0;
    if (rays<64 || slices<2 || lo>=hi) throw std::invalid_argument("invalid section grid");
    const double turn=2*std::numbers::pi, da=turn/rays;
    std::ofstream out(argv[2]);
    out<<std::setprecision(17)<<rays<<' '<<slices<<' '<<lo*.001<<' '<<hi*.001<<'\n';
    for (int j=0;j<slices;++j) {
        const double y=lo+(hi-lo)*j/(slices-1);
        BRepAlgoAPI_Section cut(shape,gp_Pln(gp_Pnt(cx,y,cz),gp_Dir(0,1,0)),false);
        cut.Build();
        if (!cut.IsDone() || cut.HasErrors() || cut.HasWarnings()) throw std::runtime_error("incomplete CAD section");
        std::vector<double> radii(rays,ring?std::numeric_limits<double>::infinity():0.);
        for (TopExp_Explorer edge(cut.Shape(),TopAbs_EDGE);edge.More();edge.Next()) {
            BRepAdaptor_Curve c(TopoDS::Edge(edge.Current()));
            GCPnts_QuasiUniformDeflection poly(c,.00025,GeomAbs_C0);
            if (!poly.IsDone()) throw std::runtime_error("unresolved section edge");
            for (int k=2;k<=poly.NbPoints();++k) {
                const auto a=poly.Value(k-1),b=poly.Value(k);
                const double x=a.X()-cx,z=cz-a.Z(),dx=b.X()-a.X(),dz=a.Z()-b.Z();
                const double t0=std::atan2(z,x),t1=t0+std::remainder(std::atan2(z+dz,x+dx)-t0,turn);
                for (int n=std::ceil(std::min(t0,t1)/da-1e-10);n<=std::floor(std::max(t0,t1)/da+1e-10);++n) {
                    const double ex=std::cos(n*da),ez=std::sin(n*da);
                    const double det=ex*dz-ez*dx;
                    if (std::abs(det)<1e-15) continue;
                    const double radius=(x*dz-z*dx)/det;
                    if (radius<=0) continue;
                    auto& r=radii[(n%rays+rays)%rays];
                    r=ring?std::min(r,radius):std::max(r,radius);
                }
            }
        }
        for (double r:radii) {
            if (!(std::isfinite(r) && r>0)) throw std::runtime_error("source flank missing on an angular ray");
            out<<r*.001<<' ';
        }
        out<<'\n';
    }
    if (!out) throw std::runtime_error("failed to write section file");
} catch (const Standard_Failure& e) {std::cerr<<e.GetMessageString()<<'\n';return 1;}
  catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
