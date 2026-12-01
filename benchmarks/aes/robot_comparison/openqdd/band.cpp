#include "../comparison_host.hpp"
#include "nurbscontact/occt.hpp"
#include <BRepAlgoAPI_Common.hxx>
#include <BRepAlgoAPI_Cut.hxx>
#include <BRepCheck_Analyzer.hxx>
#include <BRepPrimAPI_MakeCylinder.hxx>
#include <BRep_Builder.hxx>
#include <STEPControl_Writer.hxx>
#include <TopExp_Explorer.hxx>
#include <TopoDS_Compound.hxx>
#include <cmath>
#include <iostream>
#include <numbers>

int main(int argc,char** argv) try {
    require_comparison_server();
    if (argc<11 || argc%2!=1) throw std::invalid_argument("input.step output.step cx cz y0 y1 inner outer (azimuth span)+");
    const auto shape=nc::read_step_shape(argv[1]);
    const double cx=std::stod(argv[3]),cz=std::stod(argv[4]),lo=std::stod(argv[5]),hi=std::stod(argv[6]);
    const double inner=std::stod(argv[7]),outer=std::stod(argv[8]);
    const gp_Pnt origin(cx,lo,cz);
    BRep_Builder builder;
    TopoDS_Compound result;
    builder.MakeCompound(result);
    for (int i=9;i<argc;i+=2) {
        const double start=std::stod(argv[i]),span=std::stod(argv[i+1]);
        const gp_Ax2 axis(origin,gp_Dir(0,1,0),gp_Dir(std::cos(start),0,-std::sin(start)));
        TopoDS_Shape sector=span>=2*std::numbers::pi-1e-12 ?
            BRepPrimAPI_MakeCylinder(axis,outer,hi-lo).Shape() :
            BRepPrimAPI_MakeCylinder(axis,outer,hi-lo,span).Shape();
        if (inner>0) {
            BRepAlgoAPI_Cut cut(sector,BRepPrimAPI_MakeCylinder(axis,inner,hi-lo).Shape());
            if (!cut.IsDone() || cut.HasErrors()) throw std::runtime_error("annular cut failed");
            sector=cut.Shape();
        }
        BRepAlgoAPI_Common common(shape,sector);
        if (!common.IsDone() || common.HasErrors()) throw std::runtime_error("working-sector intersection failed");
        TopExp_Explorer solids(common.Shape(),TopAbs_SOLID);
        if (!solids.More()) throw std::runtime_error("empty working sector");
        for (;solids.More();solids.Next()) builder.Add(result,solids.Current());
    }
    if (!BRepCheck_Analyzer(result).IsValid()) throw std::runtime_error("invalid clipped solid");
    STEPControl_Writer writer;
    if (writer.Transfer(result,STEPControl_AsIs)!=IFSelect_RetDone || writer.Write(argv[2])!=IFSelect_RetDone)
        throw std::runtime_error("cannot write working sector");
} catch(const Standard_Failure& e) {std::cerr<<e.GetMessageString()<<'\n';return 1;}
  catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
