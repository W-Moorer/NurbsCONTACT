#include "../comparison_host.hpp"
// Snapshot comparison with the repository's general compiled-CAD region oracle.
#include "planar.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <chrono>
using namespace nc;
using namespace nc::dynamics;

int main(int argc,char**argv)try {
    require_comparison_server();
    if(argc!=4)throw std::invalid_argument("nist_probe geo selected-input.csv results.csv");
    const std::filesystem::path root=argv[1];
    auto peg=compiled::load_solid(root/"peg.ncpart",compiled::DiscoverySites::trim_boundary);
    auto planar_peg=nist::read_part(root/"peg.ncpart");
    std::vector<std::shared_ptr<const PairRegionQuery>> general,planar;
    for(int k=0;k<4;++k){
        auto f=root/("wall"+std::to_string(k)+".ncpart");
        general.push_back(compiled::region_query(compiled::load_solid(f,compiled::DiscoverySites::trim_boundary),peg,.005));
        planar.push_back(std::make_shared<nist::PlanarQuery>(nist::read_part(f),planar_peg));
    }
    std::ifstream in(argv[2]);in.exceptions(std::ios::badbit);if(!in)throw std::runtime_error("input open failed");
    std::ofstream out(argv[3]);out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<"time_s,wall,generic_regions,generic_max_depth_um,planar_regions,planar_depth_um,generic_query_s\n"<<std::setprecision(17);
    std::string line;std::getline(in,line);
    while(std::getline(in,line)){
        if(line.empty())continue;std::stringstream s(line);std::vector<double> row;std::string word;
        while(std::getline(s,word,','))row.push_back(std::stod(word));
        if(row.size()!=21)throw std::runtime_error("input columns");
        Vec v{row[13],row[14],row[15]};double sn=length(v);ContactPose p{{row[9],row[10],row[11]},sn>0?scale(v,1/sn):Vec{0,0,1},2*std::atan2(sn,row[12])};
        for(int k=0;k<4;++k){
            ContactWork work;auto before=std::chrono::steady_clock::now();
            auto a=general[k]->regions({},p,work);double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-before).count();
            auto b=planar[k]->regions({},p,work);double max_depth=0;
            for(auto& r:a)max_depth=std::max(max_depth,r.depth_m);
            out<<row[0]<<','<<k<<','<<a.size()<<','<<max_depth*1e6<<','<<b.size()<<','<<(b.empty()?0:b.front().depth_m*1e6)<<','<<sec<<'\n';out.flush();
        }
    }
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
