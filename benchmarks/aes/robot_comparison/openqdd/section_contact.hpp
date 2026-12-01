#pragma once
#include "nurbscontact/cad_solid_contact.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <memory>
#include <numbers>
#include <vector>

namespace tooth_sections {
using namespace nc;
using namespace nc::dynamics;
constexpr double turn=2*std::numbers::pi;

struct Profile {
    int count{},levels{};
    double bottom{},top{},da{},dz{},rmin{},rmax{};
    std::vector<double> radius;
    explicit Profile(const std::string& file) {
        std::ifstream in(file);
        in>>count>>levels>>bottom>>top;
        if (!in || count<64 || levels<2 || !(top>bottom)) throw std::runtime_error("invalid tooth section grid");
        da=turn/count; dz=(top-bottom)/(levels-1);
        radius.resize(static_cast<std::size_t>(count)*levels);
        for (auto& r:radius)
            if (!(in>>r) || !std::isfinite(r) || r<=0) throw std::runtime_error("invalid section radius");
        const auto [low,high]=std::minmax_element(radius.begin(),radius.end());
        rmin=*low; rmax=*high;
    }
    double interp(int level,int i,double u) const {
        const auto start=level*count;
        return std::lerp(radius[start+i],radius[start+(i+1)%count],u);
    }
};

// Both bodies rotate about parallel Y axes. Trace planet material into the other
// body's polar surface. The gap divided by |grad gap| is the first-order normal
// distance. Each connected penetration footprint supplies one normal spring.
class Query final:public PairRegionQuery {
    std::shared_ptr<const Profile> target_,planet_;
    Vec ca_,cb_;
    bool ring_;
    std::vector<int> indices_;
    std::vector<double> ux_,uz_;
    double bearing_;
public:
    Query(std::shared_ptr<const Profile> target,std::shared_ptr<const Profile> planet,Vec ca,Vec cb,bool ring)
        :target_(std::move(target)),planet_(std::move(planet)),ca_(ca),cb_(cb),ring_(ring),
         bearing_(std::atan2(ca[2]-cb[2],cb[0]-ca[0])) {
        const auto& p=*planet_;
        if (p.levels!=target_->levels || p.bottom!=target_->bottom || p.top!=target_->top)
            throw std::invalid_argument("incompatible tooth sections");
        // Original mesh keeps two pitches either side, expanded to a complete
        // coarse cell on the high-angle side, all expressed before assembly phase.
        const double direction=bearing_+(ring_?0:std::numbers::pi);
        const double cell=turn/(28*16);
        const int lower=std::ceil((direction-2*turn/28)/cell-.171);
        const int upper=std::ceil((direction+2*turn/28)/cell-.171);
        for (int i=std::ceil((lower+.171)*cell/p.da);i<=std::floor((upper+.171)*cell/p.da);++i) {
            indices_.push_back((i%p.count+p.count)%p.count);
            ux_.push_back(std::cos(i*p.da)); uz_.push_back(-std::sin(i*p.da));
        }
    }
    SurfaceTransition transition(ContactPose,ContactPose,ContactPose,ContactPose,double) const override {
        throw UnresolvedContact("discrete parallel-axis sections do not provide continuous event isolation");
    }
    std::vector<ContactRegion> regions(ContactPose a,ContactPose b,ContactWork& work) const override {
        ++work.cad_patch_queries;
        const auto& p=*planet_;const auto& s=*target_;
        const int cols=static_cast<int>(indices_.size());
        std::vector<ContactRegion> field(cols*p.levels);
        const double co=std::cos(b.angle),si=std::sin(b.angle);
        for (int i=0;i<cols;++i) {
            const double ex=co*ux_[i]+si*uz_[i],ez=-si*ux_[i]+co*uz_[i];
            for (int j=0;j<p.levels;++j) {
                const double rp=p.radius[j*p.count+indices_[i]];
                const double x=cb_[0]-ca_[0]+rp*ex,z=cb_[2]-ca_[2]+rp*ez;
                const double r=std::hypot(x,z);
                if (ring_ ? r<=s.rmin : r>=s.rmax) continue;
                double theta=std::atan2(-z,x)-a.angle;
                if (ring_) {
                    const double cell=turn/(64*16);
                    const int low=std::ceil((bearing_-2*turn/64)/cell-.171);
                    const int high=std::ceil((bearing_+2*turn/64)/cell-.171);
                    const double relative=bearing_+std::remainder(theta-bearing_,turn);
                    if (relative<(low+.171)*cell || relative>(high+.171)*cell) continue;
                }
                theta-=turn*std::floor(theta/turn);
                const double col=theta/s.da;
                const int k=static_cast<int>(std::floor(col))%s.count;
                const double u=col-std::floor(col),rt=s.interp(j,k,u);
                const double inward=ring_?r-rt:rt-r;
                if (inward<=0) continue;
                const double angular=(s.radius[j*s.count+(k+1)%s.count]-s.radius[j*s.count+k])/(s.da*r);
                const int below=std::max(0,j-1),above=std::min(s.levels-1,j+1);
                const double axial=(s.interp(above,k,u)-s.interp(below,k,u))/((above-below)*s.dz);
                const double norm=std::sqrt(1+angular*angular+axial*axial);
                const Vec normal=scale(Vec{(x-angular*z)/r,-axial,(z+angular*x)/r},(ring_?-1.:1.)/norm);
                const double depth=inward/norm;
                const Vec point{ca_[0]+x,p.bottom+j*p.dz,ca_[2]+z};
                field[j*cols+i]={add(point,scale(normal,.5*depth)),normal,depth};
            }
        }
        std::vector<ContactRegion> result;
        std::vector<int> stack;
        const auto visit=[&](int ix) {
            if (field[ix].depth_m>0) {field[ix].depth_m=-field[ix].depth_m;stack.push_back(ix);}
        };
        for (int ix=0;ix<static_cast<int>(field.size());++ix) {
            if (field[ix].depth_m<=0) continue;
            ContactRegion best{};
            visit(ix);
            while (!stack.empty()) {
                const int h=stack.back(); stack.pop_back();
                if (-field[h].depth_m>best.depth_m) {best=field[h];best.depth_m=-best.depth_m;}
                if (h%cols>0) visit(h-1);
                if (h%cols+1<cols) visit(h+1);
                if (h>=cols) visit(h-cols);
                if (h+cols<static_cast<int>(field.size())) visit(h+cols);
            }
            result.push_back(best);
        }
        return result;
    }
};
}
