#include "nurbscontact/surface_impulse.hpp"

#include <algorithm>
#include <numbers>
#include <numeric>
#include <string>

namespace nc::dynamics {
namespace {
// Contact coordinates are tangent 1, tangent 2, normal.
struct Block {
    std::size_t pair;
    ContactRegion region;
    std::array<Vec,3> axes;
    std::array<Vector,3> jacobian, response;
    Vec bias{}, reg{}, metric{}, impulse{};
    std::array<Vec,3> mobility{};
    double mu{}, free_normal_speed{}, impact_speed{};
};

double product(const Vector& a,const Vector& b) {
    return std::inner_product(a.begin(),a.end(),b.begin(),0.);
}

std::array<Vec,3> frame(Vec n) {
    // Pick the coordinate axis least parallel to the surface normal.
    std::size_t k=0;
    for (std::size_t i=1;i<3;++i) if (std::abs(n[i])<std::abs(n[k])) k=i;
    Vec axis{};
    axis[k]=1;
    const auto t=cross3(n,axis);
    const auto u=scale(t,1./length(t));
    return {u,cross3(n,u),n};
}

Vec project_cone(Vec y,Vec metric,double mu) {
    const double r=std::hypot(y[0],y[1]);
    if (r<=mu*y[2] && y[2]>=0) return y;
    const double normal=(metric[2]*y[2]+mu*metric[0]*r)/(metric[2]+mu*mu*metric[0]);
    if (normal<=0) return {};
    const double s=r>0 ? mu*normal/r : 0.;
    return {s*y[0],s*y[1],normal};
}

// Four-generator friction pyramid. The tangential maximum-dissipation LP is
// equivalently characterized by projection onto |p1| + |p2| <= mu * pn.
Vec project_pyramid(Vec y,double mu) {
    const double n=std::max(0.,y[2]),radius=mu*n;
    const double a=std::abs(y[0]),b=std::abs(y[1]);
    const double threshold=std::max({0.,(a+b-radius)*.5,std::max(a,b)-radius});
    return {std::copysign(std::max(0.,a-threshold),y[0]),
            std::copysign(std::max(0.,b-threshold),y[1]),n};
}

// Solve the local unilateral normal multiplier and the tangential
// maximum-dissipation problem in its physical 2D mass metric.
Vec multiplier_step(const Block& b,Vec gradient) {
    const auto& w=b.mobility;
    const double n=std::max(0.,b.impulse[2]-gradient[2]/w[2][2]);
    const double radius=b.mu*n;
    if (radius==0) return {0,0,n};
    Vec rhs{};
    for (int k=0;k<2;++k)
        rhs[k]=w[k][0]*b.impulse[0]+w[k][1]*b.impulse[1]-gradient[k]-w[k][2]*(n-b.impulse[2]);
    // The disk multiplier shifts both eigenvalues of the tangential metric.
    const double angle=.5*std::atan2(2*w[0][1],w[0][0]-w[1][1]);
    const double c=std::cos(angle),s=std::sin(angle);
    const double p=c*rhs[0]+s*rhs[1],q=-s*rhs[0]+c*rhs[1];
    const double center=.5*(w[0][0]+w[1][1]),spread=.5*std::hypot(w[0][0]-w[1][1],2*w[0][1]);
    const double a=center+spread,d=std::max(0.,center-spread);
    const auto component=[](double v,double diag) {
        return diag>0 ? v/diag : v==0 ? 0. : std::copysign(std::numeric_limits<double>::infinity(),v);
    };
    double x=component(p,a),y=component(q,d);
    if (std::hypot(x,y)>radius) {
        double lo=0.,hi=std::hypot(p,q)/radius;
        for (int i=0;i<60;++i) {
            const double mid=std::midpoint(lo,hi);
            if (std::hypot(component(p,a+mid),component(q,d+mid))>radius) lo=mid;
            else hi=mid;
        }
        x=component(p,a+hi); y=component(q,d+hi);
    }
    return {c*x-s*y,s*x+c*y,n};
}

Vec proposal(const Block& block,const Vector& dv,ImpulseLaw law) {
    Vec y,gradient;
    for (int i=0;i<3;++i) {
        gradient[i]=block.bias[i]+product(block.jacobian[i],dv)+block.reg[i]*block.impulse[i];
        y[i]=block.impulse[i]-gradient[i]/block.metric[i];
    }
    if (law==ImpulseLaw::sap) return project_cone(y,block.metric,block.mu);
    if (law==ImpulseLaw::lcp) return project_pyramid(y,block.mu);
    if (law==ImpulseLaw::lagrange) return multiplier_step(block,gradient);
    if (law==ImpulseLaw::soccp) {
        // De Saxce's modified normal velocity gives the non-associated
        // Coulomb law as complementarity with the dual of the friction cone.
        y[2]-=block.mu*std::hypot(gradient[0],gradient[1])/block.metric[2];
        return project_cone(y,block.metric,block.mu);
    }
    // Signorini min-map and maximum dissipation on the circular disk.
    const double n=std::max(0.,y[2]);
    const double r=std::hypot(y[0],y[1]);
    const double s=r>0 ? std::min(1.,block.mu*n/r) : 1.;
    return {s*y[0],s*y[1],n};
}

double natural_residual(const std::vector<Block>& blocks,const Vector& dv,ImpulseLaw law) {
    double residual=0.;
    for (const auto& block:blocks) {
        if (!block.metric[0]) continue;
        // Check the underlying disk KKT conditions for the multiplier methods.
        const auto check=law==ImpulseLaw::lagrange ? ImpulseLaw::ncp : law;
        const auto diff=sub(proposal(block,dv,check),block.impulse);
        for (int k=0;k<3;++k) {
            const double error=std::abs(diff[k])*block.metric[k];
            if (!std::isfinite(error)) throw UnresolvedContact("nonfinite impulse residual");
            residual=std::max(residual,error);
        }
    }
    return residual;
}

void solve_blocks(std::vector<Block>& blocks,SurfaceImpulseResult& result,ImpulseLaw law,double tol) {
    auto& dv=result.velocity_change;
    for (unsigned sweep=0;sweep<4000;++sweep) {
        for (auto& block:blocks) {
            if (!block.metric[0]) continue;
            const Vec proposed=proposal(block,dv,law);
            for (int k=0;k<3;++k)
                for (std::size_t j=0;j<dv.size();++j)
                    dv[j]+=block.response[k][j]*(proposed[k]-block.impulse[k]);
            block.impulse=proposed;
        }
        ++result.iterations;
        result.residual_m_s=natural_residual(blocks,dv,law);
        if (result.residual_m_s<=tol) return;
    }
    throw UnresolvedContact("contact impulse iteration did not converge");
}

struct SupportVertex { double x,y; std::size_t site; };
double turn(SupportVertex a,SupportVertex b,SupportVertex c) {
    return (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
}
using SupportWeights=std::vector<std::pair<std::size_t,double>>;

// Coordinates are relative to the required line of action. Find the origin
// in a vertex, segment or triangle of the projected contact footprint.
SupportWeights support_weights(std::vector<SupportVertex> points) {
    const SupportVertex origin{};
    std::sort(points.begin(),points.end(),[](auto a,auto b) {
        return a.x!=b.x ? a.x<b.x : a.y<b.y;
    });
    points.erase(std::unique(points.begin(),points.end(),[](auto a,auto b){return a.x==b.x && a.y==b.y;}),points.end());
    std::vector<SupportVertex> hull;
    auto append=[&](SupportVertex v,std::size_t start) {
        while (hull.size()>=start+2 && turn(hull[hull.size()-2],hull.back(),v)<=0) hull.pop_back();
        hull.push_back(v);
    };
    for (auto p:points) append(p,0);
    const auto start=hull.size()-1;
    for (auto it=points.rbegin()+1;it!=points.rend();++it) append(*it,start);
    if (hull.size()>1) hull.pop_back();
    double radius=0;
    for (auto p:hull) radius=std::max(radius,std::hypot(p.x,p.y));
    const double eps=1e-12*std::max(radius,1e-9);
    for (auto p:hull) if (std::hypot(p.x,p.y)<=eps) return {{p.site,1.}};
    for (std::size_t i=0;i<hull.size();++i) {
        auto a=hull[i],b=hull[(i+1)%hull.size()];
        const double dx=b.x-a.x,dy=b.y-a.y,s=dx*dx+dy*dy;
        if (s==0) continue;
        const double t=std::clamp(-(a.x*dx+a.y*dy)/s,0.,1.);
        if (std::hypot(a.x+t*dx,a.y+t*dy)<=eps) return {{a.site,1-t},{b.site,t}};
    }
    for (std::size_t i=2;i<hull.size();++i) {
        auto a=hull[0],b=hull[i-1],c=hull[i];
        const double area=turn(a,b,c);
        if (area<=0) continue;
        const double wa=turn(b,c,origin)/area,wb=turn(c,a,origin)/area,wc=turn(a,b,origin)/area;
        if (std::min({wa,wb,wc})>=0) return {{a.site,wa},{b.site,wb},{c.site,wc}};
    }
    return {};
}

bool predict_patch(std::vector<Block>& blocks,SurfaceImpulseResult& result,ImpulseLaw law,double tol,
                   const PatchImpulseBody& free,const ContactPair& pair,const ContactBodyState& a,
                   const ContactBodyState& b,const Vector& velocity,ContactWork& work) {
    if (blocks.size()<2 || !(free.mass>0) || (free.body!=pair.a && free.body!=pair.b)) return false;
    const auto& support=free.body==pair.a ? b : a;
    for (const auto& twist:support.derivative)
        if (squared(twist.angular)>0 || squared(twist.linear)>0) return false;
    const auto& dynamic=free.body==pair.a ? a : b;
    Vec dw=sub(a.prescribed.angular,b.prescribed.angular); // desired change of B-minus-A angular velocity
    for (std::size_t j=0;j<velocity.size();++j)
        dw=add(dw,scale(sub(a.derivative[j].angular,b.derivative[j].angular),velocity[j]));
    const auto& first=blocks.front();
    Vec incident{};
    constexpr double predictor_speed_tol=1e-6;
    for (std::size_t i=0;i<blocks.size();++i) {
        const auto& block=blocks[i];
        if (block.pair!=first.pair || length(sub(block.region.normal,first.region.normal))>1e-7) return false;
        const Vec arm=sub(block.region.point,free.world_center);
        if (free.prior_relative_spin && length(arm)*(*free.prior_relative_spin)>predictor_speed_tol) {
            ++work.impulse_patch_spin_rejects;
            return false;
        }
        Vec value=cross3(dw,arm);
        for (int k=0;k<3;++k) value=add(value,scale(block.axes[k],block.bias[k]));
        if (i==0) incident=value;
        else if (length(sub(value,incident))>predictor_speed_tol) return false;
    }
    const auto n=first.region.normal;
    const double vn=dot3(incident,n),normal=-free.mass*vn;
    if (!(normal>0)) return false;
    Vec tangent=scale(sub(incident,scale(n,vn)),-free.mass);
    const double required=length(tangent),limit=first.mu*normal;
    if (free.prior_relative_spin && limit-required<=free.mass*predictor_speed_tol) {
        ++work.impulse_patch_slip_rejects;
        return false;
    }
    if (required>limit) tangent=scale(tangent,limit/required);
    const Vec force=add(scale(n,normal),tangent);
    const auto local=dynamic.pose.inverse_rotate(dw);
    const auto& I=free.inertia;
    const Vec moment=dynamic.pose.rotate({dot3(I[0],local),dot3(I[1],local),dot3(I[2],local)});
    const auto axes=frame(scale(force,1/length(force)));
    const double yaw_couple=required<limit ? dot3(force,moment)/normal : 0.;
    const Vec carried=sub(moment,scale(n,yaw_couple));
    const Vec line=scale(cross3(force,carried),1/squared(force));
    std::vector<SupportVertex> footprint;
    for (std::size_t i=0;i<blocks.size();++i) {
        const Vec r=sub(sub(blocks[i].region.point,free.world_center),line);
        footprint.push_back({dot3(r,axes[0]),dot3(r,axes[1]),i});
    }
    const auto weights=support_weights(std::move(footprint));
    if (weights.empty()) { ++work.impulse_patch_moment_rejects; return false; }
    // A sticking patch can supply a free yaw couple: an equal and opposite
    // tangential impulse at two sites, with unchanged total linear impulse.
    // The original disk law and moment are checked after this correction.
    std::vector<Vec> impulses;
    for (auto [i,w]:weights) impulses.push_back(scale(force,w));
    if (yaw_couple!=0 && weights.size()>1) {
        double best=0.;
        std::size_t first_site=0,second_site=0;
        Vec axis{};
        for (std::size_t i=0;i<weights.size();++i) for (std::size_t j=0;j<i;++j) {
            auto arm=sub(blocks[weights[i].first].region.point,blocks[weights[j].first].region.point);
            const auto direction=cross3(n,arm);
            const double score=squared(direction)*std::min(weights[i].second,weights[j].second);
            if (score>best) { best=score; axis=direction; first_site=i; second_site=j; }
        }
        if (best>0) {
            auto couple=scale(axis,yaw_couple/squared(axis));
            impulses[first_site]=add(impulses[first_site],couple);
            impulses[second_site]=sub(impulses[second_site],couple);
        }
    }
    Vec realized{};
    for (std::size_t j=0;j<weights.size();++j)
        realized=add(realized,cross3(sub(blocks[weights[j].first].region.point,free.world_center),impulses[j]));
    double moment_scale=length(moment);
    for (auto [i,w]:weights)
        moment_scale+=w*length(sub(blocks[i].region.point,free.world_center))*length(force);
    if (length(sub(moment,realized))>1e-10*std::max(moment_scale,1e-20)) {
        ++work.impulse_patch_moment_rejects;
        return false;
    }
    Vector dv(velocity.size());
    for (std::size_t s=0;s<weights.size();++s) {
        auto& block=blocks[weights[s].first];
        for (int k=0;k<3;++k) {
            block.impulse[k]=dot3(impulses[s],block.axes[k]);
            for (std::size_t j=0;j<dv.size();++j) dv[j]+=block.impulse[k]*block.response[k][j];
        }
    }
    const auto residual=natural_residual(blocks,dv,law);
    if (residual>tol) {
        for (auto [i,w]:weights) blocks[i].impulse={};
        ++work.impulse_patch_residual_rejects;
        return false;
    }
    result.velocity_change=std::move(dv);
    result.residual_m_s=residual;
    ++work.impulse_patch_accepts;
    for (auto [i,w]:weights) if (w>0) ++work.impulse_patch_sites;
    return true;
}

// Project onto the Coulomb cone in the R metric and differentiate the impulse
// w.r.t. minus contact velocity. Contact coordinates are (t1,t2,n).
struct SapProjection {
    Vec impulse{};
    std::array<Vec,3> hessian{};
};
SapProjection sap_projection(const Block& b,Vec velocity) {
    SapProjection p;
    const double rt=b.reg[0],rn=b.reg[2],mu=b.mu;
    if (mu==0) {
        if (velocity[2]<0) {p.impulse[2]=-velocity[2]/rn; p.hessian[2][2]=1/rn;}
        return p;
    }
    const Vec y{-velocity[0]/rt,-velocity[1]/rt,-velocity[2]/rn};
    p.impulse=project_cone(y,b.reg,mu);
    if (p.impulse[2]<=0) return p;
    const double r=std::hypot(y[0],y[1]);
    if (r<=mu*y[2]) {
        for (int i=0;i<3;++i) p.hessian[i][i]=1/b.reg[i];
        return p;
    }
    const double den=rn+mu*mu*rt;
    const Vec direction{mu*y[0]/r,mu*y[1]/r,1};
    for (int i=0;i<3;++i) for (int j=0;j<3;++j) p.hessian[i][j]=direction[i]*direction[j]/den;
    const Vec perpendicular{-y[1]/r,y[0]/r,0};
    for (int i=0;i<2;++i) for (int j=0;j<2;++j)
        p.hessian[i][j]+=mu*p.impulse[2]/(rt*r)*perpendicular[i]*perpendicular[j];
    return p;
}
void axpy(Vector& target,double factor,const Vector& x) {
    for (std::size_t i=0;i<x.size();++i) target[i]+=factor*x[i];
}
struct SapEvaluation {
    double cost{};
    Vector gradient;
    std::vector<SapProjection> contacts;
};
SapEvaluation sap_evaluate(const std::vector<Block>& blocks,const Vector& momentum,const Vector& dv) {
    SapEvaluation e{.5*product(momentum,dv),momentum,{}};
    for (const auto& b:blocks) {
        if (b.reg[0]==0) {e.contacts.push_back({b.impulse,{}}); continue;}
        Vec vc=b.bias;
        for (int k=0;k<3;++k) vc[k]+=product(b.jacobian[k],dv);
        const auto p=sap_projection(b,vc);
        for (int k=0;k<3;++k) {
            e.cost+=.5*b.reg[k]*p.impulse[k]*p.impulse[k];
            axpy(e.gradient,-p.impulse[k],b.jacobian[k]);
        }
        e.contacts.push_back(p);
    }
    return e;
}

// The velocity Hessian is M + J' G J. Carry the momentum and velocity
// direction together so the same inverse-mass operator supports coupled bodies.
Vector sap_newton_momentum(const std::vector<Block>& blocks,const SapEvaluation& e,const InverseMass& inverse) {
    Vector r=e.gradient;
    for (double& v:r) v=-v;
    Vector z=inverse(r),p=r,step(r.size());
    double rz=product(r,z);
    const double stop=1e-22*rz;
    for (std::size_t it=0;it<2*r.size()+2 && rz>stop;++it) {
        Vector hz=p;
        for (std::size_t b=0;b<blocks.size();++b) {
            const auto& jac=blocks[b].jacobian;
            Vec jz{product(jac[0],z),product(jac[1],z),product(jac[2],z)};
            for (int k=0;k<3;++k) axpy(hz,dot3(e.contacts[b].hessian[k],jz),jac[k]);
        }
        const double curvature=product(z,hz);
        if (!(curvature>0)) throw UnresolvedContact("SAP velocity Hessian has nonpositive curvature");
        const double alpha=rz/curvature;
        axpy(step,alpha,p);
        axpy(r,-alpha,hz);
        Vector next=inverse(r);
        const double norm=product(r,next);
        if (norm<=stop) break;
        const double beta=norm/rz;
        for (std::size_t i=0;i<r.size();++i) {p[i]=r[i]+beta*p[i]; z[i]=next[i]+beta*z[i];}
        rz=norm;
    }
    return step;
}
void solve_sap(std::vector<Block>& blocks,SurfaceImpulseResult& result,const InverseMass& inverse,double tol) {
    Vector momentum(result.velocity_change.size()),dv(momentum);
    auto e=sap_evaluate(blocks,momentum,dv);
    for (unsigned it=0;it<100;++it) {
        // Verify the cone fixed point after reconstructing the actual momentum
        // transfer. This also handles contacts with zero dynamic mobility.
        Vector response(dv.size());
        for (std::size_t b=0;b<blocks.size();++b) {
            blocks[b].impulse=e.contacts[b].impulse;
            for (int k=0;k<3;++k) axpy(response,blocks[b].impulse[k],blocks[b].response[k]);
        }
        result.residual_m_s=natural_residual(blocks,response,ImpulseLaw::sap);
        if (result.residual_m_s<=tol) {result.velocity_change=std::move(response); return;}
        const auto dp=sap_newton_momentum(blocks,e,inverse);
        const auto direction=inverse(dp);
        const double slope=product(e.gradient,direction);
        if (!(slope<0)) throw UnresolvedContact("SAP Newton direction is not descending");
        bool accepted=false;
        for (double a=1;a>=1./65536;a*=.5) {
            auto next_m=momentum,next_v=dv;
            axpy(next_m,a,dp); axpy(next_v,a,direction);
            auto next=sap_evaluate(blocks,next_m,next_v);
            const double roundoff=8*std::numeric_limits<double>::epsilon()*std::abs(e.cost);
            if (next.cost<=e.cost+1e-4*a*slope+roundoff) {
                momentum=std::move(next_m); dv=std::move(next_v); e=std::move(next); accepted=true; break;
            }
        }
        ++result.iterations;
        if (!accepted) throw UnresolvedContact("SAP cost line search failed");
    }
    throw UnresolvedContact("SAP velocity Newton solve did not converge");
}

void augmented_solve(std::vector<Block>& blocks,SurfaceImpulseResult& result,double tol) {
    // A proximal dual solve is the unilateral normal augmented-Lagrangian
    // update p_next = max(0, p_old - rho*w_next). Use the disk update for
    // friction. Remove the proximal term before checking physical residuals.
    std::vector<Vec> original;
    for (const auto& b:blocks) original.push_back(b.bias);
    for (unsigned outer=0;outer<500;++outer) {
        for (std::size_t i=0;i<blocks.size();++i) {
            auto& b=blocks[i];
            const double inverse_rho=.25*b.metric[0];
            b.reg.fill(inverse_rho);
            b.metric=add(b.metric,b.reg);
            b.bias=sub(original[i],scale(b.impulse,inverse_rho));
        }
        solve_blocks(blocks,result,ImpulseLaw::ncp,.125*tol);
        for (std::size_t i=0;i<blocks.size();++i) {
            auto& b=blocks[i];
            b.metric=sub(b.metric,b.reg);
            b.reg={};
            b.bias=original[i];
        }
        result.residual_m_s=natural_residual(blocks,result.velocity_change,ImpulseLaw::ncp);
        if (result.residual_m_s<=tol) return;
    }
    throw UnresolvedContact("augmented contact multiplier iteration did not converge");
}
}

std::string_view impulse_law_name(ImpulseLaw law) {
    switch (law) {
    case ImpulseLaw::sap: return "sap";
    case ImpulseLaw::lcp: return "lcp";
    case ImpulseLaw::ncp: return "ncp";
    case ImpulseLaw::soccp: return "soccp";
    case ImpulseLaw::lagrange: return "lagrange";
    case ImpulseLaw::augmented_lagrange: return "augmented-lagrange";
    }
    throw std::invalid_argument("unknown impulse law");
}
ImpulseLaw parse_impulse_law(std::string_view name) {
    for (const auto law:{ImpulseLaw::sap,ImpulseLaw::lcp,ImpulseLaw::ncp,ImpulseLaw::soccp,
                         ImpulseLaw::lagrange,ImpulseLaw::augmented_lagrange})
        if (name==impulse_law_name(law)) return law;
    throw std::invalid_argument("unknown surface contact solver");
}

SurfaceImpulseResult surface_impulses(ImpulseLaw law,std::span<const ContactBodyState> bodies,
        std::span<const ContactPair> pairs,const Vector& velocity,double h,
        const InverseMass& inverse_mass,ContactWork& work,std::span<const ContactSample> previous,
        const PatchImpulseBody* patch_body) {
    if (!(std::isfinite(h) && h>0)) throw std::invalid_argument("invalid impulse step duration");
    if (!previous.empty() && previous.size()!=pairs.size()) throw std::invalid_argument("invalid impact history");
    SurfaceImpulseResult result{Vector(velocity.size()),std::vector<ContactSample>(pairs.size())};
    std::vector<Block> blocks;
    double tolerance=1e-9;
    for (std::size_t i=0;i<pairs.size();++i) {
        const auto& pair=pairs[i];
        if (!pair.regions) throw std::invalid_argument("impulse solver requires a surface contact method");
        ++work.pairs;
        const auto& a=bodies[pair.a];
        const auto& b=bodies[pair.b];
        const auto regions=pair.regions->regions(a.pose,b.pose,work);
        if (regions.empty()) ++work.culled;
        if (law==ImpulseLaw::sap && regions.size()>1 && pair.material.approach_floor>0)
            throw std::runtime_error("incidence-dependent SAP damping needs per-region impact histories");
        for (const auto& region:regions) {
            if (!(region.depth_m>0 && region.depth_m<=pair.material.maximum_depth))
                throw UnresolvedContact("predicted overlap "+std::to_string(region.depth_m*1e6)+
                    " um outside the range (0, "+std::to_string(pair.material.maximum_depth*1e6)+
                    "] um for contact pair "+std::to_string(i));
            Block block{};
            block.pair=i;
            block.region=region;
            block.axes=frame(region.normal);
            block.mu=pair.material.friction;
            const Vec ra=sub(region.point,a.pose.origin),rb=sub(region.point,b.pose.origin);
            const auto prescribed=sub(b.prescribed.at(rb),a.prescribed.at(ra));
            Vec diagonal{};
            for (int k=0;k<3;++k) {
                auto& row=block.jacobian[k];
                for (std::size_t j=0;j<velocity.size();++j)
                    row.push_back(dot3(block.axes[k],sub(b.derivative[j].at(rb),a.derivative[j].at(ra))));
                block.response[k]=inverse_mass(row);
                if (block.response[k].size()!=velocity.size()) throw std::invalid_argument("inverse mass dimension mismatch");
                diagonal[k]=product(row,block.response[k]);
                block.bias[k]=dot3(block.axes[k],prescribed)+product(row,velocity);
            }
            block.free_normal_speed=block.bias[2];
            if (law==ImpulseLaw::lagrange)
                for (int k=0;k<3;++k) for (int j=0;j<3;++j)
                    block.mobility[k][j]=product(block.jacobian[k],block.response[j]);
            // A block Lipschitz bound for J M^-1 J^T. Each block uses its
            // latest neighbors' velocities during the projected sweep.
            const double bound=diagonal[0]+diagonal[1]+diagonal[2];
            if (law==ImpulseLaw::sap) {
                const auto& m=pair.material;
                const double power=std::pow(region.depth_m,m.exponent-1);
                const double k=m.exponent*m.stiffness*power;
                double tau=m.rate*std::sqrt(power)/k;
                if (m.approach_floor>0) {
                    const bool held=!previous.empty() && previous[i].gap<0 && previous[i].impact_speed>0;
                    block.impact_speed=held ? previous[i].impact_speed : std::max(m.approach_floor,-block.free_normal_speed);
                    tau=region.depth_m*m.impact_dissipation/(m.exponent*block.impact_speed);
                }
                const double rms=length(diagonal)/std::sqrt(3.);
                const double rt=1e-3*std::max(.5*(diagonal[0]+diagonal[1]),rms);
                const double rn=std::max(std::max(diagonal[2],rms)/(4*std::numbers::pi*std::numbers::pi),
                                         1./(h*k*(h+tau)));
                block.reg={rt,rt,rn};
                // Linearize k0*d^p at the predicted depth. Its elastic
                // load divided by tangent stiffness is d/p.
                block.bias[2]=(tau*block.free_normal_speed-region.depth_m/m.exponent)/(h+tau);
            } else {
                block.bias[2]=-region.depth_m/h;
                if (!(diagonal[2]>0)) throw UnresolvedContact("prescribed penetration has no dynamic normal mobility");
            }
            for (int k=0;k<3;++k) block.metric[k]=bound+block.reg[k];
            if (bound==0 && law==ImpulseLaw::sap) {
                // With no dynamic mobility the regularized cone has an
                // explicit solution in the zero tangential regularization limit.
                const double speed=std::hypot(block.bias[0],block.bias[1]);
                const double gn=std::max(0.,(block.mu*speed-block.bias[2])/block.reg[2]);
                const double factor=speed>0 ? -block.mu*gn/speed : 0.;
                block.impulse={factor*block.bias[0],factor*block.bias[1],gn};
            }
            if (!std::isfinite(length(block.bias)) || !std::isfinite(length(block.metric)))
                throw UnresolvedContact("nonfinite contact coefficients");
            tolerance=std::max(tolerance,1e-9*(1+length(block.bias)));
            blocks.push_back(std::move(block));
        }
    }
    auto& dv=result.velocity_change;
    result.regions=blocks.size();
    if (!blocks.empty()) {
        if (law==ImpulseLaw::sap) solve_sap(blocks,result,inverse_mass,tolerance);
        else if (law==ImpulseLaw::augmented_lagrange) augmented_solve(blocks,result,tolerance);
        else {
            bool accepted=false;
            if (patch_body && (law==ImpulseLaw::soccp || law==ImpulseLaw::ncp)) {
                const auto& pair=pairs[blocks.front().pair];
                accepted=predict_patch(blocks,result,law,tolerance,*patch_body,pair,bodies[pair.a],
                                       bodies[pair.b],velocity,work);
                if (!accepted) ++work.impulse_patch_fallbacks;
            }
            if (!accepted) solve_blocks(blocks,result,law,tolerance);
        }
    }
    for (const auto& block:blocks) {
        auto& contact=result.contacts[block.pair];
        const double change=product(block.jacobian[2],dv);
        const double gap=-block.region.depth_m+h*change;
        if (!contact.resolved || gap<contact.gap) {
            contact.gap=gap;
            contact.gap_rate=block.free_normal_speed+change;
            contact.impact_speed=block.impact_speed;
            contact.witness_a=contact.witness_b=block.region.point;
        }
        contact.resolved=true;
        contact.normal_force+=block.impulse[2]/h;
        for (int k=0;k<2;++k) contact.friction=add(contact.friction,scale(block.axes[k],block.impulse[k]/h));
    }
    return result;
}
} // namespace nc::dynamics
