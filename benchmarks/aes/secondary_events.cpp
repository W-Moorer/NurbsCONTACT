#include "nurbscontact/secondary_contact.hpp"
#include "nurbscontact/secondary_contact_profile.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <string>

using namespace nc;
using namespace nc::dynamics;

namespace {
constexpr double unit = 0x1p-20, ridge = 0x1p-10;
constexpr double stiffness = 1e6, mass = 10, applied = 150*unit*stiffness;
constexpr double duration = .054, initial_speed = .020;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) { return std::chrono::duration<double>(Clock::now()-start).count(); }

RuledProfileSpan span(double x, double minimum) {
    return {x-.03125, x+.03125, {ridge, 2*minimum-ridge, ridge}};
}

// Interpolate the exact same source graph at all six Lagrange nodes.
// Both backends can prepare their one-dimensional sufficient geometry.
std::array<ProfileTriangle, 2> triangles(const RuledProfileSpan& s) {
    const double y = .015625;
    const std::array<Vec,4> corners{{{s.left,-y,ridge},{s.right,-y,ridge},{s.right,y,ridge},{s.left,y,ridge}}};
    std::array<ProfileTriangle,2> out;
    const std::array<std::array<int,3>,2> index{{{0,1,2},{0,2,3}}};
    for (int i=0; i<2; ++i) {
        auto& t = out[i];
        for (int j=0; j<3; ++j) t[j] = corners[index[i][j]];
        for (int j=0; j<3; ++j) {
            const auto& a = t[j];
            const auto& b = t[(j+1)%3];
            const double x = std::midpoint(a[0],b[0]), u = (x-s.left)/(s.right-s.left);
            const auto& z = s.height;
            const double h = std::lerp(std::lerp(z[0],z[1],u), std::lerp(z[1],z[2],u),u);
            t[3+j] = {x,std::midpoint(a[1],b[1]),h};
        }
    }
    return out;
}

struct Loads { double force, tangent, moment, moment_tangent, left, right; };
struct Scene {
    std::vector<ContactBodyState> bodies = std::vector<ContactBodyState>(3);
    std::vector<ContactPair> pairs;
    std::vector<double> levels;
    ContactWork work;
    explicit Scene(bool p2) {
        for (auto& body : bodies) body.derivative.resize(2);
        bodies[2].derivative[0].linear = {0,0,-1};
        bodies[2].derivative[1].angular = {0,1,0};
        for (std::vector<RuledProfileSpan> face : {
            std::vector{span(-.53125,-80*unit),span(-.46875,38*unit)},
            std::vector{span(.53125,-70*unit)}}) {
            if (p2) for (auto& s : face) s = compiled_triangle_strip(triangles(s));
            auto profile = std::make_shared<RuledProfileContact>(std::move(face));
            levels.insert(levels.end(), profile->levels().begin(), profile->levels().end());
            ContactPair pair{};
            pair.a = pairs.size(); pair.b = 2;
            pair.material = {stiffness,1,0,0,.01,.002};
            pair.regions = profile;
            pair.share_penalty_stiffness = true;
            pairs.push_back(std::move(pair));
        }
        std::sort(levels.begin(),levels.end());
        levels.erase(std::unique(levels.begin(),levels.end()),levels.end());
    }

    Loads at(double q) {
        bodies[2].pose.origin[2] = -q;
        Forces f{Vector(2),Vector(4),Vector(4)};
        std::vector<ContactSample> reactions;
        if (!add_contact_forces(&f,bodies,pairs,Vector(2),work,&reactions))
            throw std::runtime_error("failed shared load assembly");
        return {applied+f.value[0], f.stiffness[0], f.value[1], -f.stiffness[2],
                reactions[0].normal_force, reactions[1].normal_force};
    }
};

// In this manufactured control every visited sublevel component is a
// complete symmetric well. Its centroid is fixed, so its wrench is affine
// in closure. The modal continuation is valid until the next critical level.
struct Motion {
    double equilibrium, c, s, w, moment_eq, moment_slope, left_eq, right_eq;
    double q(double t) const { return equilibrium + c*std::cos(w*t) + s*std::sin(w*t); }
    double v(double t) const { return w*(s*std::cos(w*t) - c*std::sin(w*t)); }
    Interval range(Interval t) const {
        const auto sc = sin_cos(Interval(w)*t);
        return Interval(equilibrium) + Interval(c)*sc.cos + Interval(s)*sc.sin;
    }
    Interval velocity(Interval t) const {
        const auto sc = sin_cos(Interval(w)*t);
        return Interval(w)*(Interval(s)*sc.cos - Interval(c)*sc.sin);
    }
    double moment(double t) const { return moment_eq + moment_slope*(q(t)-equilibrium); }
    double impulse(double t) const {
        return moment_eq*t + (moment_slope/w)*(c*std::sin(w*t) + 2*s*std::pow(std::sin(.5*w*t),2));
    }
};

Motion continuation(Scene& scene, double q, double v, bool at_event) {
    // A one-sided probe picks the correct active region set. Limit its
    // displacement to one quarter of the distance to any other level.
    double probe = q;
    if (at_event) {
        double delta = 1e-9;
        for (double level : scene.levels) if (q != level) delta = std::min(delta,.25*std::abs(q-level));
        probe += std::copysign(delta,v);
    }
    const auto l = scene.at(probe);
    if (!(l.tangent > 0)) throw std::runtime_error("modal control needs persistent support");
    const double equilibrium = probe + l.force/l.tangent;
    const double w = std::sqrt(l.tangent/mass);
    return {equilibrium,q-equilibrium,v/w,w,l.moment+l.moment_tangent*(equilibrium-probe),l.moment_tangent,
            l.left+stiffness*(equilibrium-probe),l.right+stiffness*(equilibrium-probe)};
}

struct Segment { double start, length; Motion motion; };
struct Event { double time, halfwidth, level; int direction; };
struct Run {
    std::vector<Segment> segments;
    std::vector<Event> events;
    std::size_t nodes{}, sweeps{}, rejected{}, hidden{}, corrections{};
    double impulse{}, peak{}, minimum{infinity}, maximum{-infinity};
};

void record(Run& run, double start, double length, const Motion& motion) {
    run.segments.push_back({start,length,motion});
    run.impulse += motion.impulse(length);
    const auto sample = [&](double t) {
        const double m = motion.moment(t);
        run.minimum = std::min(run.minimum,m);
        run.maximum = std::max(run.maximum,m);
        run.peak = std::max(run.peak,std::abs(m));
    };
    sample(0); sample(length);
    // The signed moment is affine in q on this branch.
    const double phi = std::atan2(motion.s,motion.c);
    const auto pi = std::numbers::pi;
    const int first = static_cast<int>(std::ceil(-phi/pi));
    const int last = static_cast<int>(std::floor((length*motion.w-phi)/pi));
    for (int j=first; j<=last; ++j) sample((phi+j*pi)/motion.w);
}

Run integrate(Scene& scene, double macro, double tol, bool swept) {
    Run run;
    double q = 0, v = initial_speed, time = 0;
    bool at_event = false;
    for (int step=1; time < duration; ++step) {
        const double proposed = step*macro;
        const double end = (up(proposed) >= duration) ? duration : proposed;
        while (time < end) {
            const double h = end-time;
            const auto motion = continuation(scene,q,v,at_event);
            if (at_event) ++run.corrections;
            std::optional<FeatureTimeWindow> next;
            if (swept) {
                const auto sweep = isolate_secondary_contact(scene.levels.size(), {0,h}, tol, 8192,
                    [&](std::size_t i, Interval t){ return motion.range(t)-Interval(scene.levels[i]); });
                ++run.sweeps;
                run.nodes += sweep.bounds_evaluated;
                if (!sweep.complete) throw std::runtime_error("sweep budget exhausted");
                for (const auto& window : sweep.possible) {
                    const auto t = window.time;
                    const double level = scene.levels[window.feature];
                    if (motion.velocity(t).contains(0)) throw std::runtime_error("unresolved grazing window");
                    // A strictly monotone bracket touching the known initial
                    // zero can contain just that root.
                    if (t.lo == 0 && at_event && q == level) continue;
                    const Interval lo = motion.range(t.lo)-Interval(level), hi = motion.range(t.hi)-Interval(level);
                    if ((lo.hi < 0 && hi.hi < 0) || (lo.lo > 0 && hi.lo > 0)) continue;
                    if (lo.contains(0) || hi.contains(0))
                        throw std::runtime_error("indeterminate event bracket endpoint");
                    next = window;
                    break;
                }
            }
            if (!next) {
                record(run,time,h,motion);
                q = motion.q(h); v = motion.v(h); time = end;
                at_event = false;
                continue;
            }
            const double dt = next->time.center(), level = scene.levels[next->feature];
            if (!(dt>0)) throw std::runtime_error("unresolved zero-time event");
            if ((q-level)*(motion.q(h)-level)>0) ++run.hidden;
            ++run.rejected;
            record(run,time,dt,motion);
            time += dt; q = level; v = motion.v(dt); at_event = true;
            run.events.push_back({time,.5*next->time.width(),level,v>0 ? 1 : -1});
        }
    }
    return run;
}

struct Pulse { double entry, release, peak, impulse; std::size_t nodes; };
Pulse pulse_control(double tolerance) {
    const auto parab = [](std::size_t, Interval t) {
        const auto x = t - Interval(.005);
        return Interval(2e-6)-Interval(2)*square(x);
    };
    const auto pulse = isolate_secondary_contact(1,{0,.01},tolerance,1000,parab);
    if (!pulse.complete || pulse.possible.size()!=2) throw std::runtime_error("interior pulse was lost");
    const double a=pulse.possible[0].time.center(), b=pulse.possible[1].time.center();
    const auto delta = [](double t) {
        const double depth=std::max(0.,2e-6-2*std::pow(t-.005,2));
        return (180+1e6*.05*depth)/3-90;
    };
    return {a,b,std::max(std::abs(delta(a)),std::abs(delta(b))),
        (b-a)*(delta(a)+4*delta(std::midpoint(a,b))+delta(b))/6,pulse.bounds_evaluated};
}

void self_test() {
    const auto pulse=pulse_control(1e-11);
    if (std::abs(pulse.entry-.004)>1e-11 || std::abs(pulse.release-.006)>1e-11 ||
        std::abs(pulse.peak-30)>1e-8 || std::abs(pulse.impulse+.05995555555555556)>1e-9)
        throw std::runtime_error("pulse reference mismatch");
    const auto budget = isolate_secondary_contact(1,{0,.01},1e-11,2,
        [](std::size_t,Interval t){return Interval(2e-6)-Interval(2)*square(t-Interval(.005));});
    if (budget.complete) throw std::runtime_error("exhausted sweep silently passed");
    const auto tangent = isolate_secondary_contact(1,{0,1},1e-6,1000,
        [](std::size_t,Interval t){return square(t-Interval(.31));});
    if (!tangent.complete || tangent.possible.empty() || !tangent.possible[0].time.contains(.31))
        throw std::runtime_error("tangency was lost");
    const auto persistent = isolate_secondary_contact(1,{0,1},1e-6,1,[](std::size_t,Interval){return Interval(0);});
    if (!persistent.complete || persistent.possible[0].time.width()!=1) throw std::runtime_error("persistent zero lost");
    auto bad = triangles(span(0,0));
    bad[1][3][2] += 1e-10;
    bool refused = false;
    try { (void)compiled_triangle_strip(bad); } catch (const std::invalid_argument&) { refused = true; }
    if (!refused) throw std::runtime_error("non-extruded P2 accepted");
    // The parameter seam passes through the bottom of a single well.
    // Subdivision of that physical region must preserve its centroid chord.
    RuledProfileContact split({{-1,0,{1,0,0}}, {0,1,{0,0,1}}});
    ContactPose shoe{};
    ContactWork work;
    shoe.origin[2] = -.25;
    auto connected = split.regions({},shoe,work);
    if (connected.size()!=1 || std::abs(connected[0].point[0])>1e-13 ||
        std::abs(connected[0].depth_m-.25)>1e-13) throw std::runtime_error("split component wrench");
    // At a zero-depth ridge the positive sublevel set has two components.
    // It becomes a single interval once the entire ridge is submerged.
    RuledProfileContact ridge_face({{-1,0,{1,-1,1}}, {0,1,{1,-1,1}}});
    shoe.origin[2] = -1;
    if (ridge_face.regions({},shoe,work).size()!=2) throw std::runtime_error("zero-depth ridge merged");
    shoe.origin[2] = -1.1;
    if (ridge_face.regions({},shoe,work).size()!=1) throw std::runtime_error("submerged ridge split");
    for (bool p2 : {false,true}) {
        Scene scene(p2);
        if (scene.levels != std::vector{-80*unit,-70*unit,38*unit,ridge}) throw std::runtime_error("critical heights");
        for (int i=-44; i<=65; ++i) {
            const double q = (i+.25)*1e-6;
            const bool third = q>38*unit;
            const double left = stiffness*(q+80*unit)/(1+int(third));
            const double extra = third ? .5*stiffness*(q-38*unit) : 0;
            const double right = stiffness*(q+70*unit);
            const auto l = scene.at(q);
            if (std::abs(applied-left-extra-right-l.force)>1e-9 ||
                std::abs(.53125*(left-right)+.46875*extra-l.moment)>1e-9)
                throw std::runtime_error("spatial wrench mismatch");
        }
        auto r = integrate(scene,.009,1e-9,true);
        if (r.hidden==0 || r.events.size()<4 || r.events.size()!=r.corrections)
            throw std::runtime_error("closed-loop event recovery");
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc==2 && std::string(argv[1])=="--self-test") { self_test(); return 0; }
        if (argc==2 && std::string(argv[1])=="--pulse") {
            const auto p=pulse_control(1e-10);
            std::cout<<std::setprecision(17)<<"{\"entry_s\":"<<p.entry<<",\"release_s\":"<<p.release
                <<",\"peak_change_Nm\":"<<p.peak<<",\"impulse_change_Nms\":"<<p.impulse
                <<",\"feature_bounds\":"<<p.nodes<<"}\n";
            return 0;
        }
        if (argc!=6) throw std::invalid_argument("usage: nc_secondary_events cad|p2|endpoint macro_s tolerance_s summary.json trace.csv");
        const std::string mode = argv[1];
        if (mode!="cad" && mode!="p2" && mode!="endpoint") throw std::invalid_argument("unknown backend");
        const double macro = std::stod(argv[2]), tol = std::stod(argv[3]);
        if (!(macro>=1e-7 && macro<=duration && tol>0 && tol<=macro))
            throw std::invalid_argument("invalid step or tolerance");
        const auto before = Clock::now();
        Scene scene(mode=="p2");
        const double prepare = elapsed(before);
        const auto online = Clock::now();
        const auto r = integrate(scene,macro,tol,mode!="endpoint");
        const double runtime = elapsed(online);
        const auto visits = scene.work.native_nodes;
        std::vector<double> warm_times;
        for (int rep=0;rep<9;++rep) {
            const auto t=Clock::now();
            const auto repeated=integrate(scene,macro,tol,mode!="endpoint");
            warm_times.push_back(elapsed(t));
            if (repeated.impulse!=r.impulse) throw std::runtime_error("nonrepeatable event run");
        }
        std::ofstream file(argv[4]), trace(argv[5]);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        trace.exceptions(std::ios::failbit | std::ios::badbit);
        file << std::setprecision(17) << "{\"mode\":\"" << mode << "\",\"macro_s\":" << macro
             << ",\"time_tolerance_s\":" << tol << ",\"prepare_s\":" << prepare << ",\"online_s\":" << runtime
             << ",\"sweep_calls\":" << r.sweeps << ",\"feature_bounds\":" << r.nodes
             << ",\"spatial_span_queries\":" << visits << ",\"rejected_trial_continuations\":" << r.rejected
             << ",\"corrected_continuations\":" << r.corrections << ",\"hidden_in_trial_interior\":" << r.hidden
             << ",\"accepted_substeps\":" << r.segments.size() << ",\"peak_abs_moment_Nm\":" << r.peak
             << ",\"min_moment_Nm\":" << r.minimum << ",\"max_moment_Nm\":" << r.maximum
             << ",\"angular_impulse_Nms\":" << r.impulse << ",\"warm_online_s\":[";
        for (std::size_t i=0;i<warm_times.size();++i) { if (i) file<<','; file<<warm_times[i]; }
        file << "],\"events\":[";
        for (std::size_t i=0;i<r.events.size();++i) {
            const auto& e=r.events[i];
            if (i) file << ',';
            file << "{\"time_s\":" << e.time << ",\"bracket_radius_s\":" << e.halfwidth
                 << ",\"level_m\":" << e.level << ",\"direction\":" << e.direction << "}";
        }
        file << "]}\n";
        trace << "time_s,closure_m,velocity_m_s,moment_Nm,left_force_N,right_force_N\n" << std::setprecision(17);
        std::size_t j=0;
        for (int i=0;i<=540;++i) {
            const double t=duration*i/540;
            while (j+1<r.segments.size() && t>=r.segments[j+1].start) ++j;
            const auto& segment=r.segments[j];
            const double h=t-segment.start;
            const auto& m=segment.motion;
            const double dq=m.q(h)-m.equilibrium;
            trace<<t<<','<<m.q(h)<<','<<m.v(h)<<','<<m.moment(h)<<','
                 <<m.left_eq+stiffness*dq<<','<<m.right_eq+stiffness*dq<<'\n';
        }
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
