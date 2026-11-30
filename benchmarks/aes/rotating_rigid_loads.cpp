#include "nurbscontact/compiled_part.hpp"
#include "nurbscontact/free_pose_path.hpp"
#include "nurbscontact/free_rigid.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

using namespace nc;
using namespace nc::dynamics;
using stratified::Frame;
namespace {
using UVPoint = std::array<double, 2>;
constexpr double mass = 20, stiffness = 140000;
const Vec inertia{.051, .068, .089};
struct Pad {
    Vec center;
    double curvature;
    std::vector<UVPoint> outline;
};
const std::vector<Pad> pads{
    {{0, 0, -.0545}, 40, {{-.004, -.004}, {.004, -.004}, {.004, .004}, {-.004, .004}}},
    {{.035, .001, -.05245},
     48,
     {{-.003, -.0035}, {.0038, -.0035}, {.0038, .001}, {.001, .0035}, {-.003, .0035}}}};

struct Witness {
    UVPoint uv{};
    int edge = -1;
    double fraction{};
    double value = infinity;
};
Vec point(const Pad &p, UVPoint u) {
    return add(p.center, {u[0], u[1], p.curvature * (u[0] * u[0] + u[1] * u[1])});
}
Witness minimum(const Pad &p, Vec n) {
    Witness best;
    auto consider = [&](UVPoint u, int edge, double f) {
        double value = dot3(n, point(p, u));
        if (value < best.value)
            best = {u, edge, f, value};
    };
    const double a = p.curvature * n[2];
    UVPoint free{};
    if (a > 0)
        free = {-n[0] / (2 * a), -n[1] / (2 * a)};
    bool inside = a > 0;
    for (size_t i = 0; i < p.outline.size(); ++i) {
        const auto x = p.outline[i], y = p.outline[(i + 1) % p.outline.size()];
        const double dx = y[0] - x[0], dy = y[1] - x[1];
        inside = inside && dx * (free[1] - x[1]) >= dy * (free[0] - x[0]);
        double f =
            a > 0 ? std::clamp(((free[0] - x[0]) * dx + (free[1] - x[1]) * dy) / (dx * dx + dy * dy), 0., 1.)
                  : 0.;
        consider({x[0] + f * dx, x[1] + f * dy}, int(i), f);
    }
    if (inside)
        consider(free, -1, 0);
    return best;
}

// Primal feasible point and tangent-plane lower bound for the whole convex
// trimmed domain, evaluated in interval arithmetic over the full trial interval.
Interval height(const Pad &p, const Frame &f) {
    IVec n{f.axes[0][2], f.axes[1][2], f.axes[2][2]};
    auto w = minimum(p, midpoint(n));
    std::array<Interval, 2> u{w.uv[0], w.uv[1]};
    bool inside = true;
    for (size_t i = 0; i < p.outline.size() && w.edge < 0; ++i) {
        auto x = p.outline[i], y = p.outline[(i + 1) % p.outline.size()];
        inside =
            inside &&
            (((Interval(y[0]) - x[0]) * (u[1] - x[1]) - (Interval(y[1]) - x[1]) * (u[0] - x[0])).lo >= 0);
    }
    if (!inside) {
        w.edge = 0;
        w.fraction = 0;
    }
    if (w.edge >= 0)
        for (int k = 0; k < 2; ++k) {
            double a = p.outline[w.edge][k], b = p.outline[(w.edge + 1) % p.outline.size()][k];
            u[k] = a + (Interval(b) - a) * w.fraction;
        }
    const Interval base = f.origin[2] + dot(n, exact(p.center)), a = n[2] * p.curvature;
    auto value = [&](Interval x, Interval y) {
        return base + n[0] * x + n[1] * y + a * (square(x) + square(y));
    };
    const auto v = value(u[0], u[1]);
    if (a.lo >= 0) {
        Interval dx = n[0] + 2 * a * u[0], dy = n[1] + 2 * a * u[1];
        double lower = 0;
        for (auto x : p.outline)
            lower = std::min(lower, (dx * (x[0] - u[0]) + dy * (x[1] - u[1])).lo);
        return {(v + lower).lo, v.hi};
    }
    Interval x = p.outline[0][0], y = p.outline[0][1];
    for (auto s : p.outline) {
        x = hull(x, s[0]);
        y = hull(y, s[1]);
    }
    return {value(x, y).lo, v.hi};
}
struct PatchQuery final : PairRegionQuery {
    std::vector<ContactRegion> regions(ContactPose, ContactPose b, ContactWork &) const override {
        std::vector<ContactRegion> out;
        for (const auto &p : pads) {
            auto w = minimum(p, b.inverse_rotate({0, 0, 1}));
            auto pos = b.point(point(p, w.uv));
            if (pos[2] < 0)
                out.push_back({{pos[0], pos[1], 0}, {0, 0, 1}, -pos[2]});
        }
        return out;
    }
    SurfaceTransition transition(ContactPose, ContactPose, ContactPose, ContactPose, double) const override {
        throw std::logic_error("this driver uses the full Hermite trial for contact events");
    }
};
struct Output {
    std::array<double, 2> gaps;
    Vec force{}, moment{}, floor_moment{};
};
struct Driver {
    FreeRigidBody free{0, inertia, {0, 0, 0}};
    std::vector<ContactPair> pairs;
    ContactWork work;
    std::vector<ContactBodyState> bodies{2};
    size_t split{}, hidden{}, checks{}, bounds{}, accepted{};
    double primary_max = -infinity, peak{}, secondary_peak{};
    Vec impulse{}, floor_impulse{};
    std::vector<double> switches;
    bool guard;
    double event_width, active_step;
    bool export_mode{};
    std::ostream *trace{};
    State first_trial_start{}, first_trial_end{};
    Driver(bool enabled, double width, double active)
        : guard(enabled), event_width(width), active_step(active) {
        for (auto &b : bodies)
            b.derivative.resize(7);
        ContactPair p{};
        p.a = 0;
        p.b = 1;
        p.material = {stiffness, 1, 0, 0, .001, .02};
        p.regions = std::make_shared<PatchQuery>();
        pairs.push_back(p);
    }
    Forces force(const Vector &q, const Vector &v) {
        Forces f{Vector(7), Vector(49), Vector(49)};
        free.kinematics(q, {}, bodies[1]);
        if (!add_contact_forces(&f, bodies, pairs, v, work))
            throw std::runtime_error("invalid contact force");
        f.value[0] += .71;
        f.value[1] -= .43;
        f.value[2] -= 9.81 * mass;
        free.apply_euler_equations(q, v, f);
        return f;
    }
    Output sample(const State &s) {
        free.kinematics(s.q, {}, bodies[1]);
        const auto &pose = bodies[1].pose;
        Output o;
        for (size_t i = 0; i < pads.size(); ++i) {
            const auto &p = pads[i];
            auto w = minimum(p, pose.inverse_rotate({0, 0, 1}));
            const Vec x = pose.point(point(p, w.uv));
            o.gaps[i] = x[2];
            const Vec load{0, 0, stiffness * std::max(0., -x[2])};
            o.force = add(o.force, load);
            o.moment = add(o.moment, cross3(sub(x, pose.origin), load));
            o.floor_moment = sub(o.floor_moment, cross3(x, load));
        }
        return o;
    }
    std::optional<double> step_check(const State &a, const State &b) {
        if (export_mode && first_trial_start.q.empty()) {
            first_trial_start = a;
            first_trial_end = b;
        }
        const double dt = b.time - a.time;
        auto left = sample(a), right = sample(b);
        if (guard && dt > event_width) {
            ++checks;
            auto path = enclose_free_trial(a, b);
            auto frame = path({a.time, b.time});
            bool cut = false;
            for (size_t i = 0; i < pads.size(); ++i) {
                ++bounds;
                const auto g = height(pads[i], frame);
                if (g.contains(0)) {
                    cut = true;
                    if (i == 1 && left.gaps[i] > 0 && right.gaps[i] > 0) {
                        const double mid = (a.time + b.time) / 2;
                        if (height(pads[i], path({mid, mid})).hi < 0)
                            ++hidden;
                    }
                }
                if (i == 1 && g.lo < 0 && dt > active_step)
                    cut = true;
            }
            if (cut) {
                ++split;
                return .5;
            }
        }
        // The accepted endpoints of each actual substep supply a common
        // trapezoidal impulse rule for the direct and event policies.
        if (trace) {
            auto record = [&](double t, const Output &s) {
                *trace << t << ',' << stiffness * std::max(0., -s.gaps[1]) << ',' << s.moment[1] << '\n';
            };
            if (!accepted)
                record(a.time, left);
            record(b.time, right);
        }
        ++accepted;
        primary_max = std::max({primary_max, left.gaps[0], right.gaps[0]});
        peak = std::max({peak, std::abs(left.moment[1]), std::abs(right.moment[1])});
        secondary_peak = std::max({secondary_peak, stiffness * std::max(0., -left.gaps[1]),
                                   stiffness * std::max(0., -right.gaps[1])});
        impulse = add(impulse, scale(add(left.moment, right.moment), dt / 2));
        floor_impulse = add(floor_impulse, scale(add(left.floor_moment, right.floor_moment), dt / 2));
        if ((left.gaps[1] < 0) != (right.gaps[1] < 0))
            switches.push_back(a.time + dt * left.gaps[1] / (left.gaps[1] - right.gaps[1]));
        return {};
    }
};
void array(std::ostream &out, const auto &v) {
    out << '[';
    bool comma = false;
    for (auto x : v) {
        if (comma)
            out << ',';
        out << x;
        comma = true;
    }
    out << ']';
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc < 5 || argc > 7)
            throw std::invalid_argument(
                "nc_rotating_rigid_loads steps endpoint|event event_width_s active_step_s [trial_file [trace_csv]]");
        const int steps = std::stoi(argv[1]);
        const std::string mode = argv[2];
        const double event = std::stod(argv[3]), active = std::stod(argv[4]);
        if (steps < 1 || !(event > 0 && active >= event) || (mode != "endpoint" && mode != "event"))
            throw std::invalid_argument("invalid run");
        Driver d(mode == "event", event, active);
        d.export_mode = argc >= 6;
        std::ofstream trace;
        if (argc == 7) {
            trace.exceptions(std::ios::failbit | std::ios::badbit);
            trace.open(argv[6]);
            trace << std::setprecision(17) << "time_s,secondary_N,body_My_Nm\n";
            d.trace = &trace;
        }
        HhtOptions o;
        o.alpha = 0;
        o.nonsymmetric_tangent = true;
        o.absolute_tolerance = 1e-8;
        o.relative_tolerance = 1e-10;
        o.max_subdivisions = 18;
        Hht engine(
            {mass, mass, mass, 1, 1, 1, 1},
            [&](const Vector &q, const Vector &v, double) { return d.force(q, v); }, o, {}, {}, {},
            [&](const State &a, const State &b) { return d.step_check(a, b); });
        ContactPose start{{}, {1, 0, 0}, -.20};
        const auto quat = d.free.initial_attitude(start), rate = d.free.initial_rate(quat, {20, .35, 2.2});
        Vector q{.014, -.008, .05225}, v{.11, -.08, 0};
        q.insert(q.end(), quat.begin(), quat.end());
        v.insert(v.end(), rate.begin(), rate.end());
        auto t0 = std::chrono::steady_clock::now();
        auto s = engine.initialize(q, v);
        HhtStats stats;
        for (int i = 0; i < steps; ++i) {
            engine.step(s, .02 / steps, stats);
            d.free.normalize(s);
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (argc >= 6) {
            std::ofstream out(argv[5]);
            out << std::setprecision(17);
            for (const auto *t : {&d.first_trial_start, &d.first_trial_end}) {
                out << t->time << ' ';
                for (double x : t->q)
                    out << x << ' ';
                for (double x : t->v)
                    out << x << ' ';
                out << '\n';
            }
            if (!out)
                throw std::runtime_error("trial export failed");
        }
        std::cout << std::setprecision(17) << "{\"seconds\":" << seconds << ",\"peak_abs_My_Nm\":" << d.peak
                  << ",\"peak_secondary_N\":" << d.secondary_peak
                  << ",\"max_sampled_primary_gap_m\":" << d.primary_max << ",\"accepted\":" << d.accepted
                  << ",\"guard_splits\":" << d.split << ",\"hidden_trials\":" << d.hidden
                  << ",\"bounds\":" << d.bounds << ",\"newton\":" << stats.newton_iterations
                  << ",\"evaluations\":" << stats.evaluations;
        std::cout << ",\"body_angular_impulse_Nms\":";
        array(std::cout, d.impulse);
        std::cout << ",\"floor_angular_impulse_Nms\":";
        array(std::cout, d.floor_impulse);
        std::cout << ",\"events_s\":";
        array(std::cout, d.switches);
        std::cout << ",\"terminal_q\":";
        array(std::cout, s.q);
        std::cout << ",\"terminal_v\":";
        array(std::cout, s.v);
        std::cout << "}\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
