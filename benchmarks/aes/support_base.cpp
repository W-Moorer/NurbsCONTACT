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
constexpr double mass = 120., stiffness = 1.8e6, duration = .12, pulse_duration = .045;
const Vec inertia{3.204, 4.996, 6.4};
struct Pad {
    Vec center;
    double curvature;
    std::vector<UVPoint> outline;
};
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
    for (size_t i = 0; inside && i < p.outline.size(); ++i) {
        const auto x = p.outline[i], y = p.outline[(i + 1) % p.outline.size()];
        inside = (y[0] - x[0]) * (free[1] - x[1]) >= (y[1] - x[1]) * (free[0] - x[0]);
    }
    if (inside)
        return {free, -1, 0, dot3(n, point(p, free))};
    for (size_t i = 0; i < p.outline.size(); ++i) {
        const auto x = p.outline[i], y = p.outline[(i + 1) % p.outline.size()];
        const double dx = y[0] - x[0], dy = y[1] - x[1];
        double f =
            a > 0 ? std::clamp(((free[0] - x[0]) * dx + (free[1] - x[1]) * dy) / (dx * dx + dy * dy), 0., 1.)
                  : 0.;
        consider({x[0] + f * dx, x[1] + f * dy}, int(i), f);
    }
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
        inside = inside &&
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

struct Triangle {
    // X(s,t) = O + U s + V t + A s² + B st + C t² on the unit simplex.
    Vec o, u, v, a, b, c;
};
UVPoint average(UVPoint a, UVPoint b) { return {(a[0] + b[0]) * .5, (a[1] + b[1]) * .5}; }
Triangle compile_triangle(const Pad &p, UVPoint i, UVPoint j, UVPoint k) {
    auto local = [&](UVPoint uv) -> Vec {
        return {uv[0], uv[1], p.curvature * (uv[0] * uv[0] + uv[1] * uv[1])};
    };
    auto o = local(i), r = sub(local(j), o), s = sub(local(k), o);
    auto ij = sub(local(average(i, j)), o), ik = sub(local(average(i, k)), o),
         jk = sub(local(average(j, k)), o);
    auto a = scale(sub(r, scale(ij, 2)), 2), c = scale(sub(s, scale(ik, 2)), 2);
    auto u = sub(r, a), v = sub(s, c);
    auto b = sub(sub(scale(jk, 4), scale(add(u, v), 2)), add(a, c));
    return {o, u, v, a, b, c};
}
struct Minimum {
    Vec point;
    double value;
};
Minimum triangle_min(const Triangle &tri, Vec n) {
    double u = dot3(tri.u, n), v = dot3(tri.v, n), a = dot3(tri.a, n), b = dot3(tri.b, n), c = dot3(tri.c, n);
    double s = 0, t = 0, val = 0;
    auto candidate = [&](double x, double y) {
        double z = x * (u + a * x + b * y) + y * (v + c * y);
        if (z < val) {
            s = x;
            t = y;
            val = z;
        }
    };
    auto edge = [&](double x, double y, double dx, double dy) {
        double qa = a * dx * dx + b * dx * dy + c * dy * dy,
               qb = (u + 2 * a * x + b * y) * dx + (v + b * x + 2 * c * y) * dy;
        double h = qa > 0 ? std::clamp(-qb / (2 * qa), 0., 1.) : (qa + qb < 0 ? 1. : 0.);
        candidate(x + h * dx, y + h * dy);
    };
    double det = 4 * a * c - b * b;
    if (a > 0 && det > 0) {
        double x = (b * v - 2 * c * u) / det, y = (b * u - 2 * a * v) / det;
        if (x >= 0 && y >= 0 && x + y <= 1) {
            s = x;
            t = y;
            val = x * (u + a * x + b * y) + y * (v + c * y);
        } else {
            edge(0, 0, 1, 0);
            edge(0, 0, 0, 1);
            edge(1, 0, -1, 1);
        }
    } else {
        edge(0, 0, 1, 0);
        edge(0, 0, 0, 1);
        edge(1, 0, -1, 1);
    }
    return {add(tri.o, add(scale(add(tri.u, add(scale(tri.a, s), scale(tri.b, t))), s),
                           scale(add(tri.v, scale(tri.c, t)), t))),
            dot3(tri.o, n) + val};
}
struct Geometry {
    std::array<Pad, 4> pads;
    std::array<std::vector<Triangle>, 4> elements;
    bool p2;
    mutable size_t minima{}, triangle_tests{};
    Geometry(bool use_p2, double gap, double arm, int side, std::string shape) : p2(use_p2) {
        double g = mass * 9.81, r = g * .18 / (2 * (.135 + .18)), f = g - 2 * r;
        std::array<Vec, 4> centers{{{-.205, -.135, -.18 - r / stiffness},
                                    {.205, -.135, -.18 - r / stiffness},
                                    {0, .18, -.18 - f / stiffness},
                                    {side * arm, .120, -.18 + gap}}};
        for (size_t i = 0; i < 4; ++i) {
            const double h = .006, a = 30., xmin = (i == 3 && shape != "face") ? .0007 : -h,
                         ymin = (i == 3 && shape == "vertex") ? .0006 : -h;
            centers[i][2] -= a * (std::pow(std::max(xmin, 0.), 2) + std::pow(std::max(ymin, 0.), 2));
            pads[i] = {centers[i], a, {{xmin, ymin}, {h, ymin}, {h, .003}, {.003, h}, {xmin, h}}};
            if (p2) {
                const auto &poly = pads[i].outline;
                for (size_t j = 1; j + 1 < poly.size(); ++j)
                    elements[i].push_back(compile_triangle(pads[i], poly[0], poly[j], poly[j + 1]));
            }
        }
    }
    Vec witness(size_t i, Vec n) const {
        ++minima;
        if (!p2)
            return point(pads[i], minimum(pads[i], n).uv);
        Minimum best{{}, infinity};
        for (const auto &tri : elements[i]) {
            ++triangle_tests;
            auto w = triangle_min(tri, n);
            if (w.value < best.value)
                best = w;
        }
        return add(pads[i].center, best.point);
    }
};
struct Query final : PairRegionQuery {
    const Geometry &geo;
    explicit Query(const Geometry &g) : geo(g) {}
    std::vector<ContactRegion> regions(ContactPose, ContactPose b, ContactWork &) const override {
        std::vector<ContactRegion> out;
        const auto n = b.inverse_rotate({0, 0, 1});
        for (size_t i = 0; i < 4; ++i) {
            auto x = b.point(geo.witness(i, n));
            if (x[2] < 0)
                out.push_back({{x[0], x[1], 0}, {0, 0, 1}, -x[2]});
        }
        return out;
    }
    SurfaceTransition transition(ContactPose, ContactPose, ContactPose, ContactPose, double) const override {
        throw std::logic_error("event policy requires the corrected Hermite pose");
    }
};
struct Sample {
    std::array<double, 4> gap, normal;
    Vec moment{}, floor_moment{};
    double pitch{}, tilt{}, total{};
    int incidence{};
};
struct Driver {
    Geometry geo;
    FreeRigidBody free{0, inertia, {0, 0, 0}};
    std::vector<ContactBodyState> bodies{2};
    std::vector<ContactPair> pairs;
    ContactWork work;
    bool guarded;
    double event_width, active_step;
    std::ostream *trace;
    size_t cuts{}, checks{}, bounds{}, accepted{};
    double peak_stop{}, peak_tilt{}, peak_my{}, stop_impulse{}, min_primary = infinity;
    Vec impulse{}, floor_impulse{};
    std::vector<double> events;
    std::vector<int> incidence;
    struct Terminal {
        double lo, hi;
        size_t pad;
        int feature;
    };
    std::vector<Terminal> terminal;
    Driver(bool p2, double gap, double arm, int side, std::string shape, bool mode, double width, double active,
           std::ostream *out)
        : geo(p2, gap, arm, side, shape), guarded(mode), event_width(width), active_step(active), trace(out) {
        for (auto &b : bodies)
            b.derivative.resize(7);
        ContactPair pair{};
        pair.a = 0;
        pair.b = 1;
        pair.material = {stiffness, 1, 0, 0, .001, .02};
        pair.regions = std::make_shared<Query>(geo);
        pairs.push_back(pair);
    }
    Forces force(const Vector &q, const Vector &v, double t) {
        Forces f{Vector(7), Vector(49), Vector(49)};
        free.kinematics(q, {}, bodies[1]);
        if (!add_contact_forces(&f, bodies, pairs, v, work))
            throw std::runtime_error("contact force");
        double pulse =
            t < pulse_duration ? std::pow(std::sin(3.14159265358979323846 * t / pulse_duration), 2) : 0;
        f.value[0] += 17 * pulse;
        f.value[1] -= 11 * pulse;
        f.value[2] -= mass * 9.81;
        const Vec torque = scale({9, 65, 2}, pulse);
        for (size_t j = 3; j < 7; ++j)
            f.value[j] += dot3(torque, bodies[1].derivative[j].angular);
        free.apply_euler_equations(q, v, f);
        return f;
    }
    Sample sample(const State &s) {
        free.kinematics(s.q, {}, bodies[1]);
        const auto &pose = bodies[1].pose;
        Vec n = pose.inverse_rotate({0, 0, 1});
        Sample o{};
        o.pitch = std::asin(std::clamp(-n[0], -1., 1.));
        o.tilt = std::atan2(std::hypot(n[0], n[1]), n[2]);
        for (size_t i = 0; i < 4; ++i) {
            Vec w = geo.witness(i, n), arm = pose.rotate(w), x = add(pose.origin, arm);
            o.gap[i] = x[2];
            o.normal[i] = stiffness * std::max(-x[2], 0.);
            o.total += o.normal[i];
            Vec load{0, 0, o.normal[i]};
            o.moment = add(o.moment, cross3(arm, load));
            o.floor_moment = sub(o.floor_moment, cross3(x, load));
            if (i == 3) {
                const auto &pad = geo.pads[i];
                UVPoint uv{w[0] - pad.center[0], w[1] - pad.center[1]};
                for (size_t j = 0; j < pad.outline.size(); ++j) {
                    auto l = pad.outline[j], r = pad.outline[(j + 1) % pad.outline.size()];
                    double dx = r[0] - l[0], dy = r[1] - l[1];
                    if (std::abs(dx * (uv[1] - l[1]) - dy * (uv[0] - l[0])) < 1e-10 * std::hypot(dx, dy))
                        ++o.incidence;
                }
            }
        }
        return o;
    }
    void record(double t, const Sample &o) {
        *trace << t << ',' << o.gap[3] << ',' << o.normal[0] << ',' << o.normal[1] << ',' << o.normal[2] << ','
               << o.normal[3] << ',' << o.total << ',' << o.pitch << ',' << o.tilt << ',' << o.moment[1]
               << '\n';
    }
    std::optional<double> check(const State &a, const State &b) {
        double dt = b.time - a.time;
        if (guarded) {
            ++checks;
            const auto f = enclose_free_trial(a, b)({a.time, b.time});
            bool cut = false;
            for (size_t i = 0; i < 4; ++i) {
                ++bounds;
                const auto h = height(geo.pads[i], f);
                if (h.contains(0) && dt <= event_width) {
                    // All three manufactured variants use axis trims at their lower corner.
                    // Bound the untrimmed station on the full candidate; the chamfer
                    // begins at +3 mm in either coordinate.
                    int feature = -1;
                    if (f.axes[2][2].lo > 0) {
                        auto x = -f.axes[0][2] / (2 * geo.pads[i].curvature * f.axes[2][2]);
                        auto y = -f.axes[1][2] / (2 * geo.pads[i].curvature * f.axes[2][2]);
                        auto lower = geo.pads[i].outline.front();
                        if (x.hi < .003 && y.hi < .003 && (x.hi < lower[0] || x.lo > lower[0]) &&
                            (y.hi < lower[1] || y.lo > lower[1]))
                            feature = int(x.hi < lower[0]) + int(y.hi < lower[1]);
                    }
                    terminal.push_back({a.time, b.time, i, feature});
                }
                cut = cut || (dt > event_width && h.contains(0)) || (i == 3 && h.lo < 0 && dt > active_step);
            }
            if (cut) {
                ++cuts;
                return .5;
            }
        }
        auto l = sample(a), r = sample(b);
        if (trace) {
            if (!accepted)
                record(a.time, l);
            record(b.time, r);
        }
        ++accepted;
        for (auto s : {&l, &r}) {
            peak_stop = std::max(peak_stop, s->normal[3]);
            peak_tilt = std::max(peak_tilt, s->tilt);
            peak_my = std::max(peak_my, std::abs(s->moment[1]));
            for (int i = 0; i < 3; ++i)
                min_primary = std::min(min_primary, s->normal[i]);
        }
        if ((l.gap[3] < 0) != (r.gap[3] < 0)) {
            events.push_back(a.time + dt * l.gap[3] / (l.gap[3] - r.gap[3]));
            incidence.push_back(r.incidence);
        }
        impulse = add(impulse, scale(add(l.moment, r.moment), dt / 2));
        floor_impulse = add(floor_impulse, scale(add(l.floor_moment, r.floor_moment), dt / 2));
        stop_impulse += (l.normal[3] + r.normal[3]) * dt / 2;
        return {};
    }
};
double seconds(auto start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}
void array(std::ostream &out, const auto &a) {
    out << '[';
    bool comma = false;
    for (auto x : a) {
        if (comma)
            out << ',';
        out << x;
        comma = true;
    }
    out << ']';
}
void audit_geometry() {
    size_t comparisons = 0;
    double max_value = 0, max_witness = 0;
    for (auto trim : {"face", "edge", "vertex"}) {
        Geometry cad(false, 65e-6, .26, 1, trim), p2(true, 65e-6, .26, 1, trim);
        for (int x = -18; x <= 18; ++x)
            for (int y = -18; y <= 18; ++y) {
                // Offset the grid to avoid equal minima and aim across all trim features.
                Vec direction{.042 * (x + .137), .043 * (y + .213), 1};
                Vec n = scale(direction, 1. / length(direction));
                for (size_t i = 0; i < 4; ++i) {
                    auto a = cad.witness(i, n), b = p2.witness(i, n);
                    max_value = std::max(max_value, std::abs(dot3(sub(a, b), n)));
                    max_witness = std::max(max_witness, length(sub(a, b)));
                    ++comparisons;
                }
            }
    }
    if (max_value > 1e-12 || max_witness > 1e-11)
        throw std::runtime_error("curved-triangle geometry audit failed");
    std::cout << std::setprecision(17) << "{\"queries\":" << comparisons
              << ",\"max_height_difference_m\":" << max_value << ",\"max_witness_difference_m\":" << max_witness
              << "}\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--geometry-audit") {
            audit_geometry();
            return 0;
        }
        if (argc != 10 && argc != 11)
            throw std::invalid_argument("nc_support_base cad|p2 event|uniform gap_m arm_m side "
                                        "face|edge|vertex macrosteps active_step_s event_width_s [trace.csv]");
        std::string rep = argv[1], policy = argv[2], trim = argv[6];
        double gap = std::stod(argv[3]), arm = std::stod(argv[4]), active = std::stod(argv[8]),
               width = std::stod(argv[9]);
        int side = std::stoi(argv[5]), steps = std::stoi(argv[7]);
        if ((rep != "cad" && rep != "p2") || (policy != "event" && policy != "uniform") ||
            (trim != "face" && trim != "edge" && trim != "vertex") ||
            !(gap > 0 && arm > 0 && steps > 0 && active >= width && width > 0 && std::abs(side) == 1))
            throw std::invalid_argument("invalid study parameters");
        std::ofstream trace;
        if (argc == 11) {
            trace.exceptions(std::ios::badbit | std::ios::failbit);
            trace.open(argv[10]);
            trace << std::setprecision(17)
                  << "time_s,stop_gap_m,foot_A_N,foot_B_N,foot_C_N,stop_N,total_N,pitch_rad,tilt_rad,body_My_"
                     "Nm\n";
        }
        auto start = std::chrono::steady_clock::now();
        Driver d(rep == "p2", gap, arm, side, trim, policy == "event", width, active,
                 argc == 11 ? &trace : nullptr);
        HhtOptions o;
        o.alpha = 0;
        o.nonsymmetric_tangent = true;
        o.absolute_tolerance = 1e-7;
        o.relative_tolerance = 1e-10;
        o.max_subdivisions = 18;
        Hht engine(
            {mass, mass, mass, 1, 1, 1, 1},
            [&](const Vector &q, const Vector &v, double t) { return d.force(q, v, t); }, o, {}, {}, {},
            [&](const State &a, const State &b) { return d.check(a, b); });
        double setup = seconds(start);
        start = std::chrono::steady_clock::now();
        State s = engine.initialize({0, 0, .18, 1, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0});
        HhtStats stats;
        for (int i = 0; i < steps; ++i) {
            engine.step(s, duration / steps, stats);
            d.free.normalize(s);
        }
        double online = seconds(start);
        std::cout << std::setprecision(17) << "{\"setup_s\":" << setup << ",\"online_s\":" << online
                  << ",\"peak_stop_N\":" << d.peak_stop << ",\"min_primary_N\":" << d.min_primary
                  << ",\"peak_tilt_rad\":" << d.peak_tilt << ",\"peak_abs_My_Nm\":" << d.peak_my
                  << ",\"stop_impulse_Ns\":" << d.stop_impulse << ",\"accepted\":" << d.accepted
                  << ",\"trial_cuts\":" << d.cuts << ",\"guard_checks\":" << d.checks
                  << ",\"interval_pad_bounds\":" << d.bounds << ",\"force_evaluations\":" << stats.evaluations
                  << ",\"newton_iterations\":" << stats.newton_iterations << ",\"pad_minima\":" << d.geo.minima
                  << ",\"triangle_tests\":" << d.geo.triangle_tests << ",\"body_impulse_Nms\":";
        array(std::cout, d.impulse);
        std::cout << ",\"floor_impulse_Nms\":";
        array(std::cout, d.floor_impulse);
        std::cout << ",\"events_s\":";
        array(std::cout, d.events);
        std::cout << ",\"incidence\":";
        array(std::cout, d.incidence);
        std::cout << ",\"terminal_q\":";
        array(std::cout, s.q);
        std::cout << ",\"terminal_candidates\":[";
        bool first = true;
        for (auto t : d.terminal) {
            if (!first)
                std::cout << ',';
            first = false;
            std::cout << '[' << t.lo << ',' << t.hi << ',' << t.pad << ',' << t.feature << ']';
        }
        std::cout << "]}\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
