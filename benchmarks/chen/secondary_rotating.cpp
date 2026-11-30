#include "secondary_rotating_model.hpp"
#include "nurbscontact/stratified_contact.hpp"
#include "config.h"
#include "recBezier.h"
#include "solverTD_margin.h"

namespace {
using namespace rotating;
using Patch = RecQuadBezier;
using Solver = SolverTD<Patch, Patch, RecParamBound, RecParamBound>;
using Clock = std::chrono::steady_clock;
constexpr std::size_t query_nodes = 4096;
double seconds(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

Patch net(Pad p, bool fixed, double left, double right, double low, double high) {
    const std::array<double, 3> ux{left, std::midpoint(left, right), right},
        vy{low, std::midpoint(low, high), high};
    const std::array<double, 3> u2{left * left, left * right, right * right},
        v2{low * low, low * high, high * high};
    Patch patch;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            patch.ctrlp[3 * i + j] = {ux[i], p.y + vy[j], fixed ? 0 : -p.r + curve * (u2[i] + v2[j])};
    return patch;
}

nc::Model source_model(const Patch &p, bool planar) {
    const nc::Rect chart{{0, 1}, {0, 1}};
    if (planar) {
        const auto v = p.ctrlp[0];
        const nc::Plane plane{nc::exact({v.x(), v.y(), 0}),
                              {Interval(p.ctrlp[6].x()) - Interval(v.x()), 0, 0},
                              {0, Interval(p.ctrlp[2].y()) - Interval(v.y()), 0}};
        return {{{plane, chart, 0, 0}}, {{}}, 0};
    }
    nc::BezierSurface s{3, 3, {}, chart};
    for (const auto &v : p.ctrlp)
        s.poles.push_back(nc::homogeneous(nc::exact({v.x(), v.y(), v.z()})));
    return {{{s, chart, 0, 0}}, {{}}, 0};
}

struct Asset {
    Patch fixed, moving;
    nc::stratified::Strata a, b;
    Asset(Pad p, bool stratified, double u0, double u1, double v0, double v1, double x0, double x1)
        : fixed(net(p, true, x0, x1, v0, v1)), moving(net(p, false, u0, u1, v0, v1)) {
        if (stratified) {
            a = nc::stratified::compile(source_model(fixed, true));
            b = nc::stratified::compile(source_model(moving, false));
        }
    }
    Asset(Pad p, bool stratified) : Asset(p, stratified, -extent, extent, -extent, vmax(p), -.030, .030) {}
};

Asset local_asset(Pad p, double a, double b, bool stratified) {
    const auto sc = nc::sin_cos(Interval{std::min(a, b), std::max(a, b)});
    // At first touch/release a convex pad attains its minimum on the
    // trimmed rectangle. Enclose its material coordinates over the whole
    // arc, with a finite neighbourhood for both direct surface solvers.
    const Interval u = sc.sin / (Interval(2 * curve) * sc.cos) + Interval{-.00035, .00035};
    const Interval v{std::max(-extent, edge(p) - .00035), std::min(vmax(p), edge(p) + .00035)};
    const Interval z = Interval(-p.r) + Interval(curve) * (nc::square(u) + nc::square(v));
    const Interval x = u * sc.cos + z * sc.sin;
    return {
        p, stratified, u.lo, u.hi, v.lo, v.hi, std::max(-.030, x.lo - .00035), std::min(.030, x.hi + .00035)};
}
struct Work {
    unsigned posed{}, brackets{}, proposals{}, confirmed{}, fallback{}, fallback_hits{}, negative_rechecks{};
    unsigned strata_calls{}, chen_calls{}, chen_hits{}, caps{}, whole_trial_culls{}, chart_queries{};
    unsigned support_prechecks{}, endpoint_values{}, midpoint_values{}, reflected_releases{}, trig_bounds{};
    std::size_t nodes{}, candidates{}, plane_separated{}, plane_transverse{};
    double max_padding{}, crop_seconds{}, chord_seconds{}, obb_seconds{};
};
struct Hint {
    double t{};
    bool possible{}, unresolved{};
};
Hint chen(const Asset &asset, double a, double b, Work &w, bool cache_rotation) {
    const auto before_chord = Clock::now();
    Patch start, velocity, still;
    double radius = 0, rounding = 0;
    std::array<nc::SinCos, 2> rotations{};
    if (cache_rotation) {
        rotations = {nc::sin_cos(Interval(a)), nc::sin_cos(Interval(b))};
        w.trig_bounds += 2;
    }
    const auto transform = [](Vector3d v, const nc::SinCos &sc) {
        return nc::IVec{Interval(v.x()) * sc.cos + Interval(v.z()) * sc.sin, v.y(),
                        Interval(height) - Interval(v.x()) * sc.sin + Interval(v.z()) * sc.cos};
    };
    for (std::size_t i = 0; i < start.ctrlp.size(); ++i) {
        const auto v = asset.moving.ctrlp[i];
        if (!cache_rotation) w.trig_bounds += 2;
        const auto fa = transform(v, cache_rotation ? rotations[0] : nc::sin_cos(Interval(a)));
        const auto fb = transform(v, cache_rotation ? rotations[1] : nc::sin_cos(Interval(b)));
        const auto l = nc::midpoint(fa), r = nc::midpoint(fb);
        start.ctrlp[i] = {l[0], l[1], l[2]};
        velocity.ctrlp[i] = Vector3d{r[0], r[1], r[2]} - start.ctrlp[i];
        still.ctrlp[i].setZero();
        const auto vel = velocity.ctrlp[i];
        rounding = std::max({rounding, nc::norm(fa - nc::exact(l)).hi,
                             nc::norm(fb - (nc::exact(l) + nc::exact({vel.x(), vel.y(), vel.z()}))).hi});
        radius = std::max(radius, nc::sqrt(nc::square(v.x()) + nc::square(v.z())).hi);
    }
    const double padding =
        (Interval(radius) * nc::square(Interval(b) - Interval(a)) / 8 + Interval(rounding)).hi;
    w.max_padding = std::max(w.max_padding, padding);
    Array2d uv1, uv2;
    std::size_t local = 0;
    ++w.chen_calls;
    w.chord_seconds += seconds(before_chord);
    const auto before_obb = Clock::now();
    const double h = Solver::solveCCD(asset.fixed, still, start, velocity, uv1, uv2, BoundingBoxType::OBB,
                                      .017, 1., padding, &local, query_nodes);
    w.obb_seconds += seconds(before_obb);
    w.nodes += local;
    if (h == -2) {
        ++w.caps;
        return {0, true, true};
    }
    if (h >= 0) {
        ++w.chen_hits;
        return {std::clamp(h, 0., 1.), true, false};
    }
    return {};
}

Hint strata(const Asset &asset, double a, double b, Work &w) {
    nc::Motion m{{0, 0, height}, {}, {0, 1, 0}, a, b - a};
    const auto s = nc::stratified::sweep(asset.a, nc::stratified::rigid_motion(), asset.b,
                                         nc::stratified::rigid_motion(m), {0, 1}, {.125, query_nodes, 4});
    ++w.strata_calls;
    w.nodes += s.visited;
    w.candidates += s.candidates.size();
    w.plane_separated += s.plane_separated;
    w.plane_transverse += s.plane_transverse;
    if (s.budget_exhausted)
        ++w.caps;
    if (s.first_unvisited_pair < asset.a.size() * asset.b.size())
        return {0, true, true};
    if (s.candidates.empty())
        return {};
    double t = 1;
    for (auto &c : s.candidates)
        t = std::min(t, c.time.lo);
    return {t, true, s.budget_exhausted};
}

struct Switch {
    double a;
    unsigned pad;
    bool enter;
};
// Each half of this rotational control is monotone in penetration, as
// dD/dtheta = sin(theta)*[-(r-k*v_edge²)+(1+sec²(theta))/(4*k)].
// This bracket refinement is common to the two general CCD proposal engines.
double locate(const std::string &method, const Asset *asset, Pad p, double from, double to, double tol,
              Work &w) {
    if (method.starts_with("bisection")) {
        // switches() has verified the endpoint signs and strict monotonicity.
        // On both directed half-arcs "from" is open and "to" is loaded.
        const double reciprocal_curvature = 1 / (4 * curve);
        const double cosine_coefficient = p.r - curve * edge(p) * edge(p) - reciprocal_curvature;
        ++w.brackets;
        while (std::abs(to - from) > tol) {
            const double mid = std::midpoint(from, to);
            ++w.midpoint_values;
            bool loaded;
            if (method == "bisection_bound") {
                const Interval sign = penetration(p, Interval(mid));
                if (sign.contains(0.)) throw std::runtime_error("undecidable bisection midpoint sign");
                loaded = sign.lo > 0.;
            } else {
                const double c = std::cos(mid);
                loaded = cosine_coefficient * c + reciprocal_curvature / c > height;
            }
            if (loaded) to = mid;
            else from = mid;
        }
        return std::midpoint(from, to);
    }
    if (method == "feature" || method == "feature_scalar") {
        const auto out = nc::dynamics::isolate_secondary_contact(
            1, {0, 1}, tol / std::abs(to - from), 12000, [&](std::size_t, Interval t) {
                return penetration(p, Interval(from) + (Interval(to) - Interval(from)) * t);
            });
        w.nodes += out.bounds_evaluated;
        if (!out.complete || out.possible.size() != 1)
            throw std::runtime_error("feature sweep unresolved");
        return std::lerp(from, to, out.possible.front().time.center());
    }
    constexpr int parts = 8;
    auto at = [&](double a) {
        ++w.posed;
        return penetration(p, a);
    };
    for (int i = 0; i < parts; ++i) {
        double a = std::lerp(from, to, i / double(parts)), b = std::lerp(from, to, (i + 1) / double(parts));
        const bool official = method.starts_with("chen"), local = method.ends_with("_local");
        std::optional<Asset> cropped;
        if (local) {
            const auto crop_start = Clock::now();
            cropped.emplace(local_asset(p, a, b, !official));
            ++w.chart_queries;
            w.crop_seconds += seconds(crop_start);
        }
        const Asset &common = cropped ? *cropped : *asset;
        const auto h = official ? chen(common, a, b, w, method == "chen_cached_local") : strata(common, a, b, w);
        if (h.possible)
            ++w.proposals;
        if (!h.possible || h.unresolved) {
            // Verify negative and budget-limited results on the actual arc.
            if (h.unresolved)
                ++w.fallback;
            else
                ++w.negative_rechecks;
            if (penetration(p, Interval{std::min(a, b), std::max(a, b)}).hi < 0)
                continue;
        }
        if (at(b) <= 0)
            continue;
        if (at(a) > 0)
            throw std::runtime_error("unverified scan prefix");
        if (!h.possible || h.unresolved)
            ++w.fallback_hits;
        if (h.possible && !h.unresolved) {
            const double proposed = std::lerp(a, b, h.t);
            if (at(proposed) > 0) {
                b = proposed;
                ++w.confirmed;
            } else
                a = proposed;
        }
        ++w.brackets;
        while (std::abs(b - a) > tol) {
            const double mid = std::midpoint(a, b);
            ++w.midpoint_values;
            if (at(mid) > 0)
                b = mid;
            else
                a = mid;
        }
        return std::midpoint(a, b);
    }
    throw std::runtime_error("entry missing");
}

std::vector<Switch> switches(const std::string &method, const std::vector<Asset> &assets, double tolerance,
                             Work &w) {
    std::vector<Switch> result;
    if (method == "endpoint") {
        for (auto p : pads)
            if ((penetration(p, start_angle) > 0) != (penetration(p, start_angle + turn) > 0))
                throw std::runtime_error("endpoint ablation expects identical endpoint sets");
        return result;
    }
    for (unsigned i = 0; i < pads.size(); ++i) {
        const auto p = pads[i];
        ++w.support_prechecks;
        if (penetration(p, Interval{start_angle, start_angle + turn}).lo > 0) {
            ++w.whole_trial_culls;
            continue;
        }
        const double v = edge(p);
        w.endpoint_values += 2;
        const bool signs = method == "bisection_bound"
            ? (penetration(p, Interval(start_angle)).hi < 0 && penetration(p, Interval(0)).lo > 0)
            : (penetration(p, start_angle) < 0 && penetration(p, 0) > 0);
        if ((p.r - curve * v * v) <= (1 + 1 / std::pow(std::cos(start_angle), 2)) / (4 * curve) || !signs)
            throw std::runtime_error("control needs transverse crossing on each half");
        const Asset *asset = assets.empty() ? nullptr : &assets[i];
        const double birth = locate(method, asset, p, start_angle, 0, tolerance, w);
        result.push_back({birth, i, true});
        if (method == "bisection_even") {
            // This fixture has a symmetric arc and an even signed depth,
            // including when the fixed y-edge clips the pad. The ODE still
            // integrates physical time independently at the mirrored release.
            if (start_angle + turn != -start_angle) throw std::runtime_error("asymmetric rotor arc");
            result.push_back({-birth, i, false});
            ++w.reflected_releases;
        } else {
            result.push_back({locate(method, asset, p, start_angle + turn, 0, tolerance, w), i, false});
        }
    }
    std::sort(result.begin(), result.end(), [](auto x, auto y) { return x.a < y.a; });
    return result;
}

using State = std::array<double, 7>; // physical time, angular speed, five impulses
struct Response {
    State state{0, initial_speed};
    std::array<double, 3> peaks{}; // vertical force, norms of both moments
    double min_speed = initial_speed, max_speed = initial_speed;
    std::vector<double> times;
    std::vector<double> sample_times{0.}, sample_speeds{initial_speed};
    unsigned steps{}, loads{};
};
Response advance(const std::vector<Switch> &events, bool free, int steps, const std::vector<Node> &rule) {
    Response r;
    double a = start_angle;
    unsigned active = 1;
    const auto observe = [&](const Load &f) {
        r.peaks[0] = std::max(r.peaks[0], f[0]);
        r.peaks[1] = std::max(r.peaks[1], std::hypot(f[1], f[2]));
        r.peaks[2] = std::max(r.peaks[2], std::hypot(f[3], f[4]));
    };
    // For monotone single-axis rotation, angle is an independent coordinate.
    // Geometry certificates cover the same angular arc after the contact
    // torque changes its time parametrisation. A reversal is rejected.
    const auto rhs = [&](double theta, double omega) {
        if (!(omega > 0))
            throw std::runtime_error("rotation reversed");
        const auto f = wrench(theta, active, rule);
        ++r.loads;
        observe(f);
        r.min_speed = std::min(r.min_speed, omega);
        r.max_speed = std::max(r.max_speed, omega);
        State s{1 / omega, free ? f[2] / (inertia * omega) : 0};
        for (int i = 0; i < 5; ++i)
            s[i + 2] = f[i] / omega;
        return s;
    };
    for (std::size_t i = 0; i <= events.size(); ++i) {
        const double b = i == events.size() ? start_angle + turn : events[i].a;
        const int pieces = std::max(1, static_cast<int>(std::ceil((b - a) / turn * steps)));
        const double h = (b - a) / pieces;
        for (int j = 0; j < pieces; ++j) {
            const double x = a + j * h, v = r.state[1];
            const auto old = r.state;
            const auto x1 = rhs(x, v), x2 = rhs(x + h / 2, v + h * x1[1] / 2);
            const auto x3 = rhs(x + h / 2, v + h * x2[1] / 2), x4 = rhs(x + h, v + h * x3[1]);
            for (int k = 0; k < 7; ++k)
                r.state[k] += h * (x1[k] + 2 * x2[k] + 2 * x3[k] + x4[k]) / 6;
            while (r.sample_times.size() <= 40) {
                const double query = start_angle + turn * r.sample_times.size() / 40.;
                if (query > x + h + 1e-15)
                    break;
                const double f = std::clamp((query - x) / h, 0., 1.), f2 = f * f, f3 = f2 * f;
                const auto interp = [&](int k) {
                    return (1 - 3 * f2 + 2 * f3) * old[k] + (3 * f2 - 2 * f3) * r.state[k] +
                           h * ((f - 2 * f2 + f3) * x1[k] + (f3 - f2) * x4[k]);
                };
                r.sample_times.push_back(interp(0));
                r.sample_speeds.push_back(interp(1));
            }
            ++r.steps;
        }
        if (i != events.size()) {
            r.times.push_back(r.state[0]);
            if (events[i].enter)
                active |= 1u << events[i].pad;
            else
                active &= ~(1u << events[i].pad);
        }
        a = b;
    }
    return r;
}

template <class T> void array(const T &v) {
    std::cout << '[';
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i)
            std::cout << ',';
        std::cout << v[i];
    }
    std::cout << ']';
}
void response(const Response &r) {
    std::cout << "{\"final_time_s\":" << r.state[0] << ",\"final_speed_rad_s\":" << r.state[1]
              << ",\"min_speed_rad_s\":" << r.min_speed << ",\"max_speed_rad_s\":" << r.max_speed
              << ",\"peak_force_N\":" << r.peaks[0] << ",\"peak_rotor_moment_Nm\":" << r.peaks[1]
              << ",\"peak_base_moment_Nm\":" << r.peaks[2] << ",\"rotor_linear_impulse_Ns\":" << r.state[2]
              << ",\"rotor_angular_impulse_Nms\":";
    array(std::array{r.state[3], r.state[4], 0.});
    std::cout << ",\"base_angular_impulse_Nms\":";
    array(std::array{r.state[5], r.state[6], 0.});
    std::cout << ",\"event_times_s\":";
    array(r.times);
    std::cout << ",\"sampled_times_s\":";
    array(r.sample_times);
    std::cout << ",\"sampled_speeds_rad_s\":";
    array(r.sample_speeds);
    std::cout << ",\"accepted_angular_substeps\":" << r.steps << ",\"load_evaluations\":" << r.loads << '}';
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument("usage: nc_secondary_rotating METHOD ANGLE_TOL STEPS REPEATS");
        const std::string method = argv[1];
        const double tolerance = std::stod(argv[2]);
        const int steps = std::stoi(argv[3]), repeats = std::stoi(argv[4]);
        if ((method != "chen" && method != "strata" && method != "chen_local" && method != "strata_local" &&
             method != "feature" && method != "endpoint" && method != "feature_scalar" &&
             method != "bisection" && method != "bisection_bound" &&
             method != "bisection_even" && method != "chen_cached_local") ||
            !(tolerance >= 1e-11 && tolerance < .0001) || steps < 4 || repeats < 1)
            throw std::invalid_argument("invalid run");
        auto start = Clock::now();
        std::vector<Asset> assets;
        if (!method.starts_with("bisection") && method != "feature_scalar" && method != "chen_cached_local")
            for (auto p : pads) assets.emplace_back(p, method == "strata");
        const auto rule = gauss(12);
        const auto prep = seconds(start);
        std::vector<double> detection, loading, free_times, driven_times, total, crop_times, chord_times, obb_times;
        std::vector<Switch> events;
        Response driven, free;
        Work w;
        for (int rep = 0; rep < repeats; ++rep) {
            w = {};
            start = Clock::now();
            events = switches(method, assets, tolerance, w);
            const double det = seconds(start);
            crop_times.push_back(w.crop_seconds);
            chord_times.push_back(w.chord_seconds);
            obb_times.push_back(w.obb_seconds);
            const auto force_start = Clock::now();
            driven = advance(events, false, steps, rule);
            driven_times.push_back(seconds(force_start));
            const auto free_start = Clock::now();
            free = advance(events, true, steps, rule);
            free_times.push_back(seconds(free_start));
            loading.push_back(seconds(force_start));
            detection.push_back(det);
            total.push_back(seconds(start));
        }
        std::cout << std::setprecision(17) << "{\"method\":\"" << method
                  << "\",\"angle_tolerance_rad\":" << tolerance << ",\"nominal_angular_steps\":" << steps
                  << ",\"prepare_s\":" << prep << ",\"detect_s\":";
        array(detection);
        std::cout << ",\"loads_and_dynamics_s\":";
        array(loading);
        std::cout << ",\"total_s\":";
        array(total);
        std::cout << ",\"driven_s\":";
        array(driven_times);
        std::cout << ",\"closed_loop_s\":";
        array(free_times);
        std::cout << ",\"local_chart_s\":"; array(crop_times);
        std::cout << ",\"rotating_chord_s\":"; array(chord_times);
        std::cout << ",\"official_obb_s\":"; array(obb_times);
        std::cout << ",\"whole_arc_depth_bounds\":" << w.support_prechecks
                  << ",\"monotone_endpoint_depths\":" << w.endpoint_values
                  << ",\"bisection_midpoint_depths\":" << w.midpoint_values
                  << ",\"reflected_releases\":" << w.reflected_releases
                  << ",\"endpoint_rotation_bounds\":" << w.trig_bounds;
        std::cout << ",\"proposal_node_cap\":" << query_nodes << ",\"official_calls\":" << w.chen_calls
                  << ",\"official_hits\":" << w.chen_hits << ",\"strata_calls\":" << w.strata_calls
                  << ",\"visited_nodes\":" << w.nodes << ",\"strata_candidates\":" << w.candidates
                  << ",\"plane_separated\":" << w.plane_separated
                  << ",\"plane_transverse\":" << w.plane_transverse
                  << ",\"possible_proposals\":" << w.proposals
                  << ",\"proposal_in_loaded_material\":" << w.confirmed << ",\"budget_caps\":" << w.caps
                  << ",\"fallback_checks\":" << w.fallback << ",\"fallback_crossings\":" << w.fallback_hits
                  << ",\"negative_rechecks\":" << w.negative_rechecks
                  << ",\"refined_crossing_brackets\":" << w.brackets
                  << ",\"online_local_chart_builds\":" << w.chart_queries << ",\"posed_checks\":" << w.posed
                  << ",\"max_chord_padding_m\":" << w.max_padding
                  << ",\"always_loaded_proofs\":" << w.whole_trial_culls << ",\"events\":[";
        for (std::size_t i = 0; i < events.size(); ++i) {
            if (i)
                std::cout << ',';
            std::cout << "{\"pad\":" << events[i].pad << ",\"enter\":" << (events[i].enter ? "true" : "false")
                      << ",\"angle_rad\":" << events[i].a << '}';
        }
        std::cout << "],\"driven\":";
        response(driven);
        std::cout << ",\"closed_loop\":";
        response(free);
        std::cout << "}\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
