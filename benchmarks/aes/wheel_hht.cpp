#include "nurbscontact/contact_scheduler.hpp"
#include "nurbscontact/hht.hpp"
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

using nc::dynamics::Vector;
using namespace nc::dynamics;
namespace {
using Two = std::array<double, 2>;
using Three = std::array<double, 3>;
constexpr double L = .75, foundation = 2e10;
constexpr double eps = std::numeric_limits<double>::epsilon();
struct Column {
    double gap, arm, local;
};
struct Load {
    Three f{};
    std::array<Three, 2> k{};
    void add(const Load &s) {
        for (int j = 0; j < 3; ++j) {
            f[j] += s.f[j];
            for (int i = 0; i < 2; ++i)
                k[i][j] += s.k[i][j];
        }
    }
};
struct Tile {
    std::vector<Column> nodes;
    double k{}, max_gap{}, max_arm{}, max_local{};
    double margin{};
    Two anchor{};
    bool ready{};
    Load load{};
    template <bool cache = true> void refresh(const Vector &q) {
        if constexpr (cache) {
            margin = nc::infinity;
            anchor = {q[0], q[1]};
            ready = true;
        }
        load = {};
        for (auto c : nodes) {
            const double depth = c.gap - q[0] - c.arm * q[1];
            if constexpr (cache)
                margin = std::min(margin, std::abs(depth));
            if (depth <= 0)
                continue;
            const Three weights{k, k * c.arm, k * c.local};
            for (int j = 0; j < 3; ++j) {
                load.f[j] += weights[j] * depth;
                load.k[0][j] += weights[j];
                load.k[1][j] += weights[j] * c.arm;
            }
        }
    }
    Load affine(const Vector &q) const {
        Load out = load;
        for (int j = 0; j < 3; ++j)
            out.f[j] -= load.k[0][j] * (q[0] - anchor[0]) + load.k[1][j] * (q[1] - anchor[1]);
        return out;
    }
    // A sign switch can invalidate the affine branch by at most (s-margin)+.
    // The roundoff allowance covers formation of the old/new depths and accumulation.
    std::pair<double, double> radius(const Vector &q) const {
        const double scale = max_gap + std::abs(q[0]) + std::abs(anchor[0]) +
                             max_arm * (std::abs(q[1]) + std::abs(anchor[1])) + 1e-15;
        const double s = std::abs(q[0] - anchor[0]) + max_arm * std::abs(q[1] - anchor[1]);
        const double crossed = std::max(0., s - margin + 16 * eps * scale);
        const double roundoff = (32 * nodes.size() + 128) * eps * scale;
        return {crossed, nc::up(nodes.size() * k * (crossed + roundoff) * (1 + 16 * eps))};
    }
};
struct Strip {
    double y0, y1;
    Three wheel, rail;
};
struct Scene {
    double rail_origin;
    Two q0;
    std::array<std::vector<Strip>, 2> sides;
};
Scene read_scene(const char *path) {
    std::ifstream in(path);
    Scene s;
    int n;
    if (!(in >> n >> s.rail_origin >> s.q0[0] >> s.q0[1]) || n < 1)
        throw std::runtime_error("bad profile header");
    for (auto &side : s.sides)
        for (int i = 0; i < n; ++i) {
            Strip h;
            in >> h.y0 >> h.y1;
            for (auto &z : h.wheel)
                in >> z;
            for (auto &z : h.rail)
                in >> z;
            if (!in || h.y1 <= h.y0)
                throw std::runtime_error("bad profile span");
            side.push_back(h);
        }
    return s;
}
// A quadratic profile extruded along the track. Both triangle halves interpolate
// the same polynomial as the tensor-product strip. The ray is vertical.
double height(const Three &h, double u, double v, bool triangle) {
    if (!triangle)
        return h[0] + u * ((4 * h[1] - 3 * h[0] - h[2]) + u * (2 * h[0] - 4 * h[1] + 2 * h[2]));
    const bool upper = u + v > 1;
    const double b = upper ? 1 - u : u, c = upper ? 1 - v : v, a = 1 - b - c;
    const double z0 = upper ? h[2] : h[0], z1 = upper ? h[0] : h[2];
    return a * (2 * a - 1) * z0 + b * (2 * b - 1) * z1 + c * (2 * c - 1) * z0 + 4 * a * b * h[1] +
           4 * b * c * h[1] + 4 * c * a * z0;
}
enum class Mode { dense, local, scheduled };
struct Counters {
    size_t force{}, pair_full{}, columns{}, tiles{}, bounded_tiles{};
};
class Model {
  public:
    Model(const Scene &scene, bool triangle, int samples, Mode mode, double force_budget,
          double moment_budget, bool audit)
        : mode_(mode), budget_n_(force_budget), budget_nm_(moment_budget), audit_(audit) {
        for (int side = 0; side < 2; ++side) {
            int sign = side ? 1 : -1;
            for (auto &h : scene.sides[side]) {
                Tile t;
                t.k = foundation * (h.y1 - h.y0) / samples;
                for (int j = 0; j < samples; ++j) {
                    double u = (j + .5) / samples, v = (j % 2 ? .25 : .75);
                    const double local = sign * (h.y0 + u * (h.y1 - h.y0));
                    const double arm = (sign * scene.rail_origin + local) / L;
                    const double gap = height(h.wheel, u, v, triangle) - height(h.rail, u, v, triangle);
                    if (!(std::isfinite(gap) && std::abs(arm) < 2 && std::abs(local) < 1))
                        throw std::invalid_argument("column outside the benchmark lever-arm range");
                    t.nodes.push_back({gap, arm, local});
                    t.max_gap = std::max(t.max_gap, std::abs(gap));
                    t.max_arm = std::max(t.max_arm, std::abs(arm));
                    t.max_local = std::max(t.max_local, std::abs(local));
                }
                sides_[side].push_back(std::move(t));
            }
        }
    }
    Forces eval(const Vector &q, const Vector &v, double time, double request) {
        ++count.force;
        std::array<Load, 2> loads{};
        const bool tight = request == 0 || mode_ != Mode::scheduled;
        std::array<bool, 2> refine{true, true};
        if (!tight) {
            std::vector<std::vector<double>> bounds(2, std::vector<double>(7));
            for (int side = 0; side < 2; ++side) {
                auto &radii = bounds[side];
                if (!sides_[side].front().ready)
                    continue;
                for (const auto &t : sides_[side]) {
                    const auto [cross, rad] = t.radius(q);
                    radii[0] = nc::up(radii[0] + rad);
                    radii[1] = nc::up(radii[1] + nc::up(rad * t.max_arm));
                    radii[4 + side] = nc::up(radii[4 + side] + nc::up(rad * t.max_local));
                }
                radii[2 + side] = radii[0];
                radii[6] = nc::up(radii[1] * L);
            }
            const std::array<double, 7> limits{std::min(request, budget_n_),
                                               request,
                                               budget_n_,
                                               budget_n_,
                                               budget_nm_,
                                               budget_nm_,
                                               budget_nm_};
            const auto plan = select_pair_refinements(bounds, limits);
            refine = {plan.exact[0], plan.exact[1]};
        }
        Three output_radius{};
        double side_radius_n = 0, side_radius_nm = 0;
        bool reused = false;
        for (int side = 0; side < 2; ++side) {
            Three side_radius{};
            const bool exact = refine[side] || !sides_[side].front().ready;
            count.pair_full += exact;
            for (auto &t : sides_[side]) {
                // Match the dense value at the tightest request. At nonzero
                // requests the local control takes the exact active branch anywhere it can.
                const bool fresh =
                    mode_ == Mode::dense || !t.ready || (exact && (request == 0 || t.radius(q).first > 0));
                if (fresh) {
                    if (mode_ == Mode::dense)
                        t.refresh<false>(q);
                    else
                        t.refresh(q);
                    count.columns += t.nodes.size();
                    ++count.tiles;
                    loads[side].add(t.load);
                } else {
                    reused = true;
                    const double radius = t.radius(q).second;
                    side_radius[0] = nc::up(side_radius[0] + radius);
                    side_radius[1] = nc::up(side_radius[1] + nc::up(radius * t.max_arm));
                    side_radius[2] = nc::up(side_radius[2] + nc::up(radius * t.max_local));
                    if (!exact)
                        ++count.bounded_tiles;
                    loads[side].add(t.affine(q));
                }
            }
            for (int j = 0; j < 3; ++j)
                output_radius[j] = nc::up(output_radius[j] + side_radius[j]);
            side_radius_n = std::max(side_radius_n, side_radius[0]);
            side_radius_nm = std::max(side_radius_nm, side_radius[2]);
        }
        // Two summations (reference and cached). All arms have magnitude < 2.
        const double abs_force = std::abs(loads[0].f[0]) + std::abs(loads[1].f[0]) + output_radius[0];
        const double assembly =
            nc::up(32 * eps * (1 + sides_[0].size() + sides_[1].size()) *
                   (1e5 + 3 * abs_force + 12000 * std::abs(v[0]) + 8000 * std::abs(v[1])));
        double generalized_radius =
            reused ? nc::up(std::max(output_radius[0], output_radius[1]) + assembly) : 0;
        if (reused && (side_radius_n + assembly > budget_n_ || side_radius_nm + assembly > budget_nm_ ||
                       output_radius[0] + assembly > budget_n_ ||
                       L * output_radius[1] + assembly > budget_nm_ || generalized_radius > request)) {
            loads = {};
            generalized_radius = 0;
            ++fallback;
            for (int side = 0; side < 2; ++side)
                for (auto &t : sides_[side]) {
                    t.refresh(q);
                    count.columns += t.nodes.size();
                    ++count.tiles;
                    loads[side].add(t.load);
                }
        }
        const auto &a = loads[0];
        const auto &b = loads[1];
        const double phase = 2 * 3.14159265358979323846 * time;
        Forces f{
            {a.f[0] + b.f[0] - 20000 - 1500 * std::sin(3 * phase) - 12000 * v[0],
             a.f[1] + b.f[1] + (10000 * std::sin(2 * phase) + 900 * std::sin(7 * phase)) / L - 8000 * v[1]},
            {a.k[0][0] + b.k[0][0], a.k[1][0] + b.k[1][0], a.k[0][1] + b.k[0][1], a.k[1][1] + b.k[1][1]},
            {12000, 0, 0, 8000},
            {a.f[0], b.f[0], a.f[2], b.f[2], L * (a.f[1] + b.f[1])}};
        f.error_bound = generalized_radius;
        if (audit_) {
            std::array<Load, 2> truth{};
            for (int side = 0; side < 2; ++side)
                for (const auto &t : sides_[side]) {
                    Tile copy = t;
                    copy.refresh(q);
                    truth[side].add(copy.load);
                }
            const auto &l = truth[0];
            const auto &r = truth[1];
            const double ew = std::abs((a.f[0] + b.f[0]) - (l.f[0] + r.f[0]));
            const double em = std::abs((a.f[1] + b.f[1]) - (l.f[1] + r.f[1]));
            audit_force = std::max({audit_force, ew, std::abs(a.f[0] - l.f[0]), std::abs(b.f[0] - r.f[0])});
            audit_moment =
                std::max({audit_moment, em * L, std::abs(a.f[2] - l.f[2]), std::abs(b.f[2] - r.f[2])});
            const double assembled_z = l.f[0] + r.f[0] - 20000 - 1500 * std::sin(3 * phase) - 12000 * v[0];
            const double assembled_roll =
                l.f[1] + r.f[1] + (10000 * std::sin(2 * phase) + 900 * std::sin(7 * phase)) / L - 8000 * v[1];
            if (audit_force > budget_n_ || audit_moment > budget_nm_ ||
                std::max({ew, em, std::abs(assembled_z - f.value[0]),
                          std::abs(assembled_roll - f.value[1])}) > f.error_bound)
                throw std::runtime_error("contact loads exceeded their returned bounds");
        }
        return f;
    }
    Counters count{};
    size_t fallback{};
    double audit_force{}, audit_moment{};

  private:
    Mode mode_;
    double budget_n_, budget_nm_;
    bool audit_;
    std::array<std::vector<Tile>, 2> sides_;
};
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc < 9 || argc > 11)
            throw std::runtime_error("usage: wheel_hht scene strip|p2 dense|local|scheduled samples steps dt "
                                     "force_budget_N moment_budget_Nm [--audit | --stride N]");
        const bool audit = argc == 10 && std::string(argv[9]) == "--audit";
        const bool stride_arg = argc == 11 && std::string(argv[9]) == "--stride";
        if (argc > 9 && !audit && !stride_arg)
            throw std::invalid_argument("invalid output option");
        const int stride = stride_arg ? std::stoi(argv[10]) : 1;
        const auto scene = read_scene(argv[1]);
        const std::string repr = argv[2], method = argv[3];
        if (repr != "strip" && repr != "p2")
            throw std::invalid_argument("bad representation");
        if (method != "dense" && method != "local" && method != "scheduled")
            throw std::invalid_argument("bad policy");
        const auto mode = method == "dense" ? Mode::dense : method == "local" ? Mode::local : Mode::scheduled;
        const int samples = std::stoi(argv[4]), steps = std::stoi(argv[5]);
        const double dt = std::stod(argv[6]);
        double bn = std::stod(argv[7]), bm = std::stod(argv[8]);
        if (samples < 1 || samples > 4096 || steps < 1 || stride < 1 || steps % stride ||
            !(dt > 0 && bn > .0001 && bm > .0001))
            throw std::invalid_argument("invalid run parameters");
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        Model model(scene, repr == "p2", samples, mode, bn, bm, audit);
        HhtOptions opt;
        opt.absolute_tolerance = .015;
        opt.relative_tolerance = 1e-8;
        Hht solver({1500, 600 / (L * L)}, {}, opt, {}, {},
                   [&](const Vector &q, const Vector &v, double t, const Vector &, double req) {
                       return model.eval(q, v, t, req);
                   });
        auto state = solver.initialize({scene.q0[0], scene.q0[1]}, {0, 0});
        const auto ready = Clock::now();
        HhtStats stats;
        std::vector<std::array<double, 10>> rows;
        rows.reserve(steps / stride + 1);
        for (int i = 0; i <= steps; ++i) {
            if (i % stride == 0)
                rows.push_back({state.time, state.q[0], state.q[1] / L, state.v[0], state.v[1] / L,
                                state.history[0], state.history[1], state.history[2], state.history[3],
                                state.history[4]});
            if (i < steps)
                solver.step(state, dt, stats);
        }
        auto stop = Clock::now();
        auto seconds = [](auto d) { return std::chrono::duration<double>(d).count(); };
        auto c = model.count;
        std::cout << std::setprecision(17) << seconds(ready - start) << ',' << seconds(stop - start) << ','
                  << c.force << ',' << c.columns << ',' << c.tiles << ',' << c.bounded_tiles << ','
                  << c.pair_full << ',' << stats.newton_iterations << ',' << stats.force_refinements << ','
                  << stats.rejected_trials << ',' << stats.subdivisions << ',' << model.fallback << ','
                  << model.audit_force << ',' << model.audit_moment << '\n';
        for (const auto &r : rows) {
            for (size_t i = 0; i < r.size(); ++i)
                std::cout << (i ? "," : "") << r[i];
            std::cout << '\n';
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
