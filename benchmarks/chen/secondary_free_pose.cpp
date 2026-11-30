// Generic rank cover for the complete Hermite trial, using the same polygon
// and quadratic graph that the replay converts into Chen's curved triangles.
#include "nurbscontact/free_pose_path.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace {
using namespace nc;
using namespace nc::stratified;
using nc::dynamics::State;
using UV2 = std::array<double, 2>;

State read_state(std::istream &in) {
    State s;
    s.q.resize(7);
    s.v.resize(7);
    in >> s.time;
    for (auto *column : {&s.q, &s.v})
        for (double &value : *column)
            in >> value;
    if (!in)
        throw std::invalid_argument("invalid exported free-body trial");
    return s;
}

Strata read_pad(std::istream &in) {
    Vec c;
    double curvature;
    unsigned n;
    in >> c[0] >> c[1] >> c[2] >> curvature >> n;
    if (!in || n < 3 || n > 64 || !(curvature > 0))
        throw std::invalid_argument("invalid trimmed pad");
    std::vector<UV2> polygon(n);
    UV2 lo{infinity, infinity}, hi{-infinity, -infinity};
    for (auto &p : polygon) {
        for (int i = 0; i < 2; ++i) {
            if (!(in >> p[i]))
                throw std::invalid_argument("invalid polygon");
            lo[i] = std::min(lo[i], p[i]);
            hi[i] = std::max(hi[i], p[i]);
        }
    }
    const Rect rect{{lo[0], hi[0]}, {lo[1], hi[1]}};
    BezierSurface surface{3, 3, {}, rect};
    const auto ordinates = [](Interval a, Interval b) { return std::array{a, (a + b) * .5, b}; };
    const auto squares = [](Interval a, Interval b) { return std::array{square(a), a * b, square(b)}; };
    const auto u = ordinates(lo[0], hi[0]), v = ordinates(lo[1], hi[1]);
    const auto u2 = squares(lo[0], hi[0]), v2 = squares(lo[1], hi[1]);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            surface.poles.push_back(homogeneous(exact(c) + IVec{u[i], v[j], curvature * (u2[i] + v2[j])}));
    TrimDomain trim;
    auto &loop = trim.loops.emplace_back();
    for (unsigned i = 0; i < n; ++i) {
        unsigned j = (i + 1) % n;
        auto pole = [](UV2 p) { return homogeneous(exact({p[0], p[1], 0})); };
        loop.push_back({BezierCurve{{pole(polygon[i]), pole(polygon[j])}},
                        {FeatureKind::edge, i},
                        {FeatureKind::vertex, i},
                        {FeatureKind::vertex, j}});
    }
    return compile({{{std::move(surface), rect, 1, 0}}, {std::move(trim)}});
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("nc_secondary_free_pose trial slabs node_budget < pad.txt");
        const int n = std::stoi(argv[2]), budget = std::stoi(argv[3]);
        if (n <= 0 || budget <= 0)
            throw std::invalid_argument("invalid slab or work budget");
        std::ifstream input(argv[1]);
        auto start = read_state(input), stop = read_state(input);
        const auto path = nc::dynamics::enclose_free_trial(start, stop);
        using Clock = std::chrono::steady_clock;
        auto begin = Clock::now();
        const auto roof = read_pad(std::cin);
        const Rect r{{-.12, .12}, {-.10, .10}};
        const Plane p{exact({}), exact({1, 0, 0}), exact({0, 1, 0})};
        auto floor = compile({{{p, r, 0, 0}}, {{}}});
        const double prepare = std::chrono::duration<double>(Clock::now() - begin).count();
        std::cout << std::setprecision(17) << prepare << '\n';
        for (int k = 0; k < n; ++k) {
            const double a = std::lerp(start.time, stop.time, double(k) / n);
            const double b = std::lerp(start.time, stop.time, double(k + 1) / n);
            begin = Clock::now();
            auto h = sweep(floor, rigid_motion(), roof, path, {a, b}, {(b - a) * .3, std::size_t(budget), 4});
            const double wall = std::chrono::duration<double>(Clock::now() - begin).count();
            std::vector<Interval> windows;
            if (h.first_unvisited_pair < floor.size() * roof.size())
                windows.push_back({a, b});
            for (const auto &w : h.candidates)
                windows.push_back(w.time);
            std::sort(windows.begin(), windows.end(), [](Interval x, Interval y) { return x.lo < y.lo; });
            std::vector<Interval> merged;
            for (auto x : windows) {
                if (!merged.empty() && x.lo <= merged.back().hi)
                    merged.back().hi = std::max(merged.back().hi, x.hi);
                else
                    merged.push_back(x);
            }
            std::cout << k << ' ' << wall << ' ' << h.visited << ' ' << h.candidates.size() << ' '
                      << h.budget_exhausted << ' ' << h.plane_separated << ' ' << h.plane_transverse;
            for (auto x : merged)
                std::cout << ' ' << x.lo << ' ' << x.hi;
            std::cout << '\n';
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
