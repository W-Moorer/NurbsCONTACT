#include "nurbscontact/compiled_part.hpp"
#include "nurbscontact/free_pose_path.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char **argv) {
    using namespace nc;
    using namespace nc::stratified;
    using namespace nc::dynamics;
    try {
        if (argc != 6)
            throw std::invalid_argument(
                "nc_contact_events A.ncpart B.ncpart duration_s time_tolerance_s node_budget\n"
                "stdin: for A then B, start q[7], v[7], end q[7], v[7]. "
                "q=(CAD origin in mm, scalar-first quaternion); v=derivatives per second.");
        const double duration = std::stod(argv[3]), tol = std::stod(argv[4]);
        const auto budget = std::stoull(argv[5]);
        if (!(duration > 0 && std::isfinite(duration) && tol > 0 && std::isfinite(tol)) || argv[5][0] == '-')
            throw std::invalid_argument("invalid time or search budget");
        auto read_path = [&] {
            State start{}, end{};
            end.time = duration;
            for (State *s : {&start, &end})
                for (Vector *v : {&s->q, &s->v}) {
                    v->resize(7);
                    for (auto &x : *v)
                        if (!(std::cin >> x))
                            throw std::invalid_argument("incomplete state");
                }
            return enclose_free_trial(start, end);
        };
        const auto path_a = read_path(), path_b = read_path();
        auto load_strata = [](const char *file) {
            auto part = compiled::load(file);
            std::vector<bool> covered(part.faces.size());
            for (const auto &patch : part.geometry.patches) {
                if (!patch.face_id || patch.face_id > covered.size())
                    throw std::invalid_argument("invalid face id");
                covered[patch.face_id - 1] = true;
            }
            if (covered.empty() || std::find(covered.begin(), covered.end(), false) != covered.end())
                throw std::invalid_argument("CAD part has faces without a geometric chart");
            return compile(std::move(part.geometry));
        };
        const auto a = load_strata(argv[1]), b = load_strata(argv[2]);
        const auto r = sweep(a, path_a, b, path_b, {0, duration}, {tol, budget});
        std::cout << std::setprecision(17) << "{\"boundary_event_excluded\":"
                  << (r.candidates.empty() && !r.budget_exhausted &&
                              r.first_unvisited_pair == a.size() * b.size()
                          ? "true"
                          : "false")
                  << ",\"time_resolved\":" << (r.time_resolved ? "true" : "false")
                  << ",\"budget_exhausted\":" << (r.budget_exhausted ? "true" : "false")
                  << ",\"full_time_s\":[0," << duration << "],\"strata\":[" << a.size() << ',' << b.size()
                  << "],\"first_unvisited_pair\":" << r.first_unvisited_pair
                  << ",\"empty_or_separated\":" << r.empty_or_separated << ",\"unknown\":" << r.unknown
                  << ",\"visited\":" << r.visited << ",\"transverse\":" << r.transverse
                  << ",\"plane_separated\":" << r.plane_separated
                  << ",\"plane_transverse\":" << r.plane_transverse << ",\"candidates\":[";
        bool comma = false;
        for (const auto &c : r.candidates) {
            if (comma)
                std::cout << ',';
            std::cout << '[' << c.a << ',' << c.b << ',' << c.time.lo << ',' << c.time.hi << ']';
            comma = true;
        }
        std::cout << "],\"feature_map\":[";
        for (const auto *part : {&a, &b}) {
            if (part == &b)
                std::cout << ',';
            std::cout << '[';
            bool more = false;
            for (const auto &f : *part) {
                if (more)
                    std::cout << ',';
                more = true;
                std::cout << '[' << f.face_id << ',' << f.dimension << ',' << int(f.source.origin) << ','
                          << f.source.patch << ',' << f.source.loop << ',' << f.source.curve << ','
                          << f.source.local << ']';
            }
            std::cout << ']';
        }
        std::cout << "]}\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
