#include "reducer_penetration.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) {
    using namespace nc::dynamics;
    try {
        if (argc != 5)
            throw std::invalid_argument("expected two ray meshes, depth limit and sampling order");
        auto query = nc::bench::penetration_query(argv[1], argv[2], std::stod(argv[3]), std::stoul(argv[4]));
        std::cout << std::setprecision(17);
        while ((std::cin >> std::ws).peek() != std::char_traits<char>::eof()) {
            ContactPose poses[2];
            for (auto &pose : poses) {
                for (auto &x : pose.origin)
                    std::cin >> x;
                for (auto &x : pose.axis)
                    std::cin >> x;
                if (!(std::cin >> pose.angle))
                    throw std::runtime_error("incomplete pose");
            }
            const auto start = std::chrono::steady_clock::now();
            ContactWork work;
            try {
                const auto regions = query->regions(poses[0], poses[1], work);
                std::cout << "{\"resolved\":true,\"regions\":[";
                for (std::size_t i = 0; i < regions.size(); ++i) {
                    if (i)
                        std::cout << ',';
                    std::cout << '[';
                    const auto &r = regions[i];
                    for (auto v : {r.point, r.normal, r.pressure_arm})
                        for (double x : v)
                            std::cout << x << ',';
                    std::cout << r.depth_m << ']';
                }
                std::cout << ']';
            } catch (const UnresolvedContact &e) {
                std::cerr << e.what() << '\n';
                std::cout << "{\"resolved\":false,\"regions\":[]";
            }
            std::cout << ",\"query_s\":"
                      << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << "}\n";
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
