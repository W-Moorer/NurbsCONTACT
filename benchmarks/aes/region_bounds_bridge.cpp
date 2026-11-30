// C interface for the Python study. The geometric and mechanical tests are
// implemented in the public header and do not depend on the replay fixture.
#include "nurbscontact/region_load_bounds.hpp"

#if defined(_WIN32)
#define NC_EXPORT extern "C" __declspec(dllexport)
#else
#define NC_EXPORT extern "C" __attribute__((visibility("default")))
#endif

NC_EXPORT nc::CompiledRoofCover* create_roof(int n, const double* ends, const int* degrees,
                                             const double* ordinates, double half_width,
                                             double thickness, const double* curvature, unsigned levels) {
    try {
        auto read = [&]() {
            nc::Interval interval{ordinates[0], ordinates[1]};
            ordinates += 2;
            return interval;
        };
        const nc::Interval initial = read();
        std::vector<nc::RoofSpan> spans;
        for (int i = 0; i < n; ++i) {
            nc::RoofSpan span{ends[i + 1], {}};
            for (int j = 0; j < degrees[i]; ++j) span.remaining_ordinates.push_back(read());
            spans.push_back(std::move(span));
        }
        return new nc::CompiledRoofCover(ends[0], initial, spans, half_width, thickness,
                                         {curvature[0], curvature[1]}, levels);
    } catch (const std::exception&) { return nullptr; }
}

NC_EXPORT void free_roof(nc::CompiledRoofCover* roof) { delete roof; }

NC_EXPORT int query_roof(const nc::CompiledRoofCover* roof, const double* plate, int capacity, double* out) {
    try {
        const auto blocks = roof->query({{plate[0], plate[1]}, {plate[2], plate[3]}, plate[4], plate[5]});
        if (!blocks) return -1;
        if (static_cast<int>(blocks->size()) > capacity) return -2;
        for (const auto& b : *blocks) {
            for (const double value : {b.x.lo, b.x.hi, b.depth_upper, b.half_width_y_upper, double(b.confirmed)})
                *out++ = value;
        }
        return static_cast<int>(blocks->size());
    } catch (const std::exception&) { return -2; }
}

NC_EXPORT void roof_load(const double* block, double stiffness, int additive, const double* origin, double* out) {
    const auto rule = additive ? nc::RegionLoadRule::additive : nc::RegionLoadRule::shared_stiffness;
    const auto load = nc::roof_wrench_bound({{block[0], block[1]}, block[2], block[3], block[4] != 0},
                                            stiffness, rule, {origin[0], origin[1], origin[2]});
    for (const auto x : load) { *out++ = x.lo; *out++ = x.hi; }
}

NC_EXPORT int test_budget(int n, const double* known, int k, const double* possible, int additive,
                          const double* value, const double* budget) {
    auto unpack = [](int count, const double* data) {
        std::vector<nc::RegionWrenchBox> boxes(count);
        for (auto& box : boxes)
            for (auto& x : box) { x = {data[0], data[1]}; data += 2; }
        return boxes;
    };
    const auto confirmed = unpack(n, known), optional = unpack(k, possible);
    nc::RegionWrench load, tolerance;
    std::copy_n(value, 6, load.begin());
    std::copy_n(budget, 6, tolerance.begin());
    const auto rule = additive ? nc::RegionLoadRule::additive : nc::RegionLoadRule::shared_stiffness;
    return nc::within_region_load_budget(confirmed, optional, rule, load, tolerance);
}
