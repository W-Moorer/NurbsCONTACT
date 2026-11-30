#pragma once

#include "nurbscontact/interval.hpp"

#include <functional>
#include <vector>

namespace nc::dynamics {

struct FeatureTimeWindow {
    std::size_t feature;
    Interval time;
};

struct SecondarySweep {
    std::vector<FeatureTimeWindow> possible;
    std::size_t bounds_evaluated{};
    bool complete{true};
};

// For each material feature, enclose a continuous signed event function on
// the entire time interval. A zero may change regional topology even when
// another feature on this same face is already loaded. The caller supplies
// a complete feature cover and reissues this query after changing the path.
// Windows cover possible zeros, including tangencies. A merged window may
// contain several zeros or a persistent zero; callers must resolve its mode
// before accepting a step. An exhausted work budget yields complete=false.
using FeatureTimeRange = std::function<Interval(std::size_t, Interval)>;
SecondarySweep isolate_secondary_contact(std::size_t features, Interval time,
                                         double time_tolerance, std::size_t node_budget,
                                         const FeatureTimeRange& bound);

} // namespace nc::dynamics
