#pragma once

#include "nurbscontact/interval.hpp"
#include <span>
#include <vector>

namespace nc::dynamics {

// Rows are independent requested outputs (body wrench components and scaled
// generalized forces). Columns are candidate pairs. Exact refinement removes
// one column; no cancellation across bodies or contact pairs is assumed.
struct PairRefinement {
    std::vector<bool> exact;
    std::vector<double> remainder;
};

inline PairRefinement select_pair_refinements(const std::vector<std::vector<double>> &pair_radii,
                                              std::span<const double> limits) {
    if (limits.empty())
        throw std::invalid_argument("missing contact output limits");
    for (double limit : limits)
        if (!(limit >= 0))
            throw std::invalid_argument("invalid contact output limit");
    for (const auto &pair : pair_radii) {
        if (pair.size() != limits.size())
            throw std::invalid_argument("contact output size mismatch");
        for (double radius : pair)
            if (!(radius >= 0 && std::isfinite(radius)))
                throw std::invalid_argument("invalid contact radius");
    }
    PairRefinement plan{std::vector<bool>(pair_radii.size()), std::vector<double>(limits.size())};
    for (;;) {
        std::fill(plan.remainder.begin(), plan.remainder.end(), 0.);
        for (std::size_t p = 0; p < pair_radii.size(); ++p) {
            if (plan.exact[p])
                continue;
            for (std::size_t i = 0; i < limits.size(); ++i)
                if (pair_radii[p][i] != 0)
                    plan.remainder[i] = up(plan.remainder[i] + pair_radii[p][i]);
        }
        double best = 0;
        std::size_t selected = 0;
        for (std::size_t p = 0; p < pair_radii.size(); ++p) {
            if (plan.exact[p])
                continue;
            for (std::size_t i = 0; i < limits.size(); ++i) {
                if (plan.remainder[i] <= limits[i])
                    continue;
                const double fraction =
                    std::isinf(plan.remainder[i]) ? pair_radii[p][i] : pair_radii[p][i] / plan.remainder[i];
                if (fraction > best) {
                    best = fraction;
                    selected = p;
                }
            }
        }
        if (best == 0)
            return plan;
        plan.exact[selected] = true;
    }
}

} // namespace nc::dynamics
