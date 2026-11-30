#pragma once

#include "nurbscontact/interval.hpp"

#include <optional>
#include <span>
#include <vector>

namespace nc {

using RegionWrenchBox = std::array<Interval, 6>;
using RegionWrench = std::array<double, 6>;
enum class RegionLoadRule { shared_stiffness, additive };

inline bool finite_region_interval(Interval x) {
    return std::isfinite(x.lo) && std::isfinite(x.hi) && x.lo <= x.hi;
}

// All boxes refer to one body and one moment origin. Each optional entry can
// contribute zero or one distinct region, independently of the confirmed
// topology. A confirmed box encloses the full-stiffness load including its
// integration uncertainty. For shared stiffness, a present region is loaded.
inline bool within_region_load_budget(std::span<const RegionWrenchBox> confirmed,
                                      std::span<const RegionWrenchBox> optional,
                                      RegionLoadRule rule, const RegionWrench& returned,
                                      const RegionWrench& tolerance) {
    for (std::size_t axis = 0; axis < returned.size(); ++axis) {
        const double value = returned[axis], budget = tolerance[axis];
        if (!std::isfinite(value) || !std::isfinite(budget) || budget < 0) return false;
        Interval sum{0};
        for (const auto& box : confirmed) {
            if (!finite_region_interval(box[axis])) return false;
            sum = sum + box[axis];
        }
        if (rule == RegionLoadRule::additive) {
            for (const auto& box : optional) {
                if (!finite_region_interval(box[axis])) return false;
                sum = sum + hull(0, box[axis]);
            }
            const Interval error = sum - value;
            if (!finite_region_interval(error) || magnitude(error) > budget) return false;
            continue;
        }
        if (confirmed.empty()) {
            // The all-absent state contributes zero. Every other outcome
            // is an average of present candidates and lies in their hull.
            Interval possible{0};
            for (const auto& box : optional) {
                if (!finite_region_interval(box[axis])) return false;
                possible = hull(possible, box[axis]);
            }
            const Interval error = possible - value;
            if (!finite_region_interval(error) || magnitude(error) > budget) return false;
            continue;
        }
        const Interval lower = Interval{value} - budget, upper = Interval{value} + budget;
        const Interval count{static_cast<double>(confirmed.size())};
        Interval low_test = sum - count * lower, high_test = sum - count * upper;
        for (const auto& box : optional) {
            if (!finite_region_interval(box[axis])) return false;
            low_test = low_test + std::min(0., (box[axis] - lower).lo);
            high_test = high_test + std::max(0., (box[axis] - upper).hi);
        }
        if (!finite_region_interval(low_test) || !finite_region_interval(high_test) ||
            low_test.lo < 0 || high_test.hi > 0) return false;
    }
    return true;
}

// A vertical extrusion of the roof z=f(x)-curvature*y^2, with rectangular
// trims. f uses polynomial Bernstein ordinates and an affine x chart. The
// leading ordinate of each span is the previous span's endpoint, ensuring
// physical continuity across CAD face boundaries.
struct RoofSpan {
    double end_x;
    std::vector<Interval> remaining_ordinates;
};

struct RoofPlate {
    Interval x, y;  // footprint, in the roof's coordinates
    double bottom_z, top_z;
};

struct RoofSupportBlock {
    Interval x;
    double depth_upper, half_width_y_upper;
    bool confirmed;
};

class CompiledRoofCover {
    struct Cell {
        Interval x;
        double upper, witness;
        std::size_t span;
        bool increasing, decreasing, concave;
    };
    double start_x_, end_x_, half_width_y_, thickness_;
    Interval curvature_, left_height_, right_height_;
    std::vector<Cell> cells_;

    void split(std::span<const Interval> controls, Interval left, Interval right,
               std::size_t span, unsigned levels) {
        if (levels > 0) {
            std::vector<Interval> row(controls.begin(), controls.end()), lo, hi;
            while (row.size() > 1) {
                lo.push_back(row.front());
                hi.push_back(row.back());
                for (std::size_t i = 0; i + 1 < row.size(); ++i)
                    row[i] = (row[i] + row[i + 1]) * 0.5;
                row.pop_back();
            }
            lo.push_back(row.front());
            hi.push_back(row.front());
            std::reverse(hi.begin(), hi.end());
            const Interval mid = (left + right) * 0.5;
            split(lo, left, mid, span, levels - 1);
            split(hi, mid, right, span, levels - 1);
            return;
        }
        Cell cell{{left.lo, right.hi}, controls.front().hi,
                  std::max(controls.front().lo, controls.back().lo), span, true, true, true};
        for (std::size_t k = 1; k < controls.size(); ++k) {
            cell.upper = std::max(cell.upper, controls[k].hi);
            const Interval slope = controls[k] - controls[k - 1];
            cell.increasing &= slope.lo >= 0;
            cell.decreasing &= slope.hi <= 0;
            if (k >= 2)
                cell.concave &= (slope - (controls[k - 1] - controls[k - 2])).hi <= 0;
        }
        cells_.push_back(cell);
    }

    bool unimodal(std::size_t begin, std::size_t end) const {
        bool past_peak = false;
        while (begin < end) {
            const auto span = cells_[begin].span;
            bool increasing = true, decreasing = true, concave = true;
            do {
                increasing &= cells_[begin].increasing;
                decreasing &= cells_[begin].decreasing;
                concave &= cells_[begin].concave;
                ++begin;
            } while (begin < end && cells_[begin].span == span);
            // Within a polynomial span the derivative is continuous at cell
            // boundaries. Across spans only C0 continuity is required.
            if (increasing && decreasing) continue;
            if (increasing && !past_peak) continue;
            if (!decreasing && (past_peak || !concave)) return false;
            past_peak = true;
        }
        return true;
    }

public:
    CompiledRoofCover(double start_x, Interval initial_height, std::span<const RoofSpan> spans,
                      double half_width_y, double thickness, Interval curvature, unsigned levels)
        : start_x_(start_x), end_x_(start_x), half_width_y_(half_width_y), thickness_(thickness),
          curvature_(curvature), left_height_(initial_height), right_height_(initial_height) {
        if (spans.empty() || !std::isfinite(start_x) || !finite_region_interval(initial_height) ||
            !(std::isfinite(half_width_y) && half_width_y > 0) ||
            !(std::isfinite(thickness) && thickness > 0) ||
            !(finite_region_interval(curvature) && curvature.lo > 0) || levels > 16)
            throw std::invalid_argument("invalid roof cover geometry or subdivision");
        for (std::size_t i = 0; i < spans.size(); ++i) {
            const auto& span = spans[i];
            if (!(span.end_x > end_x_ && std::isfinite(span.end_x)) || span.remaining_ordinates.empty() ||
                !std::all_of(span.remaining_ordinates.begin(), span.remaining_ordinates.end(), finite_region_interval))
                throw std::invalid_argument("invalid Bernstein roof span");
            std::vector<Interval> controls{right_height_};
            controls.insert(controls.end(), span.remaining_ordinates.begin(), span.remaining_ordinates.end());
            split(controls, end_x_, span.end_x, i, levels);
            end_x_ = span.end_x;
            right_height_ = controls.back();
        }
    }

    // A null result requires general discovery. A returned empty vector proves
    // separation. Every vertical slice of a positive overlap connects to its
    // centre ridge; nonpositive ridge slices separate every physical path.
    std::optional<std::vector<RoofSupportBlock>> query(const RoofPlate& plate) const {
        if (!finite_region_interval(plate.x) || !finite_region_interval(plate.y) ||
            !(plate.x.lo <= start_x_ && plate.x.hi >= end_x_ &&
              plate.y.lo <= -half_width_y_ && plate.y.hi >= half_width_y_) ||
            !(std::isfinite(plate.bottom_z) && std::isfinite(plate.top_z) && plate.top_z > plate.bottom_z) ||
            left_height_.hi >= plate.bottom_z || right_height_.hi >= plate.bottom_z) return {};
        const double depth_limit = std::min({thickness_, (Interval{plate.top_z} - plate.bottom_z).lo,
                                             (curvature_ * square(half_width_y_)).lo});
        std::vector<RoofSupportBlock> blocks;
        for (std::size_t i = 0; i < cells_.size();) {
            if (cells_[i].upper <= plate.bottom_z) { ++i; continue; }
            const std::size_t begin = i;
            double peak = cells_[i].upper;
            bool confirmed = false;
            do {
                peak = std::max(peak, cells_[i].upper);
                confirmed |= cells_[i].witness > plate.bottom_z;
                ++i;
            } while (i < cells_.size() && cells_[i].upper > plate.bottom_z);
            const double depth = (Interval{peak} - plate.bottom_z).hi;
            if (!(depth < depth_limit) || !unimodal(begin, i)) return {};
            blocks.push_back({{cells_[begin].x.lo, cells_[i - 1].x.hi}, depth,
                              sqrt(Interval{depth} / curvature_).hi, confirmed});
        }
        return blocks;
    }
};

// Shared: elastic K times the nonnegative vertical chord. Additive:
// p = K * depth per unit projected area. Reflection in y places the
// resultant at y=0. The first moment about y lies in the block's x range.
inline RegionWrenchBox roof_wrench_bound(const RoofSupportBlock& block, double stiffness,
                                         RegionLoadRule rule, Vec origin = {}) {
    if (!std::isfinite(stiffness) || stiffness < 0 || !finite_region_interval(block.x) ||
        !(std::isfinite(block.depth_upper) && block.depth_upper >= 0) ||
        !(std::isfinite(block.half_width_y_upper) && block.half_width_y_upper >= 0) ||
        !std::all_of(origin.begin(), origin.end(), [](double x) { return std::isfinite(x); }))
        throw std::invalid_argument("invalid support load bound");
    Interval force = Interval{0, block.depth_upper} * stiffness;
    if (rule == RegionLoadRule::additive)
        force = force * (Interval{block.x.hi} - block.x.lo) * 2 * block.half_width_y_upper;
    return {0, 0, force, force * -origin[1], force * (Interval{origin[0]} - block.x), 0};
}

} // namespace nc
