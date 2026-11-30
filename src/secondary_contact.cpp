#include "nurbscontact/secondary_contact.hpp"
#include "nurbscontact/secondary_contact_profile.hpp"

namespace nc::dynamics {

SecondarySweep isolate_secondary_contact(std::size_t features, Interval time,
                                         double time_tolerance, std::size_t node_budget,
                                         const FeatureTimeRange& bound) {
    if (!std::isfinite(time.lo) || !std::isfinite(time.hi) || time.lo > time.hi ||
        !std::isfinite(time_tolerance) || time_tolerance <= 0 || !bound)
        throw std::invalid_argument("invalid secondary-contact sweep");
    SecondarySweep sweep;
    std::vector<Interval> pending;
    for (std::size_t feature = 0; feature < features; ++feature) {
        pending.push_back(time);
        while (!pending.empty()) {
            if (sweep.bounds_evaluated == node_budget) {
                sweep.complete = false;
                return sweep;
            }
            const Interval cell = pending.back();
            pending.pop_back();
            ++sweep.bounds_evaluated;
            const Interval value = bound(feature, cell);
            if (!(value.lo <= value.hi))
                throw std::domain_error("invalid signed event-function enclosure");
            if (!value.contains(0)) continue;
            if (cell.width() <= time_tolerance || value.is_zero()) {
                auto& windows = sweep.possible;
                if (!windows.empty() && windows.back().feature == feature && windows.back().time.hi == cell.lo)
                    windows.back().time.hi = cell.hi;
                else
                    windows.push_back({feature, cell});
                continue;
            }
            const double mid = cell.center();
            if (mid == cell.lo || mid == cell.hi) {
                sweep.complete = false;
                return sweep;
            }
            // Pop the earlier half first so adjacent leaves can be coalesced.
            pending.emplace_back(mid, cell.hi);
            pending.emplace_back(cell.lo, mid);
        }
    }
    std::sort(sweep.possible.begin(), sweep.possible.end(), [](auto a, auto b) {
        return a.time.lo < b.time.lo || (a.time.lo == b.time.lo && a.feature < b.feature);
    });
    return sweep;
}

namespace {
struct Parabola {
    double curvature, vertex, minimum;
    double at(double u) const { return minimum + curvature * (u - vertex) * (u - vertex); }
};

Parabola parabola(const RuledProfileSpan& s) {
    const auto& h = s.height;
    const double a = (h[2] - h[1]) - (h[1] - h[0]);
    if (!(a > 0) || !std::isfinite(a)) throw std::invalid_argument("profile requires convex quadratic spans");
    const double u = (h[0] - h[1]) / a;
    return {a, u, h[0] - a*u*u};
}

double closure(ContactPose rail, ContactPose shoe) {
    if (rail.angle != 0 || shoe.angle != 0 || rail.origin[0] != shoe.origin[0] || rail.origin[1] != shoe.origin[1])
        throw UnresolvedContact("ruled profile supports aligned vertical translation");
    return rail.origin[2] - shoe.origin[2];
}
} // namespace

RuledProfileSpan compiled_triangle_strip(const std::array<ProfileTriangle, 2>& elements) {
    const auto& first = elements.front();
    double left = first[0][0], right = left, low = first[0][1], high = low;
    for (const auto& t : elements)
        for (int i = 0; i < 3; ++i) {
            left = std::min(left, t[i][0]); right = std::max(right, t[i][0]);
            low = std::min(low, t[i][1]); high = std::max(high, t[i][1]);
        }
    if (!(left < right && low < high && low == -high))
        throw std::invalid_argument("expected a centred rectangular profile strip");
    std::array<int, 2> masks{};
    std::array<double, 3> heights{};
    std::array<bool, 3> found{};
    const double mid = std::midpoint(left, right);
    for (std::size_t i = 0; i < elements.size(); ++i) {
        const auto& t = elements[i];
        for (int j = 0; j < 3; ++j) {
            const auto& p = t[j];
            if ((p[0] != left && p[0] != right) || (p[1] != low && p[1] != high))
                throw std::invalid_argument("nonrectangular triangle strip");
            const int bit = 1 << (int(p[0] == right) + 2*int(p[1] == high));
            if (masks[i] & bit) throw std::invalid_argument("degenerate projected triangle");
            masks[i] |= bit;
            for (int d = 0; d < 2; ++d)
                if (t[3+j][d] != std::midpoint(p[d], t[(j+1)%3][d]))
                    throw std::invalid_argument("nonaffine triangle projection");
        }
        for (const auto& p : t) {
            const int k = p[0] == left ? 0 : p[0] == right ? 2 : 1;
            if (!std::isfinite(p[2]) || (k == 1 && p[0] != mid) || (found[k] && p[2] != heights[k]))
                throw std::invalid_argument("P2 graph depends on extrusion coordinate");
            heights[k] = p[2];
            found[k] = true;
        }
    }
    const int shared = masks[0] & masks[1];
    if (shared != 6 && shared != 9) throw std::invalid_argument("triangle pair must share its rectangle diagonal");
    // The six nodal heights uniquely specify each quadratic over its
    // complete triangle. Their equal-x values produce a common polynomial.
    return {left, right, {heights[0], 2*heights[1] - std::midpoint(heights[0], heights[2]), heights[2]}};
}

RuledProfileContact::RuledProfileContact(std::vector<RuledProfileSpan> spans) : spans_(std::move(spans)) {
    if (spans_.empty()) throw std::invalid_argument("empty contact face");
    for (std::size_t i = 0; i < spans_.size(); ++i) {
        const auto& span = spans_[i];
        if (!std::isfinite(span.left) || !std::isfinite(span.right) || !(span.left < span.right) ||
            (i && (spans_[i-1].right != span.left || spans_[i-1].height[2] != span.height[0])))
            throw std::invalid_argument("expected a continuous tiled contact face");
        const auto p = parabola(span);
        levels_.push_back(span.height[0]);
        levels_.push_back(span.height[2]);
        if (p.vertex > 0 && p.vertex < 1) levels_.push_back(p.minimum);
    }
    std::sort(levels_.begin(), levels_.end());
    levels_.erase(std::unique(levels_.begin(), levels_.end()), levels_.end());
}

std::vector<ContactRegion> RuledProfileContact::regions(ContactPose rail, ContactPose shoe, ContactWork& work) const {
    const double q = closure(rail, shoe);
    std::vector<ContactRegion> regions;
    double area = 0, first = 0;
    std::size_t begin = 0;
    bool continues = false;
    for (std::size_t i = 0; i < spans_.size(); ++i) {
        const auto& s = spans_[i];
        const auto p = parabola(s);
        ++work.native_nodes;
        if (q <= p.minimum) continue;
        const double r = std::sqrt((q-p.minimum)/p.curvature);
        const double a = std::max(0., p.vertex-r), b = std::min(1., p.vertex+r);
        if (a >= b) continue;
        const double m = std::midpoint(a,b);
        const auto x = [&](double u){ return std::lerp(s.left, s.right, u); };
        const auto d = [&](double u){ return std::max(0., q - p.at(u)); };
        // Width cancels in the centroid of the overlap. Simpson integrates
        // the degree-two depth and degree-three first moment exactly.
        const double scale = (s.right-s.left)*(b-a)/6;
        if (!continues) begin = i;
        area += scale*(d(a) + 4*d(m) + d(b));
        first += scale*(x(a)*d(a) + 4*x(m)*d(m) + x(b)*d(b));
        continues = i+1 < spans_.size() && q > s.height[2];
        if (continues) continue;
        const double center = first/area;
        auto j = begin;
        while (j < i && spans_[j].right < center) ++j;
        const auto& source = spans_[j];
        const double depth = q - parabola(source).at((center-source.left)/(source.right-source.left));
        if (!(depth > 0)) throw UnresolvedContact("unresolved positive centroid chord");
        regions.push_back({{shoe.origin[0]+center, shoe.origin[1], rail.origin[2]-.5*depth}, {0,0,1}, depth});
        area = first = 0;
    }
    return regions;
}

SurfaceTransition RuledProfileContact::transition(ContactPose a0, ContactPose b0, ContactPose a1,
                                                  ContactPose b1, double) const {
    const double q0 = closure(a0,b0), q1 = closure(a1,b1);
    const double low = levels_.front();
    SurfaceTransition result{};
    result.start_in_contact = q0 > low;
    result.end_in_contact = q1 > low;
    if (result.start_in_contact != result.end_in_contact) result.fraction = (low-q0)/(q1-q0);
    return result;
}

} // namespace nc::dynamics
