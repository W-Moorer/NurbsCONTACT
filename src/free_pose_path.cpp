#include "nurbscontact/free_pose_path.hpp"

namespace nc::dynamics {
namespace {
struct Hermite {
    std::array<Interval, 4> coefficients;
    Interval at(Interval s) const {
        const auto &c = coefficients;
        return c[0] + s * (c[1] + s * (c[2] + s * c[3]));
    }
};
using Curves = std::array<Hermite, 7>;
Interval rotation_norm(const Curves &curves, Interval t) {
    Interval n;
    for (size_t i = 3; i < 7; ++i)
        n = n + square(curves[i].at(t));
    return n;
}
bool regular(const Curves &curves, Interval t, unsigned depth = 0) {
    if (rotation_norm(curves, t).lo > 0)
        return true;
    if (depth == 18)
        return false;
    const double mid = t.center();
    return regular(curves, {t.lo, mid}, depth + 1) && regular(curves, {mid, t.hi}, depth + 1);
}
} // namespace

stratified::RigidPath enclose_free_trial(const State &start, const State &end, size_t first, Vec local_com) {
    const Interval dt = Interval{end.time} - start.time;
    if (!(std::isfinite(start.time) && std::isfinite(end.time) && dt.lo > 0))
        throw std::invalid_argument("invalid Hermite time interval");
    for (double x : local_com)
        if (!std::isfinite(x))
            throw std::invalid_argument("invalid local COM");
    for (auto *v : {&start.q, &start.v, &end.q, &end.v})
        if (first > v->size() || v->size() - first < 7)
            throw std::invalid_argument("missing free-body coordinates");
    Curves curves;
    for (size_t i = 0; i < 7; ++i) {
        const size_t j = first + i;
        for (double x : {start.q[j], end.q[j], start.v[j], end.v[j]})
            if (!std::isfinite(x))
                throw std::invalid_argument("invalid free-body state");
        const Interval delta = Interval{end.q[j]} - start.q[j], a = dt * start.v[j], b = dt * end.v[j];
        curves[i] = {{start.q[j], a, 3 * delta - 2 * a - b, -2 * delta + a + b}};
    }
    if (!regular(curves, {0, 1}))
        throw std::domain_error("quaternion path cannot be normalized throughout the trial");
    return [curves, local_com, dt, t0 = start.time, t1 = end.time](Interval time) {
        if (!(t0 <= time.lo && time.lo <= time.hi && time.hi <= t1))
            throw std::out_of_range("requested time outside the free-body trial");
        const Interval raw = (time - t0) / dt;
        const Interval s{std::max(0., raw.lo), std::min(1., raw.hi)};
        const Interval w = curves[3].at(s);
        const IVec v{curves[4].at(s), curves[5].at(s), curves[6].at(s)};
        const Interval n = rotation_norm(curves, s);
        stratified::Frame frame;
        for (auto &axis : frame.axes) {
            if (n.lo > 0) {
                axis = axis + (cross(v, axis) * w + cross(v, cross(v, axis))) * (Interval{2} / n);
                for (auto &a : axis)
                    a = {std::max(-1., a.lo), std::min(1., a.hi)};
            } else
                axis = {Interval{-1, 1}, Interval{-1, 1}, Interval{-1, 1}};
        }
        for (int i = 0; i < 3; ++i)
            frame.origin[i] = curves[i].at(s);
        for (int i = 0; i < 3; ++i)
            frame.origin = frame.origin - frame.axes[i] * local_com[i];
        return frame;
    };
}
} // namespace nc::dynamics
