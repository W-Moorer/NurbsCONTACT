#include "nurbscontact/stratified_contact.hpp"
#include <limits>

namespace nc::stratified {
namespace {
bool finite(Interval x) { return std::isfinite(x.lo) && std::isfinite(x.hi) && x.lo <= x.hi; }
bool finite(IVec p) { return finite(p[0]) && finite(p[1]) && finite(p[2]); }
bool valid_poles(const std::vector<HPoint> &poles) {
    return !poles.empty() && std::all_of(poles.begin(), poles.end(), [](const HPoint &p) {
        return std::all_of(p.begin(), p.end(), [](Interval x) { return finite(x); }) && p[3].lo > 0;
    });
}
bool valid(const Surface &s) {
    if (const auto *b = std::get_if<BezierSurface>(&s))
        return b->nu >= 2 && b->nv >= 2 && b->poles.size() / b->nv == b->nu && b->poles.size() % b->nv == 0 &&
               valid_poles(b->poles) && finite(b->domain.u) && finite(b->domain.v) && b->domain.u.width() > 0 &&
               b->domain.v.width() > 0;
    if (const auto *p = std::get_if<Plane>(&s))
        return finite(p->origin) && finite(p->x) && finite(p->y);
    if (const auto *p = std::get_if<Cylinder>(&s))
        return finite(p->origin) && finite(p->x) && finite(p->y) && finite(p->z) && finite(p->radius);
    const auto &p = std::get<Revolved>(s);
    return finite(p.origin) && finite(p.x) && finite(p.y) && finite(p.z) && finite(p.radius) &&
           finite(p.radial_slope) && finite(p.height_slope) && finite(p.meridian_radius);
}
bool valid(const TrimDomain &trim) {
    for (const auto &loop : trim.loops) {
        if (loop.empty())
            return false;
        for (const auto &edge : loop) {
            if (const auto *b = std::get_if<BezierCurve>(&edge.geometry); b && !valid_poles(b->poles))
                return false;
            if (const auto *a = std::get_if<Arc>(&edge.geometry);
                a && !(finite(a->center) && finite(a->x) && finite(a->y) && finite(a->angles)))
                return false;
        }
        auto previous = evaluate(loop.back().geometry, 1);
        for (const auto &edge : loop) {
            const auto next = evaluate(edge.geometry, 0);
            if (!finite(previous) || !finite(next) || disjoint(previous[0], next[0]) ||
                disjoint(previous[1], next[1]))
                return false;
            previous = evaluate(edge.geometry, 1);
        }
    }
    return true;
}
Interval intersection(Interval a, Interval b) { return {std::max(a.lo, b.lo), std::min(a.hi, b.hi)}; }
bool outside(Rect r) { return r.u.lo > r.u.hi || r.v.lo > r.v.hi; }
Interval normalized(double p, Interval span) {
    if (p == span.lo)
        return 0;
    if (p == span.hi)
        return 1;
    return intersection((Interval{p} - span.lo) / (Interval{span.hi} - span.lo), {0, 1});
}
HPoint difference(const HPoint &p, const HPoint &q, Interval scale) {
    HPoint h;
    for (int k = 0; k < 4; ++k)
        h[k] = (p[k] - q[k]) * scale;
    return h;
}
HPoint range(const std::vector<HPoint> &net) {
    auto h = net.front();
    for (const auto &p : net)
        for (int k = 0; k < 4; ++k)
            h[k] = hull(h[k], p[k]);
    return h;
}
IVec cartesian_derivative(HPoint h, IVec p, Interval weight) {
    return (IVec{h[0], h[1], h[2]} - p * h[3]) / weight;
}
// Restrict in homogeneous coordinates before taking a convex hull. The
// derivative control nets are ordinary polynomials, including their fourth
// coordinate; no positive-weight assumption is made on those nets.
std::vector<HPoint> restrict_net(const std::vector<HPoint> &net, std::size_t nu, std::size_t nv, Rect span,
                                 Rect r) {
    const auto ua = normalized(r.u.lo, span.u), ub = normalized(r.u.hi, span.u);
    const auto va = normalized(r.v.lo, span.v), vb = normalized(r.v.hi, span.v);
    std::vector<BezierCurve> columns(nv);
    for (std::size_t i = 0; i < nu; ++i) {
        auto begin = net.begin() + static_cast<std::ptrdiff_t>(i * nv);
        auto row = BezierCurve{{begin, begin + static_cast<std::ptrdiff_t>(nv)}}.restrict(va, vb);
        for (std::size_t j = 0; j < nv; ++j)
            columns[j].poles.push_back(row.poles[j]);
    }
    std::vector<HPoint> result;
    result.reserve(nu * nv);
    for (const auto &col : columns) {
        auto restricted = col.restrict(ua, ub);
        result.insert(result.end(), restricted.poles.begin(), restricted.poles.end());
    }
    return result;
}
struct RationalJets {
    std::vector<HPoint> du, dv;
    explicit RationalJets(const BezierSurface &s) {
        const Interval su = Interval{double(s.nu - 1)} / (Interval{s.domain.u.hi} - s.domain.u.lo);
        const Interval sv = Interval{double(s.nv - 1)} / (Interval{s.domain.v.hi} - s.domain.v.lo);
        for (std::size_t i = 0; i < s.nu; ++i)
            for (std::size_t j = 0; j < s.nv; ++j) {
                const auto k = i * s.nv + j;
                if (i + 1 < s.nu)
                    du.push_back(difference(s.poles[k + s.nv], s.poles[k], su));
                if (j + 1 < s.nv)
                    dv.push_back(difference(s.poles[k + 1], s.poles[k], sv));
            }
    }
    Bounds bound(const BezierSurface &s, Rect r) const {
        const auto net = restrict_net(s.poles, s.nu, s.nv, s.domain, r);
        const auto weight = range(net)[3];
        if (weight.lo <= 0)
            throw std::domain_error("rational weight enclosure");
        IVec p = cartesian(net.front());
        for (const auto &pole : net)
            p = hull(p, cartesian(pole));
        const auto hu = range(restrict_net(du, s.nu - 1, s.nv, s.domain, r));
        const auto hv = range(restrict_net(dv, s.nu, s.nv - 1, s.domain, r));
        return {p, {cartesian_derivative(hu, p, weight), cartesian_derivative(hv, p, weight)}};
    }
};
Bounds surface_bounds(const Surface &s, const RationalJets *jets, Rect r) {
    if (auto b = std::get_if<BezierSurface>(&s))
        return jets->bound(*b, r);
    if (auto p = std::get_if<Plane>(&s))
        return {p->eval({r.u, r.v}), {p->x, p->y}};
    const auto sc = sin_cos(r.u);
    if (auto c = std::get_if<Cylinder>(&s)) {
        return {c->eval({r.u, r.v}), {(c->y * sc.cos - c->x * sc.sin) * c->radius, c->z}};
    }
    const auto &v = std::get<Revolved>(s);
    const auto meridian = v.meridian_radius.is_zero() ? SinCos{0, 1} : sin_cos(r.v);
    const auto radius = v.radius + v.radial_slope * r.v + v.meridian_radius * meridian.cos;
    const auto radial = v.x * sc.cos + v.y * sc.sin;
    return {v.eval({r.u, r.v}),
            {(v.y * sc.cos - v.x * sc.sin) * radius,
             radial * (v.radial_slope - v.meridian_radius * meridian.sin) +
                 v.z * (v.height_slope + v.meridian_radius * meridian.cos)}};
}
IVec curve_derivative(const Curve &c, Interval t) {
    if (const auto *a = std::get_if<Arc>(&c)) {
        const Interval delta =
            a->reversed ? Interval{a->angles.lo} - a->angles.hi : Interval{a->angles.hi} - a->angles.lo;
        const auto sc = sin_cos(Interval{a->reversed ? a->angles.hi : a->angles.lo} + delta * t);
        return (a->y * sc.cos - a->x * sc.sin) * delta;
    }
    const auto &curve = std::get<BezierCurve>(c);
    if (curve.poles.size() < 2)
        return {};
    BezierCurve derivative;
    for (std::size_t i = 1; i < curve.poles.size(); ++i)
        derivative.poles.push_back(
            difference(curve.poles[i], curve.poles[i - 1], double(curve.poles.size() - 1)));
    const auto sub = curve.restrict(t);
    return cartesian_derivative(range(derivative.restrict(t).poles), sub.box(), range(sub.poles)[3]);
}
bool simple_trim(const Curve &curve) {
    if (const auto *b = std::get_if<BezierCurve>(&curve); b && b->poles.size() <= 2)
        return true;
    if (const auto *a = std::get_if<Arc>(&curve)) {
        const auto determinant = a->x[0] * a->y[1] - a->x[1] * a->y[0];
        constexpr double two_pi_lower = 0x1.921fb54442d18p+2;
        return finite(determinant) && !determinant.contains(0) &&
               (Interval{a->angles.hi} - a->angles.lo).hi <= two_pi_lower;
    }
    try {
        const auto d = curve_derivative(curve, {0, 1});
        return (finite(d[0]) && !d[0].contains(0)) || (finite(d[1]) && !d[1].contains(0));
    } catch (const std::domain_error &) {
        return false;
    }
}
struct PatchData {
    std::shared_ptr<const Model> model;
    const FacePatch &patch;
    const TrimDomain &trim;
    std::optional<RationalJets> jets;
    Bounds surface(Rect r) const { return surface_bounds(patch.surface, jets ? &*jets : nullptr, r); }
};
Bounds empty_bounds() {
    Bounds b;
    b.empty = true;
    return b;
}
std::optional<CarrierPlane> carrier_plane(const Surface &s) {
    if (const auto *p = std::get_if<Plane>(&s))
        return CarrierPlane{p->origin, cross(p->x, p->y)};
    const auto *b = std::get_if<BezierSurface>(&s);
    if (!b)
        return {};
    // H_k - c W identically zero in the complete homogeneous net proves
    // an axis-aligned carrier for any positive-weight rational span.
    for (int k = 0; k < 3; ++k) {
        const double c = cartesian(b->poles.front())[k].center();
        if (std::all_of(b->poles.begin(), b->poles.end(),
                        [&](const HPoint &h) { return (h[k] - Interval{c} * h[3]).is_zero(); })) {
            CarrierPlane p;
            p.origin[k] = c;
            p.normal[k] = 1;
            return p;
        }
    }
    return {};
}
Interval project(const Surface &s, Rect r, IVec n) {
    if (const auto *p = std::get_if<Plane>(&s))
        return dot(n, p->origin) + dot(n, p->x) * r.u + dot(n, p->y) * r.v;
    const auto hull_points = support(s, r);
    auto range = dot(n, hull_points.front());
    for (const auto &p : hull_points)
        range = hull(range, dot(n, p));
    return range;
}
void add_patch(Strata &out, const std::shared_ptr<PatchData> &data) {
    const Rect domain = data->patch.domain;
    const auto id = data->patch.face_id;
    const auto patch = std::size_t(&data->patch - data->model->patches.data());
    out.push_back({id,
                   2,
                   domain,
                   [data](Rect r) {
                       const auto kind = data->trim.classify(r);
                       if (kind == TrimClass::outside)
                           return empty_bounds();
                       auto b = data->surface(r);
                       b.full_material = kind == TrimClass::inside;
                       return b;
                   },
                   {Origin::face, patch},
                   carrier_plane(data->patch.surface),
                   [data](Rect r, IVec n) { return project(data->patch.surface, r, n); }});
    // Include all chart seams, including artificial ones. At an intersection
    // between a seam and a trim the clipped edge may terminate at a vertex.
    // Suppress its rank rejection on any cell still touching that trim.
    for (int axis = 0; axis < 2; ++axis) {
        const auto fixed = axis ? domain.u : domain.v, varying = axis ? domain.v : domain.u;
        for (int end : {0, 1}) {
            const double level = end ? fixed.hi : fixed.lo;
            out.push_back({id,
                           1,
                           {varying, 0},
                           [=](Rect param) {
                               const Rect r = axis ? Rect{level, param.u} : Rect{param.u, level};
                               const auto kind = data->trim.classify(r);
                               if (kind == TrimClass::outside)
                                   return empty_bounds();
                               auto b = data->surface(r);
                               b.tangents[0] = b.tangents[axis];
                               b.regular_chart = kind == TrimClass::inside;
                               return b;
                           },
                           {Origin::chart_edge, patch, 0, 0, std::size_t(axis * 2 + end)}});
        }
    }
    for (double u : {domain.u.lo, domain.u.hi})
        for (double v : {domain.v.lo, domain.v.hi})
            out.push_back({id,
                           0,
                           {},
                           [=](Rect) {
                               if (data->trim.classify(Vec{u, v, 0}) == TrimClass::outside)
                                   return empty_bounds();
                               return data->surface({u, v});
                           },
                           {Origin::chart_corner, patch, 0, 0,
                            std::size_t(2 * (u == domain.u.hi) + (v == domain.v.hi))}});
    std::vector<std::pair<const Curve *, IVec>> trim_boxes;
    for (const auto &loop : data->trim.loops)
        for (const auto &edge : loop)
            trim_boxes.emplace_back(&edge.geometry, bounds(edge.geometry, {0, 1}));
    for (const auto &loop : data->trim.loops)
        for (const auto &edge : loop) {
            const Curve *curve = &edge.geometry;
            const auto whole = bounds(*curve, {0, 1});
            if (disjoint(whole[0], domain.u) || disjoint(whole[1], domain.v))
                continue;
            const auto loop_id = std::size_t(&loop - data->trim.loops.data());
            const auto curve_id = std::size_t(&edge - loop.data());
            std::vector<IVec> neighbors;
            for (const auto &[other, box] : trim_boxes)
                if (other != curve && !disjoint(whole[0], box[0]) && !disjoint(whole[1], box[1]))
                    neighbors.push_back(box);
            auto trim_chart = [data, domain, curve, simple = simple_trim(*curve),
                               neighbors = std::move(neighbors)](Interval t, bool tangent) {
                const auto uv = bounds(*curve, t);
                const Rect r{intersection(uv[0], domain.u), intersection(uv[1], domain.v)};
                if (outside(r))
                    return empty_bounds();
                auto b = data->surface(r);
                if (tangent) {
                    const auto d = curve_derivative(*curve, t);
                    b.tangents[0] = b.tangents[0] * d[0] + b.tangents[1] * d[1];
                    // A trim-curve intersection may be a material vertex
                    // even when it occurs away from the stored endpoints.
                    b.regular_chart =
                        simple && uv[0].lo > domain.u.lo && uv[0].hi < domain.u.hi && uv[1].lo > domain.v.lo &&
                        uv[1].hi < domain.v.hi &&
                        std::none_of(
                            neighbors.begin(), neighbors.end(),
                            [&](IVec box) { return !disjoint(uv[0], box[0]) && !disjoint(uv[1], box[1]); });
                }
                return b;
            };
            out.push_back({id,
                           1,
                           {{0, 1}, 0},
                           [trim_chart](Rect r) { return trim_chart(r.u, true); },
                           {Origin::trim_curve, patch, loop_id, curve_id}});
            for (double t : {0., 1.})
                out.push_back({id,
                               0,
                               {},
                               [trim_chart, t](Rect) { return trim_chart(t, false); },
                               {Origin::trim_endpoint, patch, loop_id, curve_id, std::size_t(t)}});
        }
}
IVec rotate(const Frame &f, IVec p) { return f.axes[0] * p[0] + f.axes[1] * p[1] + f.axes[2] * p[2]; }
bool nonzero(IVec p) {
    return std::any_of(p.begin(), p.end(), [](Interval x) { return finite(x) && !x.contains(0); });
}
bool regular(const Bounds &b, unsigned dim) {
    if (!b.regular_chart || dim == 0)
        return false;
    return dim == 2 ? nonzero(cross(b.tangents[0], b.tangents[1])) : nonzero(b.tangents[0]);
}
bool transverse(const Bounds &a, unsigned da, const Bounds &b, unsigned db) {
    if (da + db < 3 || !a.regular_chart || !b.regular_chart)
        return false;
    if (!regular(a, da) || !regular(b, db))
        return false;
    std::array<IVec, 4> columns;
    std::copy_n(a.tangents.begin(), da, columns.begin());
    std::copy_n(b.tangents.begin(), db, columns.begin() + da);
    for (unsigned i = 0; i < da + db; ++i)
        for (unsigned j = i + 1; j < da + db; ++j)
            for (unsigned k = j + 1; k < da + db; ++k) {
                const auto determinant = dot(columns[i], cross(columns[j], columns[k]));
                if (finite(determinant) && !determinant.contains(0))
                    return true;
            }
    return false;
}
struct PlacedBounds : Bounds {
    Bounds local;
    Frame frame;
};
enum class PlaneTest { possible, separated, transverse };
PlaneTest plane_test(const Stratum &a, const PlacedBounds &x, const Stratum &b, const PlacedBounds &y, Rect r) {
    if (!a.plane)
        return PlaneTest::possible;
    const auto &p = *a.plane;
    const auto world_normal = rotate(x.frame, p.normal);
    const IVec n{dot(world_normal, y.frame.axes[0]), dot(world_normal, y.frame.axes[1]),
                 dot(world_normal, y.frame.axes[2])};
    const auto offset = dot(world_normal, y.frame.origin - x.frame.origin) - dot(p.normal, p.origin);
    const auto excludes_zero = [&](Interval extent) {
        const auto height = offset + extent;
        return finite(extent) && finite(height) && !height.contains(0);
    };
    if (excludes_zero(dot(n, y.local.position)))
        return PlaneTest::separated;
    if (a.dimension == 2 && regular(x.local, 2) && regular(y.local, b.dimension)) {
        for (unsigned i = 0; i < b.dimension; ++i) {
            const auto derivative = dot(n, y.local.tangents[i]);
            if (finite(derivative) && !derivative.contains(0))
                return PlaneTest::transverse;
        }
    }
    if (b.projection) {
        try {
            if (excludes_zero(b.projection(r, n)))
                return PlaneTest::separated;
        } catch (const std::domain_error &) { /* The Cartesian enclosure still applies. */
        }
    }
    return PlaneTest::possible;
}
std::optional<PlacedBounds> world(const Stratum &s, const RigidPath &path, Rect r, Interval t) {
    try {
        if (!s.enclose || !path || s.dimension > 2)
            return {};
        auto b = s.enclose(r);
        if (!b)
            return {};
        if (b->empty)
            return PlacedBounds{*b, *b, {}};
        const auto local = *b;
        auto f = path(t);
        if (!finite(f.origin) || !std::all_of(f.axes.begin(), f.axes.end(), [](IVec v) { return finite(v); }))
            return {};
        b->position = f.origin + rotate(f, b->position);
        if (!finite(b->position))
            return {};
        for (unsigned i = 0; i < s.dimension; ++i) {
            b->tangents[i] = rotate(f, b->tangents[i]);
            if (!finite(b->tangents[i]))
                b->regular_chart = false;
        }
        return PlacedBounds{*b, local, f};
    } catch (const std::domain_error &) {
        return {};
    }
}
} // namespace

Strata compile(Model model) {
    auto owner = std::make_shared<const Model>(std::move(model));
    Strata result;
    std::vector<bool> valid_trims;
    valid_trims.reserve(owner->trims.size());
    for (const auto &trim : owner->trims)
        valid_trims.push_back(valid(trim));
    for (const auto &p : owner->patches) {
        bool usable = valid(p.surface) && p.trim_id < valid_trims.size() && valid_trims[p.trim_id] &&
                      finite(p.domain.u) && finite(p.domain.v) && p.domain.u.width() > 0 &&
                      p.domain.v.width() > 0;
        const auto *b = std::get_if<BezierSurface>(&p.surface);
        if (b)
            usable &= b->domain.u.lo <= p.domain.u.lo && p.domain.u.hi <= b->domain.u.hi &&
                      b->domain.v.lo <= p.domain.v.lo && p.domain.v.hi <= b->domain.v.hi;
        if (!usable) {
            result.push_back(
                {p.face_id, 2, p.domain, {}, {Origin::unknown_patch, std::size_t(&p - owner->patches.data())}});
            continue;
        }
        auto data = std::make_shared<PatchData>(PatchData{owner, p, owner->trims[p.trim_id], {}});
        if (b)
            data->jets.emplace(*b);
        add_patch(result, data);
    }
    return result;
}
RigidPath rigid_motion(const Motion &motion) {
    const auto v = exact(motion.axis);
    const bool fixed_orientation = motion.angle == 0 && motion.angular_velocity == 0;
    const auto len = norm(v);
    if (!fixed_orientation && !(len.lo > 0 && finite(len)))
        return {};
    const IVec axis = fixed_orientation ? IVec{} : v / len;
    return [=](Interval time) {
        Frame f;
        f.origin = exact(motion.translation) + exact(motion.velocity) * time;
        if (!fixed_orientation) {
            const auto sc = sin_cos(Interval{motion.angle} + Interval{motion.angular_velocity} * time);
            for (auto &e : f.axes)
                e = e * sc.cos + cross(axis, e) * sc.sin + axis * (dot(axis, e) * (Interval{1} - sc.cos));
        }
        return f;
    };
}
SweepResult sweep(const Strata &a, const RigidPath &path_a, const Strata &b, const RigidPath &path_b,
                  Interval time, const Options &options) {
    if (!finite(time) || !(options.time_tolerance > 0 && std::isfinite(options.time_tolerance)))
        throw std::invalid_argument("invalid stratified time bounds");
    if (b.size() && a.size() > std::numeric_limits<std::size_t>::max() / b.size())
        throw std::length_error("stratum pair index overflow");
    const auto pairs = a.size() * b.size();
    SweepResult result;
    result.root_time = time;
    struct Node {
        Candidate box;
        unsigned spatial{}, depth{};
    };
    std::vector<Node> active;
    struct CachedRoot {
        bool ready{};
        std::optional<PlacedBounds> bounds;
    };
    std::vector<CachedRoot> roots_a(a.size()), roots_b(b.size());
    const auto enclose = [&](const Stratum &s, const RigidPath &path, Rect r, Interval t, bool root,
                             CachedRoot &cache) {
        if (!root)
            return world(s, path, r, t);
        if (!cache.ready) {
            cache.bounds = world(s, path, r, t);
            cache.ready = true;
        }
        return cache.bounds;
    };
    auto retain = [&](Candidate box) {
        result.time_resolved &= (Interval{box.time.hi} - box.time.lo).hi <= options.time_tolerance;
        result.candidates.push_back(box);
    };
    while (result.visited < options.node_budget && (result.first_unvisited_pair < pairs || !active.empty())) {
        if (active.empty()) {
            const auto pair = result.first_unvisited_pair++;
            const auto i = pair / b.size(), j = pair % b.size();
            active.push_back({{i, j, a[i].domain, b[j].domain, time}});
        }
        auto node = active.back();
        active.pop_back();
        auto &c = node.box;
        ++result.visited;
        const auto x = enclose(a[c.a], path_a, c.parameters_a, c.time, node.depth == 0, roots_a[c.a]);
        const auto y = enclose(b[c.b], path_b, c.parameters_b, c.time, node.depth == 0, roots_b[c.b]);
        if ((x && x->empty) || (y && y->empty)) {
            ++result.empty_or_separated;
            continue;
        }
        if (!x || !y) {
            ++result.unknown;
            retain(c);
            continue;
        }
        if (disjoint(x->position[0], y->position[0]) || disjoint(x->position[1], y->position[1]) ||
            disjoint(x->position[2], y->position[2])) {
            ++result.empty_or_separated;
            continue;
        }
        auto plane = plane_test(a[c.a], *x, b[c.b], *y, c.parameters_b);
        if (plane == PlaneTest::possible)
            plane = plane_test(b[c.b], *y, a[c.a], *x, c.parameters_a);
        if (plane == PlaneTest::separated) {
            ++result.plane_separated;
            ++result.empty_or_separated;
            continue;
        }
        if (plane == PlaneTest::transverse) {
            ++result.plane_transverse;
            ++result.transverse;
            continue;
        }
        if (transverse(*x, a[c.a].dimension, *y, b[c.b].dimension)) {
            ++result.transverse;
            continue;
        }
        if ((Interval{c.time.hi} - c.time.lo).hi <= options.time_tolerance) {
            retain(c);
            continue;
        }
        std::array<Interval *, 5> intervals{&c.parameters_a.u, &c.parameters_a.v, &c.parameters_b.u,
                                            &c.parameters_b.v, &c.time};
        const std::array full{a[c.a].domain.u, a[c.a].domain.v, b[c.b].domain.u, b[c.b].domain.v};
        std::size_t axis = 4;
        const bool planar_a = a[c.a].dimension == 2 && a[c.a].plane && x->full_material;
        const bool planar_b = b[c.b].dimension == 2 && b[c.b].plane && y->full_material;
        if (node.spatial < options.max_spatial_splits && node.depth % 2 == 0) {
            double largest = 0;
            for (std::size_t k = 0; k < 4; ++k) {
                // Infinite-plane incidence constraints eliminate both plane
                // parameters. Keep ordinary splits when its trim is mixed.
                if ((k < 2 && planar_a) || (k >= 2 && planar_b && !planar_a))
                    continue;
                if (k % 2 >= (k < 2 ? a[c.a].dimension : b[c.b].dimension))
                    continue;
                const auto v = *intervals[k];
                if (!(v.lo < v.center() && v.center() < v.hi))
                    continue;
                const double relative = v.width() / full[k].width();
                if (relative > largest) {
                    largest = relative;
                    axis = k;
                }
            }
        }
        auto &cut = *intervals[axis];
        const auto middle = cut.center();
        if (!(cut.lo < middle && middle < cut.hi)) {
            retain(c);
            continue;
        }
        ++node.depth;
        node.spatial += axis != 4;
        auto upper = node;
        std::array<Interval *, 5>{&upper.box.parameters_a.u, &upper.box.parameters_a.v,
                                  &upper.box.parameters_b.u, &upper.box.parameters_b.v, &upper.box.time}[axis]
            ->lo = middle;
        cut.hi = middle;
        active.push_back(std::move(upper));
        active.push_back(std::move(node));
    }
    result.budget_exhausted = !active.empty() || result.first_unvisited_pair < pairs;
    for (const auto &node : active)
        retain(node.box);
    if (result.first_unvisited_pair < pairs)
        result.time_resolved &= (Interval{time.hi} - time.lo).hi <= options.time_tolerance;
    return result;
}
} // namespace nc::stratified
