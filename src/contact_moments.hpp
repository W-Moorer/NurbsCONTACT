#pragma once
#include "compiled_geometry.hpp"

namespace nc::compiled {
namespace moments {
inline bool inside_material(const Face &face, Rect r) {
    const auto &domain = face.info.domain;
    if (!(r.u.lo >= domain.u.lo && r.u.hi <= domain.u.hi && r.v.lo >= domain.v.lo && r.v.hi <= domain.v.hi))
        return false;
    if (face.info.rectangle || face.boundary.empty())
        return true;
    bool clear = true;
    auto touch = [&](int) { clear = false; };
    face.trim_tree.visit(0, {{r.u.lo, r.v.lo, 0}, {r.u.hi, r.v.hi, 0}}, touch);
    return clear && face.trim->classify(Vec{r.u.center(), r.v.center(), 0}) == TrimClass::inside;
}
template <class SurfaceType> inline bool canonical_frame(const SurfaceType &s) {
    return midpoint(s.x) == Vec{1, 0, 0} && midpoint(s.y) == Vec{0, 1, 0} && midpoint(s.z) == Vec{0, 0, 1};
}
inline MomentCell compile(const Face &f, Rect r) {
    MomentCell cell{r};
    if (!f.analytic || !inside_material(f, r))
        return cell;
    const auto jet = f.at({r.u.center(), r.v.center()});
    Vec normal = cross3(jet.u, jet.v);
    const double metric = length(normal);
    if (!(metric > 0))
        return cell;
    normal = scale(normal, f.info.orientation / metric);
    cell.half_v = scale(jet.v, .5 * r.v.width());
    if (std::holds_alternative<Plane>(*f.analytic)) {
        cell.mean_point = jet.p;
        cell.mean_normal = normal;
        cell.half_u = scale(jet.u, .5 * r.u.width());
    } else if (auto cylinder = std::get_if<Cylinder>(f.analytic)) {
        if (!canonical_frame(*cylinder) || !(cylinder->radius.center() > 0))
            return cell;
        // Average the circular normal exactly in theta. Only d(z) is admitted.
        const double h = .5 * r.u.width();
        const Vec radial{std::cos(r.u.center()), std::sin(r.u.center()), 0};
        const Vec mean_radial = scale(radial, std::sin(h) / h);
        cell.mean_normal = scale(mean_radial, f.info.orientation);
        cell.mean_point = add(midpoint(cylinder->origin), scale(mean_radial, cylinder->radius.center()));
        cell.mean_point[2] += r.v.center();
    } else
        return cell;
    cell.area = metric * r.u.width() * r.v.width();
    return cell;
}
inline std::vector<MomentCell> compile_face(const Face &f) {
    std::vector<MomentCell> cells;
    if (!f.analytic ||
        !(std::holds_alternative<Plane>(*f.analytic) || std::holds_alternative<Cylinder>(*f.analytic)))
        return cells;
    auto range = [](Interval all, int k) {
        return Interval{std::lerp(all.lo, all.hi, double(k) / moment_divisions),
                        std::lerp(all.lo, all.hi, double(k + 1) / moment_divisions)};
    };
    for (int i = 0; i < moment_divisions; ++i)
        for (int j = 0; j < moment_divisions; ++j)
            cells.push_back(compile(f, {range(f.info.domain.u, i), range(f.info.domain.v, j)}));
    return cells;
}
struct Depth {
    double mean{}, half_u{}, half_v{};
};
struct Integral {
    Vec area{}, moment{}, centroid{};
    double volume{};
    double surface_area{};
};
inline Integral contract(const MomentCell &c, Depth d) {
    const Vec area = scale(c.mean_normal, c.area);
    const double mean_square = d.mean * d.mean + (d.half_u * d.half_u + d.half_v * d.half_v) / 3;
    const Vec covariance = scale(add(scale(c.half_u, d.half_u), scale(c.half_v, d.half_v)), 1. / 3);
    const Vec centroid =
        scale(sub(add(scale(c.mean_point, d.mean), covariance), scale(c.mean_normal, .5 * mean_square)), c.area);
    return {area, cross3(c.mean_point, area), centroid, c.area * d.mean, c.area};
}
inline IVec rotate(const Placement &t, IVec x) {
    return exact(t.cols[0]) * x[0] + exact(t.cols[1]) * x[1] + exact(t.cols[2]) * x[2];
}
inline void enclose(Box &b, IVec p) {
    b.include(Vec{p[0].lo, p[1].lo, p[2].lo});
    b.include(Vec{p[0].hi, p[1].hi, p[2].hi});
}
// An AABB may reject a valid cell at a face edge. It must enclose the
// *whole* column family, including its interiors and both endpoints.
inline bool only_face(const Solid &s, int id, Box b) {
    const double pad = s.boundary_padding;
    for (int k = 0; k < 3; ++k) {
        // Resolve the classification margin in the geometry's material frame.
        if (!(64 * std::numeric_limits<double>::epsilon() * std::max(std::abs(b.lo[k]), std::abs(b.hi[k])) < pad))
            return false;
        b.lo[k] = down(b.lo[k] - pad);
        b.hi[k] = up(b.hi[k] + pad);
    }
    bool clear = true;
    auto visit = [&](int other) {
        if (other != id)
            clear = false;
    };
    s.tree.visit(0, b, visit);
    return clear;
}
struct Branch {
    Depth depth;
    Box source_sweep, target_sweep;
};
inline std::optional<Branch> plane_branch(const Face &source, const Face &target, const MomentCell &cell,
                                          const Placement &rel, double reach, double margin) {
    const auto *s = std::get_if<Plane>(source.analytic), *t = std::get_if<Plane>(target.analytic);
    if (!s || !t)
        return {};
    const IVec x = exact(midpoint(t->x)), y = exact(midpoint(t->y)), n = cross(x, y);
    const auto ray = rotate(rel, exact(scale(cell.mean_normal, -1)));
    const auto den = dot(n, ray), normal_length = norm(n);
    if (!(normal_length.lo > 0 && (den * target.info.orientation).lo > std::max(1e-14, 1e-8 * normal_length.hi)))
        return {};
    Branch b;
    Rect footprint{{infinity, -infinity}, {infinity, -infinity}};
    auto cover = [&](Interval &h, Interval v) { h = hull(h, v); };
    const IVec origin = exact(midpoint(t->origin));
    // Position, depth, exit UV and re-evaluation residual are affine on this
    // source rectangle. Their extrema lie at corners, even for a tilted exit.
    for (double u : {cell.domain.u.lo, cell.domain.u.hi})
        for (double v : {cell.domain.v.lo, cell.domain.v.hi}) {
            const IVec p = exact(midpoint(s->origin)) + exact(midpoint(s->x)) * u + exact(midpoint(s->y)) * v;
            const IVec start = exact(rel.offset) + rotate(rel, p), delta = start - origin;
            const Interval depth = -dot(n, delta) / den;
            if (!(depth.lo > margin && depth.hi < reach - margin))
                return {};
            const IVec end = start + ray * depth, q = end - origin;
            // Account for both the true chart inverse and the orthonormal
            // projection used by the native plane ray routine.
            const auto uu = dot(q, x), vv = dot(q, y);
            const auto nn = dot(n, n);
            if (nn.lo <= 0 || norm(x * uu + y * vv - q).hi > 1e-7)
                return {};
            cover(footprint.u, hull(uu, dot(q, cross(y, n)) / nn));
            cover(footprint.v, hull(vv, dot(q, cross(n, x)) / nn));
            enclose(b.source_sweep, p);
            enclose(b.source_sweep, p - exact(cell.mean_normal) * depth);
            enclose(b.target_sweep, start);
            enclose(b.target_sweep, end);
        }
    if (!inside_material(target, footprint))
        return {};
    const Vec normal = cross3(midpoint(t->x), midpoint(t->y));
    const double denominator = dot3(normal, rel.direction(scale(cell.mean_normal, -1)));
    b.depth = {dot3(normal, sub(midpoint(t->origin), rel.point(cell.mean_point))) / denominator,
               -dot3(normal, rel.direction(cell.half_u)) / denominator,
               -dot3(normal, rel.direction(cell.half_v)) / denominator};
    return b;
}
inline std::optional<Branch> radial_branch(const Face &source, const Face &target, const MomentCell &cell,
                                           const Placement &rel, double reach, double margin) {
    const auto *s = std::get_if<Cylinder>(source.analytic);
    if (!s || !canonical_frame(*s) || rel.cols != std::array<Vec, 3>{Vec{1, 0, 0}, Vec{0, 1, 0}, Vec{0, 0, 1}} ||
        rel.offset[0] != 0 || rel.offset[1] != 0 || target.info.orientation != -source.info.orientation)
        return {};
    Vec origin{};
    double r, dr = 0, dz = 1;
    if (const auto *t = std::get_if<Cylinder>(target.analytic)) {
        if (!canonical_frame(*t))
            return {};
        origin = midpoint(t->origin);
        r = t->radius.center();
    } else if (const auto *t = std::get_if<Revolved>(target.analytic)) {
        if (!canonical_frame(*t) || t->meridian_radius.center() != 0)
            return {};
        origin = midpoint(t->origin);
        r = t->radius.center();
        dr = t->radial_slope.center();
        dz = t->height_slope.center();
    } else
        return {};
    const auto source_origin = midpoint(s->origin);
    if (origin[0] != source_origin[0] || origin[1] != source_origin[1] || !(dz > 0) ||
        !(1 / std::hypot(1., dr / dz) > 1e-8) || !(s->radius.center() > reach + margin))
        return {};
    const Interval height_offset = Interval{source_origin[2]} + rel.offset[2] - origin[2];
    const Interval v = (cell.domain.v + height_offset) / dz;
    if (!(target.info.domain.u.width() <= 2 * std::acos(-1.) && inside_material(target, {cell.domain.u, v})))
        return {};
    const Interval radius = Interval{r} + Interval{dr} * v;
    const auto sign = source.info.orientation;
    const Interval depth = (Interval{s->radius.center()} - radius) * sign;
    if (!(radius.lo > margin && depth.lo > margin && depth.hi < reach - margin))
        return {};
    Branch b;
    const double z = cell.domain.v.center() + height_offset.center();
    b.depth = {sign * (s->radius.center() - (r + dr * z / dz)), 0, -sign * (dr / dz) * .5 * cell.domain.v.width()};
    const auto trig = sin_cos(cell.domain.u);
    const auto radii = hull(radius, s->radius.center());
    const IVec region = exact(source_origin) + IVec{radii * trig.cos, radii * trig.sin, cell.domain.v};
    enclose(b.source_sweep, region);
    enclose(b.target_sweep, region + exact(rel.offset));
    return b;
}
inline std::optional<Depth> certified_depth(const Solid &source, int id, const MomentCell &cell,
                                            const Solid &target, int exit, const Placement &rel, double reach) {
    const auto &a = source.faces[id], &b = target.faces[exit];
    if (!(cell.area > 0) || !a.analytic || !b.analytic)
        return {};
    const double margin = std::max(source.boundary_padding, target.boundary_padding);
    const auto branch = std::holds_alternative<Plane>(*a.analytic) ? plane_branch(a, b, cell, rel, reach, margin)
                                                                   : radial_branch(a, b, cell, rel, reach, margin);
    if (!branch || !only_face(source, id, branch->source_sweep) || !only_face(target, exit, branch->target_sweep))
        return {};
    return branch->depth;
}
} // namespace moments
} // namespace nc::compiled
