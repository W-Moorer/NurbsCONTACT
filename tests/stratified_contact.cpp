#include "nurbscontact/stratified_contact.hpp"
#include <iostream>
#include <numbers>

namespace {
using namespace nc;
namespace st = nc::stratified;
void check(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
bool contains(IVec box, Vec p) {
    for (int i = 0; i < 3; ++i)
        if (!box[i].contains(p[i]))
            return false;
    return true;
}
Model sheet(Surface surface, Rect domain, TrimDomain trim = {}) {
    return {{{std::move(surface), domain, 1, 0}}, {std::move(trim)}};
}
st::Strata point(Vec p) {
    return {{3, 0, {}, [p](Rect) { return st::Bounds{exact(p)}; }}};
}
Plane plane() { return {exact({}), exact({1, 0, 0}), exact({0, 1, 0})}; }
BezierSurface rational_plane() {
    BezierSurface b{2, 2, {}, {{0, 1}, {0, 1}}};
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            b.poles.push_back(homogeneous(exact({double(i), double(j), 0}), double((1 + i) * (1 + 2 * j))));
    return b;
}
void rational_jets() {
    const auto b = rational_plane();
    const auto strata = st::compile(sheet(b, b.domain));
    check(strata.size() == 9, "untrimmed chart closure coverage");
    auto spans = sheet(b, {{0, .5}, {0, 1}});
    spans.patches.push_back({b, {{.5, 1}, {0, 1}}, 1, 0});
    const auto seam = st::compile(std::move(spans));
    for (double v : {0., 1.}) {
        std::array<bool, 2> found{};
        for (const auto &stratum : seam)
            if (stratum.source.origin == st::Origin::chart_corner &&
                contains(stratum.enclose({})->position, {2. / 3., v, 0}))
                found.at(stratum.source.patch) = true;
        check(found[0] && found[1], "shared rational span endpoint missing from one chart");
    }
    auto bounds = strata[0].enclose({{.15, .75}, {.1, .8}});
    check(bounds && !bounds->empty, "rational patch missing");
    for (double u : {.15, .35, .75})
        for (double v : {.1, .45, .8}) {
            check(contains(bounds->position, {2 * u / (1 + u), 3 * v / (1 + 2 * v), 0}),
                  "rational position out of enclosure");
            check(contains(bounds->tangents[0], {2 / ((1 + u) * (1 + u)), 0, 0}),
                  "rational u derivative out of enclosure");
            check(contains(bounds->tangents[1], {0, 3 / ((1 + 2 * v) * (1 + 2 * v)), 0}),
                  "rational v derivative out of enclosure");
        }
    // Rotating the second plane around an in-plane axis leaves a transverse
    // intersection inside both tested face charts throughout this interval.
    Rect r{{-1, 1}, {-1, 1}};
    st::Strata faces{st::compile(sheet(plane(), r)).front()};
    Motion moving;
    moving.axis = {1, 1, 0};
    moving.angle = .65;
    moving.angular_velocity = .1;
    auto cover = st::sweep(faces, st::rigid_motion(), faces, st::rigid_motion(moving), {0, 1});
    check(cover.transverse == 1 && cover.candidates.empty() && cover.time_resolved,
          "persistent transverse face crossing");
    check(cover.plane_transverse == 1, "planar normal did not eliminate face parameters");
    st::Strata piercing{{2, 1, {{-1, 1}, 0}, [](Rect r) {
                             st::Bounds b;
                             b.position = {0, 0, r.u};
                             b.tangents[0] = exact({0, 0, 1});
                             return b;
                         }}};
    for (bool swap : {false, true}) {
        const auto sweep = st::sweep(swap ? piercing : faces, st::rigid_motion(), swap ? faces : piercing,
                                     st::rigid_motion(), {0, 1});
        check(sweep.plane_transverse == 1 && sweep.candidates.empty(), "FE/EF height derivative exclusion");
    }
    st::Strata inside{strata.front()};
    Motion advance;
    advance.translation = {0, 0, -.5};
    advance.velocity = {0, 0, 1};
    auto curved = st::sweep(inside, st::rigid_motion(), point({.4, .5, 0}), st::rigid_motion(advance), {0, 1},
                            {.01, 5000, 5});
    check(curved.time_resolved && !curved.budget_exhausted &&
              std::any_of(curved.candidates.begin(), curved.candidates.end(),
                          [](const auto &c) { return c.time.contains(.5); }),
          "event on nonunit-weight spline lost");
}
void moving_plane_elimination() {
    const Rect domain{{-2, 2}, {-2, 2}};
    st::Strata a{st::compile(sheet(plane(), domain))[0]};
    auto spline = rational_plane();
    st::Strata b{st::compile(sheet(spline, spline.domain))[0]};
    check(b[0].plane.has_value(), "exact homogeneous carrier was lost");
    Motion common;
    common.axis = {1, 2, 3};
    common.angle = 1.1;
    common.angular_velocity = .7;
    common.velocity = {.1, .4, -.2};
    Motion relative;
    relative.translation = {.02, -.01, .15};
    relative.velocity = {.5, -.2, .3};
    relative.axis = {-1, 3, 2};
    relative.angular_velocity = 1.1;
    const auto base = st::rigid_motion(common), offset = st::rigid_motion(relative);
    const st::RigidPath other = [=](Interval t) {
        const auto f = base(t), g = offset(t);
        const auto rotate = [&](IVec v) { return f.axes[0] * v[0] + f.axes[1] * v[1] + f.axes[2] * v[2]; };
        return st::Frame{f.origin + rotate(g.origin),
                         {rotate(g.axes[0]), rotate(g.axes[1]), rotate(g.axes[2])}};
    };
    const auto s = st::sweep(a, base, b, other, {0, .001}, {.00001, 5, 4});
    check(s.plane_separated == 1 && s.visited == 1 && s.candidates.empty(),
          "6-DoF relative plane height exclusion");
    // A genuine curved positive-weight tensor-product extrusion. At u=1/2
    // the planar conic has x=y=2/3; translating a point through that height
    // would miss the face if the surface were flattened onto its corner plane.
    BezierSurface conic{3, 2, {}, {{0, 1}, {0, 1}}};
    for (Vec p : {Vec{1, 0, 0}, Vec{1, 1, 0}, Vec{0, 1, 0}})
        for (int z : {0, 1}) {
            p[2] = z;
            conic.poles.push_back(homogeneous(exact(p), p[0] + p[1] == 2 ? .5 : 1.));
        }
    st::Strata shell{st::compile(sheet(conic, conic.domain))[0]};
    check(!shell[0].plane, "curved surface falsely certified planar");
    st::RigidPath travel = [](Interval t) {
        st::Frame f;
        const auto h = Interval{1} / 6 + t;
        f.origin = {h, h, .5};
        return f;
    };
    auto hit = st::sweep(shell, st::rigid_motion(), point({}), travel, {0, 1}, {.005, 10000, 8});
    check(hit.time_resolved && std::any_of(hit.candidates.begin(), hit.candidates.end(),
                                           [](const auto &c) {
                                               return c.time.contains(.5) && c.parameters_a.u.contains(.5) &&
                                                      c.parameters_a.v.contains(.5);
                                           }),
          "curved rational contact at interior material coordinates lost");
}
TrimDomain holed() {
    TrimDomain trim;
    for (const auto &corners :
         std::vector<std::vector<Vec>>{{{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}},
                                       {{-.3, 0, 0}, {0, .3, 0}, {.3, 0, 0}, {0, -.3, 0}}}) {
        auto &loop = trim.loops.emplace_back();
        for (std::size_t i = 0; i < corners.size(); ++i) {
            auto a = homogeneous(exact(corners[i]), 1),
                 b = homogeneous(exact(corners[(i + 1) % corners.size()]), 2);
            loop.push_back({BezierCurve{{a, b}}});
        }
    }
    return trim;
}
void trimmed() {
    auto m = sheet(plane(), {{-1, 1}, {-1, 1}}, holed());
    auto a = st::compile(m);
    check(a[0].enclose({{-.05, .05}, {-.05, .05}})->empty, "diamond hole classified material");
    Motion moving;
    moving.translation = {0, 0, -.5};
    moving.velocity = {0, 0, 1};
    for (double x : {0., .3, .6}) {
        auto cover = st::sweep(a, st::rigid_motion(), point({x, 0, 0}), st::rigid_motion(moving), {0, 1},
                               {.002, 100000, 12});
        check(!cover.budget_exhausted && cover.time_resolved, "trimmed control budget/time");
        const auto has = [&](int dim) {
            return std::any_of(cover.candidates.begin(), cover.candidates.end(),
                               [&](const auto &c) { return a[c.a].dimension == dim && c.time.contains(.5); });
        };
        if (x == 0)
            check(cover.candidates.empty(), "point passing through hole retained");
        if (x == .3)
            check(has(0) && has(1), "diamond vertex and edge event lost");
        if (x == .6)
            check(has(2), "face interior event lost");
    }
    // Distinct spans on the same CAD face must retain their common seam.
    m.patches[0].domain.u.hi = 0;
    m.patches.push_back({plane(), {{0, 1}, {-1, 1}}, 1, 0});
    auto joined = st::compile(m);
    auto seam = st::sweep(joined, st::rigid_motion(), point({0, .6, 0}), st::rigid_motion(moving), {0, 1},
                          {.01, 50000, 8});
    std::size_t edges = 0;
    for (const auto &c : seam.candidates)
        if (joined[c.a].dimension == 1 && c.time.contains(.5))
            ++edges;
    check(edges >= 2 && seam.time_resolved, "internal material chart seam lost");
    // A crossing of p-curves away from their stored endpoints can create a
    // vertex of the even-odd domain. Its edge tangent cannot prune this cell.
    TrimDomain crossed;
    const std::array<Vec, 4> path{{{-.5, -.5, 0}, {.5, .5, 0}, {-.5, .5, 0}, {.5, -.5, 0}}};
    crossed.loops.emplace_back();
    for (std::size_t i = 0; i < path.size(); ++i)
        crossed.loops[0].push_back(
            {BezierCurve{{homogeneous(exact(path[i])), homogeneous(exact(path[(i + 1) % 4]))}}});
    const auto bow = st::compile(sheet(plane(), {{-1, 1}, {-1, 1}}, crossed));
    auto crossing = std::find_if(bow.begin(), bow.end(), [](const auto &s) {
        return s.source.origin == st::Origin::trim_curve && s.source.curve == 0;
    });
    check(crossing != bow.end() && !crossing->enclose({.5, 0})->regular_chart,
          "implicit p-curve crossing vertex omitted");
}
void rotation_and_budget() {
    Motion m;
    m.axis = {1, 1, 1};
    m.angular_velocity = 2 * std::numbers::pi / 3;
    const auto still = st::rigid_motion(), rotation = st::rigid_motion(m);
    auto covered = st::sweep(point({0, 1, 0}), still, point({1, 0, 0}), rotation, {0, 2}, {.0005, 1500, 2});
    check(!covered.budget_exhausted && covered.time_resolved && covered.candidates.size() < 16,
          "arbitrary-axis rotating point time resolution");
    check(std::any_of(covered.candidates.begin(), covered.candidates.end(),
                      [](const auto &c) { return c.time.contains(1); }),
          "arbitrary-axis collision lost");
    // Four permanently coincident vertex pairs. At every budget, each time
    // sample of each pair must be represented by either a box or the suffix.
    auto duplicated = point({});
    duplicated.push_back(duplicated.front());
    for (std::size_t budget : {0, 1, 3, 130}) {
        const auto sweep = st::sweep(duplicated, still, duplicated, still, {0, 1}, {.07, budget, 7});
        check(sweep.visited <= budget, "exceeded work budget");
        check(sweep.budget_exhausted == (budget < 130) && sweep.time_resolved == (budget >= 130),
              "incorrect completion flags");
        for (std::size_t i = 0; i < 4; ++i)
            for (double t : {0., .37, .51, .99, 1.})
                check(i >= sweep.first_unvisited_pair ||
                          std::any_of(sweep.candidates.begin(), sweep.candidates.end(),
                                      [&](const auto &c) { return c.a * 2 + c.b == i && c.time.contains(t); }),
                      "discarded node or unvisited root pair");
    }
    auto invalid = rational_plane();
    invalid.poles[0][3] = {-1, 1};
    const auto fallback =
        st::sweep(st::compile(sheet(invalid, invalid.domain)), still, point({}), still, {0, 1});
    check(fallback.unknown == 1 && !fallback.time_resolved && fallback.candidates.size() == 1 &&
              fallback.candidates[0].time.width() == 1,
          "unsupported weights must retain entire time interval");
}
} // namespace
int main() {
    try {
        rational_jets();
        moving_plane_elimination();
        trimmed();
        rotation_and_budget();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
