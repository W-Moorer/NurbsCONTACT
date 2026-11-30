#include "../src/compiled_geometry.hpp"
#include "../src/contact_moments.hpp"
#include <chrono>
#include <fstream>
#include <iostream>

namespace {
using namespace nc;
using namespace nc::compiled;

void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
IVec point(Vec x) {
    return {Interval{x[0]}, Interval{x[1]}, Interval{x[2]}};
}

PartFile box(Vec half = {1, 1, 1}) {
    PartFile file;
    file.geometry.trims.emplace_back();
    for (int axis = 0; axis < 3; ++axis)
        for (int sign : {-1, 1}) {
            Vec center{}, x{}, y{}, lo = scale(half, -1), hi = half;
            center[axis] = lo[axis] = hi[axis] = sign * half[axis];
            const int u = (axis + 1) % 3, v = (axis + 2) % 3;
            x[u] = 1;
            y[v] = sign;
            const Rect domain{{-half[u], half[u]}, {-half[v], half[v]}};
            file.faces.push_back({domain, lo, hi, 1e-7, 1, true});
            file.geometry.patches.push_back(
                {Plane{point(center), point(x), point(y)}, domain, file.faces.size(), 0});
        }
    return file;
}
void overlap() {
    const auto file = std::filesystem::temp_directory_path() /
                      ("nc-contact-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".ncpart");
    struct Cleanup {
        std::filesystem::path file;
        ~Cleanup() {
            std::error_code e;
            std::filesystem::remove(file, e);
        }
    } cleanup{file};
    save(box(), file);
    auto a = load_solid(file), b = load_solid(file);
    auto pair = region_query(a, b, .0002);
    dynamics::ContactPose pa, pb;
    dynamics::ContactWork work;
    for (double angle : {0., .4, -.7, .4}) {
        pa.angle = pb.angle = angle;
        pb.origin = pa.rotate({.0019, 0, 0});
        auto regions = pair->regions(pa, pb, work);
        require(regions.size() == 1, "one connected overlapping box region expected");
        require(std::abs(regions[0].depth_m - .0001) < 1e-11, "wrong box penetration");
        require(dot3(regions[0].normal, pa.rotate({1, 0, 0})) > 1 - 1e-10, "wrong box normal");
        require(length(sub(regions[0].point, pa.rotate({.00095, 0, 0}))) < 1e-10, "wrong pressure centroid");
        pb.origin = pa.rotate({.0021, 0, 0});
        require(pair->regions(pa, pb, work).empty(), "a finite gap produced a load");
    }
    std::filesystem::resize_file(file, 16);
    try {
        (void)load_solid(file);
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("accepted a truncated part");
}
void split_and_swap() {
    auto split = box();
    const auto second = split.geometry.patches[1];
    auto right = split.faces[1];
    split.faces[1].domain.u.hi = 0;
    split.faces[1].hi[1] = 0;
    split.geometry.patches[1].domain = split.faces[1].domain;
    right.domain.u.lo = 0;
    right.lo[1] = 0;
    split.faces.push_back(right);
    split.geometry.patches.push_back({second.surface, right.domain, split.faces.size(), second.trim_id});
    auto divided = std::make_shared<Solid>(std::move(split), DiscoverySites::trim_boundary);
    auto plain = std::make_shared<Solid>(box(), DiscoverySites::trim_boundary);
    const LoadQuadrature rule{1e7, 1, 1e-6, 1e-8, 0, true};
    auto forward = region_query(divided, plain, .0002, rule);
    auto reverse = region_query(plain, divided, .0002, rule);
    dynamics::ContactPose a, b;
    dynamics::ContactWork work;
    for (double angle : {0., .2, -.4, .2}) {
        a.angle = b.angle = angle;
        b.origin = a.rotate({.0019, 0, 0});
        const auto left = forward->regions(a, b, work), right_side = reverse->regions(b, a, work);
        require(left.size() == 1 && right_side.size() == 1, "split face duplicated contact");
        auto check = [&](const dynamics::ContactRegion &r, double sign) {
            const Vec f = scale(r.normal, rule.stiffness * r.depth_m);
            const Vec moment = add(cross3(r.point, f), scale(r.pressure_arm, length(f)));
            require(length(sub(f, a.rotate({sign * 1000, 0, 0}))) < 1e-6, "split or reversed force");
            require(length(moment) < 1e-8, "split or reversed moment about shared origin");
        };
        check(left.front(), 1);
        check(right_side.front(), -1);
    }
    require(work.cad_quadrature_converged == 8, "split box missed quadrature convergence");
}
TrimDomain square_annulus(double outer, double inner) {
    TrimDomain trim;
    for (double r : {outer, inner}) {
        std::array<Vec, 4> pts{{{-r, -r, 0}, {r, -r, 0}, {r, r, 0}, {-r, r, 0}}};
        trim.loops.emplace_back();
        for (int i = 0; i < 4; ++i)
            trim.loops.back().push_back(
                {BezierCurve{{homogeneous(point(pts[i])), homogeneous(point(pts[(i + 1) % 4]))}}, {}, {}, {}});
    }
    return trim;
}
void trims() {
    PartFile file;
    Rect domain{{-2, 2}, {-2, 2}};
    file.geometry.trims.push_back(square_annulus(2., .5));
    file.faces.push_back({domain, {-2, -2, 0}, {2, 2, 0}, 1e-7, 1, false});
    file.geometry.patches.push_back({Plane{point({}), point({1, 0, 0}), point({0, 1, 0})}, domain, 1, 0});
    Solid part(std::move(file));
    require(moments::compile(part.faces[0], {{-.8,.8},{-.8,.8}}).area == 0,
            "corner membership concealed a trim hole");
    require(moments::compile(part.faces[0], {{.7,1.1},{-.2,.2}}).area > 0,
            "an interior cell of a trimmed planar face was discarded");
    require(!part.first({.2, .1, -.1}, {0, 0, 1}, 1), "a hole generated a material exit");
    auto hit = part.first({.8, .1, -.1}, {0, 0, 1}, 1);
    require(hit && std::abs(hit->t - .1) < 1e-12, "lost the face surrounding the hole");
}
void two_regions_on_one_face_pair() {
    // A narrow bar rests across the opening of a square through-hole. Both
    // disconnected contact rectangles use the same two planar CAD faces.
    auto frame = box();
    frame.geometry.trims.push_back(square_annulus(1., .4));
    for (int id : {4, 5}) {
        frame.geometry.patches[id].trim_id = 1;
        frame.faces[id].rectangle = false;
    }
    auto bore = box({.4, .4, 1});
    for (int id = 0; id < 4; ++id) {
        auto info = bore.faces[id];
        info.orientation = -1;
        frame.faces.push_back(info);
        auto patch = bore.geometry.patches[id];
        patch.face_id = frame.faces.size();
        frame.geometry.patches.push_back(patch);
    }
    auto a = std::make_shared<Solid>(std::move(frame), DiscoverySites::trim_boundary);
    auto b = std::make_shared<Solid>(box({.8, .24, 1}), DiscoverySites::trim_boundary);
    auto pair = region_query(a, b, .00012, LoadQuadrature{1e7, 1, .05, .001, 96, true, false, true});
    dynamics::ContactWork work;
    dynamics::ContactPose pose;
    for (double shift : {0., .05, -.05, 0.}) {
        pose.origin = {.001 * shift, 0, .0019};
        GroupFaces faces;
        auto regions = pair->with_faces({}, pose, work, faces);
        require(regions.size() == 2 && faces[0] == faces[1] && faces[0].size() == 1,
                "disjoint supports on the same CAD face pair must remain separate");
        std::sort(regions.begin(), regions.end(), [](auto &l, auto &r) { return l.point[0] < r.point[0]; });
        Vec moment{};
        for (int i = 0; i < 2; ++i) {
            const auto &r = regions[i];
            const double center = (i ? .6 : -.6) + shift / 2.;
            require(std::abs(1000 * r.point[0] - center) < .015, "quadrature mixed disjoint support areas");
            const Vec f = scale(r.normal, .5e7 * r.depth_m);
            require(length(sub(f, {0, 0, 500})) < 1e-6, "wrong load on one side of the through-hole");
            moment = add(moment, add(cross3(r.point, f), scale(r.pressure_arm, length(f))));
        }
        require(std::abs(moment[1] + shift / 2.) < .01, "eccentric bar moment disagrees with analytic result");
    }
    require(work.cad_moment_cells == 0, "a multiply owned face pair bypassed region assignment");
}
void affine_box_load() {
    auto a = std::make_shared<Solid>(box(), DiscoverySites::trim_boundary);
    auto b = std::make_shared<Solid>(box({1.4, 1.4, 1}), DiscoverySites::trim_boundary);
    LoadQuadrature rule{1e7, 1, .01, .0001, 96, true};
    auto baseline = region_query(a, b, .00018, rule);
    rule.affine_moments = true;
    auto cached = region_query(a, b, .00018, rule);
    dynamics::ContactWork full, hybrid;
    for (double tilt : {0., .015, -.03, .035, -.025, 0.}) {
        dynamics::ContactPose pose{{.00008, -.00007, .0019}, {0, 1, 0}, tilt};
        for (int run = 0; run < 2; ++run) {
            std::vector<dynamics::ContactRegion> exact, direct;
            if (run % 2 == 0) {
                direct = baseline->regions({}, pose, full);
                exact = cached->regions({}, pose, hybrid);
            } else {
                exact = cached->regions({}, pose, hybrid);
                direct = baseline->regions({}, pose, full);
            }
            require(direct.size() == 1 && exact.size() == 1, "lost tilted box support");
            auto force = [&](const auto &r) { return scale(r.normal, rule.stiffness * r.depth_m); };
            auto moment = [&](const auto &r) {
                return add(cross3(r.point, force(r)), scale(r.pressure_arm, length(force(r))));
            };
            require(length(sub(force(direct[0]), force(exact[0]))) < .005, "incorrect affine box force");
            require(length(sub(moment(direct[0]), moment(exact[0]))) < 1e-5, "incorrect affine box moment");
            require(length(sub(direct[0].point, exact[0].point)) < 1.2e-8, "incorrect affine box centroid");
        }
    }
    require(hybrid.cad_moment_cells > 0 && hybrid.cad_quadrature_columns > 0 &&
                hybrid.cad_quadrature_columns + hybrid.cad_moment_columns_saved == full.cad_quadrature_columns,
            "whole-cell replacement did not account for quadrature columns");
}
void cylindrical_moments() {
    const double h = std::acos(-1.) / 6;
    const Rect sector{{-h, h}, {0, 10}}, sleeve{{-.7, .7}, {-1, 11}};
    const IVec o = point({}), x = point({1, 0, 0}), y = point({0, 1, 0}), z = point({0, 0, 1});
    auto sheet = [](Surface s, Rect domain, int orientation) {
        PartFile part;
        part.geometry.trims.emplace_back();
        part.faces.push_back({domain, {0, -35, -2}, {51, 35, 12}, 1e-7, orientation, true});
        part.geometry.patches.push_back({std::move(s), domain, 1, 0});
        return part;
    };
    Solid source(sheet(Cylinder{o, x, y, z, 50}, sector, 1));
    auto cone = sheet(Revolved{o, x, y, z, 49.995, -.0005, 1., 0.}, sleeve, -1);
    Solid target(cone);
    const auto rel = Placement::between({}, {});
    const auto cell = moments::compile(source.faces[0], sector);
    const auto depth = moments::certified_depth(source, 0, cell, target, 0, rel, .1);
    require(depth.has_value(), "coaxial radial exit was not certified");
    const auto q = moments::contract(cell, *depth);
    require(length(sub(q.area, {500, 0, 0})) < 1e-10 && length(sub(q.moment, {0, 2500, 0})) < 1e-9 &&
                std::abs(q.volume - 1.25 * std::acos(-1.)) < 1e-10 &&
                length(sub(q.centroid, {187.485416666667, 0, 21.816615649929})) < 1e-8,
            "wrong radial sector area, first moment, volume or depth-weighted first moment");
    // Query curved native surfaces throughout the actual material chart.
    for (double u : {-.5, 0., .5})
        for (double v : {.25, 5., 9.75}) {
            const auto j = source.faces[0].at({u, v});
            const Vec ray{-std::cos(u), -std::sin(u), 0};
            const auto hit = target.first(j.p, ray, .1);
            require(hit && std::abs(hit->t - (depth->mean + depth->half_v * (v - 5.) / 5.)) < 2e-12,
                    "native radial ray disagrees with affine branch");
        }
    auto offset = rel;
    offset.offset[0] = 1e-8;
    require(!moments::certified_depth(source, 0, cell, target, 0, offset, .1),
            "an eccentric sleeve reused coaxial moments");
    require(!moments::certified_depth(source, 0, cell, target, 0, rel, .009),
            "partial reach reused a whole sector");
    auto blocker = sheet(Cylinder{o, x, y, z, 49.998}, sleeve, 1);
    cone.faces.push_back(blocker.faces.front());
    cone.geometry.patches.push_back({blocker.geometry.patches.front().surface, sleeve, 2, 0});
    Solid blocked(std::move(cone));
    require(!moments::certified_depth(source, 0, cell, blocked, 0, rel, .1), "interposed face was ignored");
}
void curved_roots() {
    const Rect domain{{0, 1}, {0, 1}};
    for (bool rational : {false, true}) {
        PartFile file;
        file.geometry.trims.emplace_back();
        file.faces.push_back({domain, {0, 0, -.09}, {1, 1, .25}, 1e-7, 1, true});
        BezierSurface surface{4, 4, {}, domain};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                // Extrusion of z=(u-1/2)^2. V-dependent weights reparameterize
                // the extrusion without changing the two analytic crossings.
                const Vec pole{i / 3., j / 3., .25 - i / 3. + i * (i - 1) / 6.};
                surface.poles.push_back(homogeneous(point(pole), rational ? 1 + .1 * j : 1.));
            }
        file.geometry.patches.push_back({surface, domain, 1, 0});
        Solid solid(std::move(file));
        for (const double z : {.01, 1e-8, -1e-6}) {
            std::vector<RayRoot> hits;
            solid.faces[0].roots({0, .49, z}, {1, 0, 0}, 1, 1e-7, 0, hits);
            if (z < 0) {
                require(hits.empty(), "near-tangent miss generated a curved root");
                continue;
            }
            std::sort(hits.begin(), hits.end(), [](const auto &a, const auto &b) { return a.t < b.t; });
            require(hits.size() == 2, "lost a near-tangent root");
            require(std::abs(hits[0].t - (.5 - std::sqrt(z))) < 2e-6 &&
                        std::abs(hits[1].t - (.5 + std::sqrt(z))) < 2e-6,
                    "incorrect curved root positions");
        }
    }
}
} // namespace
int main() {
    try {
        overlap();
        split_and_swap();
        two_regions_on_one_face_pair();
        trims();
        curved_roots();
        affine_box_load();
        cylindrical_moments();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
