#include "reducer_penetration.hpp"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <map>
#include <unordered_map>

namespace nc::bench {
using namespace dynamics;
namespace {
using Indices = std::array<std::uint32_t, 3>;
struct Facet {
    Vec normal, u, v;
    double area;
};

// A short segment can only hit facets registered in cells touched by its bounding box.
// All boundaries are padded. Repeated candidates yield the same distance.
class RayGrid {
    using Cell = std::array<int, 3>;
    Vec origin_{};
    double inv_{};
    Cell shape_{};
    std::vector<std::size_t> offsets_;
    std::vector<std::uint32_t> faces_;

    Cell cell(Vec p) const {
        Cell c;
        for (int i = 0; i < 3; ++i)
            c[i] = std::clamp(static_cast<int>(std::floor((p[i] - origin_[i]) * inv_)), 0, shape_[i] - 1);
        return c;
    }
    template <class F> void cells(Vec lo, Vec hi, F visit) const {
        const auto a = cell(lo), b = cell(hi);
        for (int z = a[2]; z <= b[2]; ++z)
            for (int y = a[1]; y <= b[1]; ++y)
                for (int x = a[0]; x <= b[0]; ++x)
                    visit(static_cast<std::size_t>((z * shape_[1] + y) * shape_[0] + x));
    }

  public:
    void build(const std::vector<Triangle> &ts, double reach) {
        Vec lo = ts[0][0], hi = lo;
        for (const auto &t : ts)
            for (const auto &p : t)
                for (int d = 0; d < 3; ++d) {
                    lo[d] = std::min(lo[d], p[d]);
                    hi[d] = std::max(hi[d], p[d]);
                }
        const auto span = sub(hi, lo);
        const double width = std::max(2 * reach, *std::max_element(span.begin(), span.end()) / 256);
        inv_ = 1 / width;
        origin_ = lo;
        for (int i = 0; i < 3; ++i)
            shape_[i] = 1 + static_cast<int>(std::floor(span[i] * inv_));
        offsets_.resize(static_cast<std::size_t>(shape_[0]) * shape_[1] * shape_[2] + 1);
        const auto fill = [&](auto visit) {
            for (std::uint32_t i = 0; i < ts.size(); ++i) {
                Vec a, b;
                for (int d = 0; d < 3; ++d) {
                    a[d] = std::min({ts[i][0][d], ts[i][1][d], ts[i][2][d]}) - 1e-10;
                    b[d] = std::max({ts[i][0][d], ts[i][1][d], ts[i][2][d]}) + 1e-10;
                }
                cells(a, b, [&](auto k) { visit(k, i); });
            }
        };
        fill([&](auto k, auto) { ++offsets_[k + 1]; });
        for (std::size_t i = 1; i < offsets_.size(); ++i)
            offsets_[i] += offsets_[i - 1];
        faces_.resize(offsets_.back());
        auto next = offsets_;
        fill([&](auto k, auto i) { faces_[next[k]++] = i; });
    }
    std::optional<std::pair<double, std::size_t>> first(Vec p, Vec dir, double reach,
                                                        const std::vector<Triangle> &ts,
                                                        const std::vector<Facet> &fs,
                                                        TriangleStatistics &work) const {
        const Vec end = add(p, scale(dir, reach));
        Vec lo, hi;
        for (int d = 0; d < 3; ++d) {
            lo[d] = std::min(p[d], end[d]);
            hi[d] = std::max(p[d], end[d]);
        }
        double best = reach;
        std::size_t hit = ts.size();
        cells(lo, hi, [&](auto k) {
            ++work.nodes;
            work.triangles += offsets_[k + 1] - offsets_[k];
            for (auto j = offsets_[k]; j < offsets_[k + 1]; ++j) {
                const auto id = faces_[j];
                const auto &f = fs[id];
                const double angle = dot3(f.normal, dir);
                if (std::abs(angle) < 1e-12)
                    continue;
                const Vec delta = sub(p, ts[id][0]);
                const double t = -dot3(delta, f.normal) / angle;
                if (t < 0 || t > best || (t == best && id >= hit))
                    continue;
                const Vec q = add(delta, scale(dir, t));
                const double u = dot3(q, f.u), v = dot3(q, f.v);
                if (u < -2e-10 || v < -2e-10 || u + v > 1 + 2e-10)
                    continue;
                hit = id;
                best = t;
            }
        });
        if (hit == ts.size())
            return {};
        return std::pair{best, hit};
    }
};
struct Mesh {
    std::vector<Indices> ids;
    std::vector<Facet> facets;
    std::unique_ptr<TriangleBvh> tree;
    RayGrid grid;
    double lo_z = infinity, hi_z = -infinity, radius{};
    explicit Mesh(const std::filesystem::path &path, double reach) {
        std::ifstream file(path, std::ios::binary);
        std::array<char, 8> magic{};
        std::array<std::uint32_t, 2> counts{};
        const auto read = [&](auto *dest, std::size_t bytes) {
            if (!file.read(reinterpret_cast<char *>(dest), bytes))
                throw std::runtime_error("invalid ray mesh: " + path.string());
        };
        read(magic.data(), 8);
        read(counts.data(), 8);
        if (std::string_view(magic.data(), 8) != "NCRAY001" || !counts[0] || !counts[1] ||
            std::filesystem::file_size(path) != 16ULL + 24ULL * counts[0] + 12ULL * counts[1])
            throw std::runtime_error("invalid mesh header: " + path.string());
        std::vector<Vec> vertices(counts[0]);
        ids.resize(counts[1]);
        read(vertices.data(), vertices.size() * sizeof(Vec));
        read(ids.data(), ids.size() * sizeof(Indices));
        for (const auto &p : vertices) {
            for (double x : p)
                if (!std::isfinite(x))
                    throw std::runtime_error("invalid mesh vertex");
            radius = std::max(radius, std::hypot(p[0], p[1]));
            lo_z = std::min(lo_z, p[2]);
            hi_z = std::max(hi_z, p[2]);
        }
        std::vector<Triangle> triangles;
        triangles.reserve(ids.size());
        facets.reserve(ids.size());
        for (const auto &f : ids) {
            const Triangle t{vertices.at(f[0]), vertices.at(f[1]), vertices.at(f[2])};
            triangles.push_back(t);
            const auto e = sub(t[1], t[0]), h = sub(t[2], t[0]), c = cross3(e, h);
            const auto mag = length(c);
            if (!(mag > 0))
                throw std::runtime_error("degenerate mesh facet");
            const Vec n = scale(c, 1 / mag);
            facets.push_back({n, scale(cross3(h, n), 1 / mag), scale(cross3(n, e), 1 / mag), mag * .5});
        }
        grid.build(triangles, reach);
        tree = std::make_unique<TriangleBvh>(std::move(triangles));
    }
};

RigidPlacement relative(ContactPose a, ContactPose b) {
    RigidPlacement r;
    r.origin = a.inverse_rotate(sub(b.origin, a.origin));
    for (auto &axis : r.basis)
        axis = a.inverse_rotate(b.rotate(axis));
    return r;
}

struct Sum {
    Vec area{}, moment{}, first_volume{};
    double volume{};
    void add_sample(Vec p, Vec normal, double area_weight, double depth, int side) {
        const Vec signed_area = scale(normal, side ? -area_weight : area_weight);
        area = add(area, signed_area);
        moment = add(moment, cross3(p, signed_area));
        const double dv = area_weight * depth;
        volume += dv;
        first_volume = add(first_volume, scale(sub(p, scale(normal, .5 * depth)), dv));
    }
};

// Nodes are vertices of touched facets, tagged by their source body. A penetration
// line joins its base and target facets; neighboring active facets share nodes.
class Components {
    std::unordered_map<std::uint64_t, int> vertex_;
    std::vector<int> parent_;

  public:
    int root(int i) {
        while (parent_[i] != i) {
            parent_[i] = parent_[parent_[i]];
            i = parent_[i];
        }
        return i;
    }
    int join(const Indices &a, const Indices &b) {
        int component = -1;
        for (unsigned side = 0; side < 2; ++side)
            for (auto id : (side ? b : a)) {
                const auto key = (std::uint64_t(side) << 32) | id;
                auto [it, inserted] = vertex_.try_emplace(key, static_cast<int>(parent_.size()));
                if (inserted)
                    parent_.push_back(it->second);
                const int other = root(it->second);
                if (component < 0)
                    component = other;
                else
                    parent_[other] = component;
            }
        return component;
    }
};

class DirectPair final : public PairRegionQuery {
    Mesh meshes_[2];
    double reach_;
    std::vector<std::array<double, 2>> samples_;

  public:
    DirectPair(const std::filesystem::path &a, const std::filesystem::path &b, double limit, unsigned order)
        : meshes_{Mesh(a, 2 * limit), Mesh(b, 2 * limit)}, reach_(2 * limit) {
        if (!order || order > 32 || !(limit > 0))
            throw std::invalid_argument("invalid ray quadrature");
        for (unsigned i = 0; i < order; ++i)
            for (unsigned j = 0; i + j < order; ++j) {
                samples_.push_back({(i + 1. / 3) / order, (j + 1. / 3) / order});
                if (i + j + 1 < order)
                    samples_.push_back({(i + 2. / 3) / order, (j + 2. / 3) / order});
            }
    }
    std::size_t independent_mesh_faces() const override { return meshes_[0].ids.size() + meshes_[1].ids.size(); }
    std::vector<ContactRegion> regions(ContactPose a, ContactPose b, ContactWork &work) const override {
        const std::array poses{a, b};
        const std::array to_other{relative(b, a), relative(a, b)};
        if (std::abs(a.axis[0]) + std::abs(a.axis[1]) + std::abs(b.axis[0]) + std::abs(b.axis[1]) > 1e-12 ||
            std::abs(a.origin[2] + meshes_[0].lo_z - b.origin[2] - meshes_[1].lo_z) > 1e-10 ||
            std::abs(a.origin[2] + meshes_[0].hi_z - b.origin[2] - meshes_[1].hi_z) > 1e-10)
            throw std::invalid_argument("reducer direct rays require parallel shafts with common end planes");
        Components components;
        struct Sample {
            int component, side;
            Vec point, normal;
            double area, depth;
        };
        std::vector<Sample> active;
        for (int side = 0; side < 2; ++side) {
            const Mesh &base = meshes_[side];
            const Mesh &target = meshes_[1 - side];
            const double radius = target.radius + reach_ + 1e-12;
            const auto candidates = base.tree->cylinder_faces(to_other[1 - side].origin, radius);
            for (const auto face : candidates) {
                const auto &f = base.facets[face];
                const auto &tri = base.tree->triangles()[face];
                if (std::abs(f.normal[2]) > 1 - 1e-12 &&
                    (std::abs(tri[0][2] - base.lo_z) < 1e-10 || std::abs(tri[0][2] - base.hi_z) < 1e-10))
                    continue;
                const auto e = sub(tri[1], tri[0]), h = sub(tri[2], tri[0]);
                const Vec dir = to_other[side].rotate(scale(f.normal, -1));
                for (auto uv : samples_) {
                    const Vec local = add(tri[0], add(scale(e, uv[0]), scale(h, uv[1])));
                    const Vec p = to_other[side].point(local);
                    if (p[0] * p[0] + p[1] * p[1] > radius * radius)
                        continue;
                    const auto nearest =
                        target.grid.first(p, dir, reach_, target.tree->triangles(), target.facets, work.mesh);
                    if (!nearest || nearest->first < 1e-12 ||
                        dot3(dir, target.facets[nearest->second].normal) <= 0)
                        continue;
                    const auto &first = base.ids[face];
                    const auto &second = target.ids[nearest->second];
                    const int group = side ? components.join(second, first) : components.join(first, second);
                    active.push_back({group, side, poses[side].point(local), poses[side].rotate(f.normal),
                                      f.area / samples_.size(), nearest->first});
                }
            }
        }
        std::map<int, Sum> sums;
        for (const auto &s : active)
            sums[components.root(s.component)].add_sample(s.point, s.normal, s.area, s.depth, s.side);
        std::vector<ContactRegion> result;
        for (const auto &[id, sum] : sums) {
            const double mag = length(sum.area);
            if (!(mag > 0 && sum.volume > 0))
                throw UnresolvedContact("undefined direct-ray region");
            const Vec p = scale(sum.first_volume, 1 / sum.volume), normal = scale(sum.area, 1 / mag);
            double depth = 0;
            for (int side = 0; side < 2; ++side) {
                const auto &pose = poses[side];
                const Vec dir = pose.inverse_rotate(scale(normal, side ? -1. : 1.));
                Vec hit_normal{};
                auto t = meshes_[side].tree->ray_first(pose.inverse_rotate(sub(p, pose.origin)), dir, reach_,
                                                       work.mesh, &hit_normal);
                if (!t || *t <= 0 || dot3(hit_normal, dir) <= 0)
                    throw UnresolvedContact("unresolved direct-ray centroid chord");
                depth += *t;
            }
            result.push_back({p, normal, depth, sub(scale(sum.moment, 1 / mag), cross3(p, normal))});
        }
        return result;
    }
    SurfaceTransition transition(ContactPose, ContactPose, ContactPose, ContactPose, double) const override {
        throw std::logic_error("direct mesh benchmark uses discrete contact");
    }
};
} // namespace
std::shared_ptr<const PairRegionQuery>
penetration_query(const std::filesystem::path &a, const std::filesystem::path &b, double limit, unsigned order) {
    return std::make_shared<DirectPair>(a, b, limit, order);
}
} // namespace nc::bench
