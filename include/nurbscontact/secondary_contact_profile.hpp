#pragma once

#include "nurbscontact/contact_dynamics.hpp"

namespace nc::dynamics {

// A material span of a graph z(x), extruded over a constant width and
// opposed by a covering horizontal plane. Heights are the degree-two
// Bernstein controls; x is affine. The spans tile one connected face.
struct RuledProfileSpan {
    double left, right;
    std::array<double, 3> height;
};

// Six Lagrange nodes (vertices 0,1,2, then midsides 01,12,20) per element.
// Compile the rectangular trim, tiled by two P2 triangles, to its exact
// projected curve when their affine parameter maps and extrusions agree.
using ProfileTriangle = std::array<Vec, 6>;
RuledProfileSpan compiled_triangle_strip(const std::array<ProfileTriangle, 2>& elements);

class RuledProfileContact final : public PairRegionQuery {
public:
    explicit RuledProfileContact(std::vector<RuledProfileSpan> spans);
    // Thresholds include all endpoints and interior vertices of z(x).
    // They cover contact births/releases as well as joining at a ridge.
    const std::vector<double>& levels() const { return levels_; }
    std::vector<ContactRegion> regions(ContactPose rail, ContactPose shoe, ContactWork&) const override;
    SurfaceTransition transition(ContactPose, ContactPose, ContactPose, ContactPose, double) const override;

private:
    std::vector<RuledProfileSpan> spans_;
    std::vector<double> levels_;
};

} // namespace nc::dynamics
