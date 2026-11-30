#pragma once
#include "nurbscontact/query.hpp"
#include <functional>

namespace nc::stratified {

// Conservative enclosures on the supplied parameter rectangle. In dimension
// one the parameter is domain.u. A null optional means unknown geometry.
struct Bounds {
    IVec position{};
    std::array<IVec, 2> tangents{};
    bool empty{};
    bool regular_chart{true}; // false also covers an implicit trim/seam vertex
    bool full_material{true}; // false if a trim still cuts this parameter cell
};
enum class Origin { custom, face, chart_edge, chart_corner, trim_curve, trim_endpoint, unknown_patch };
struct Provenance {
    Origin origin{Origin::custom};
    std::size_t patch{}, loop{}, curve{}, local{};
};
struct CarrierPlane {
    IVec origin{}, normal{};
};
struct Stratum {
    std::size_t face_id{};
    unsigned dimension{};
    Rect domain{};
    std::function<std::optional<Bounds>(Rect)> enclose;
    Provenance source{};
    std::optional<CarrierPlane> plane;
    // Optional tighter material-space range of n.x on this cell.
    std::function<Interval(Rect, IVec)> projection;
};
using Strata = std::vector<Stratum>;
// All callbacks share ownership of an immutable material model.
Strata compile(Model model);

struct Frame {
    IVec origin{};
    std::array<IVec, 3> axes{exact({1, 0, 0}), exact({0, 1, 0}), exact({0, 0, 1})};
};
// Bounds on every translation component and every column of the rotation
// matrix for the entire time interval. Both bodies may move independently.
using RigidPath = std::function<Frame(Interval)>;
RigidPath rigid_motion(const Motion &motion = {});

struct Options {
    double time_tolerance{1e-4};
    std::size_t node_budget{100000};
    unsigned max_spatial_splits{8}; // per branch across both material charts
};
struct Candidate {
    std::size_t a{}, b{};
    Rect parameters_a{}, parameters_b{};
    Interval time{};
};
struct SweepResult {
    std::vector<Candidate> candidates;
    // Unvisited full-domain root pairs, lexicographic with b changing
    // fastest, indices [first_unvisited_pair, a.size()*b.size()).
    std::size_t first_unvisited_pair{};
    Interval root_time{};
    std::size_t visited{}, empty_or_separated{}, transverse{}, unknown{};
    std::size_t plane_separated{}, plane_transverse{};
    bool budget_exhausted{};
    bool time_resolved{true}; // every retained interval has the requested width
};
// Covers possible boundary-stratum tangencies and lower-dimensional
// incidences. Each retained box requires separate geometric and mechanical verification.
SweepResult sweep(const Strata &a, const RigidPath &path_a, const Strata &b, const RigidPath &path_b,
                  Interval time, const Options &options = {});
} // namespace nc::stratified
