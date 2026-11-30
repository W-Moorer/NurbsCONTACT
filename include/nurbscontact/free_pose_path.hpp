#pragma once
#include "nurbscontact/hht.hpp"
#include "nurbscontact/stratified_contact.hpp"

namespace nc::dynamics {
// FreeRigidBody stores seven coordinates beginning at first (world COM,
// scalar-first homogeneous quaternion). The time argument is in seconds.
// The returned path encloses the normalized cubic Hermite interpolant between
// these two trial states. Rebuild it whenever the integrator changes a state.
stratified::RigidPath enclose_free_trial(const State &start, const State &end, std::size_t first = 0,
                                         Vec local_com = {});
} // namespace nc::dynamics
