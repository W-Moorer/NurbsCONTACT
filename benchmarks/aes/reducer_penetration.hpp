#pragma once

#include "nurbscontact/contact_dynamics.hpp"
#include <filesystem>

namespace nc::bench {
std::shared_ptr<const dynamics::PairRegionQuery> penetration_query(const std::filesystem::path &a,
                                                                   const std::filesystem::path &b,
                                                                   double depth_limit, unsigned sample_order);
}
