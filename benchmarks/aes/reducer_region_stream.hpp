#pragma once

#include "nurbscontact/contact_dynamics.hpp"
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>

namespace nc::bench {
class StreamRegions final : public dynamics::PairRegionQuery {
    std::string first_, second_;
    inline static std::mutex stream_;
public:
    StreamRegions(std::string first, std::string second) : first_(std::move(first)), second_(std::move(second)) {}
    std::vector<dynamics::ContactRegion> regions(dynamics::ContactPose a, dynamics::ContactPose b,
                                                  dynamics::ContactWork&) const override {
        std::lock_guard guard(stream_);
        std::cout << "Q " << first_ << ' ' << second_ << std::setprecision(17);
        for (const auto& p : {a,b}) {
            for (double x : p.origin) std::cout << ' ' << x;
            for (double x : p.axis) std::cout << ' ' << x;
            std::cout << ' ' << p.angle;
        }
        std::cout << std::endl;
        std::string status;
        if (!(std::cin >> status)) throw std::runtime_error("region server closed");
        if (status=="U") throw dynamics::UnresolvedContact("unresolved sampled-P2 region");
        std::size_t count{};
        if (status!="OK" || !(std::cin >> count) || count>4096) throw std::runtime_error("invalid region reply");
        std::vector<dynamics::ContactRegion> result(count);
        for (auto& r : result) {
            for (auto v : {&r.point,&r.normal,&r.pressure_arm}) for (double& x : *v) {
                if (!(std::cin >> x) || !std::isfinite(x)) throw std::runtime_error("invalid contact vector");
            }
            if (!(std::cin >> r.depth_m) || !std::isfinite(r.depth_m) || r.depth_m<=0)
                throw std::runtime_error("invalid contact depth");
        }
        return result;
    }
    dynamics::SurfaceTransition transition(dynamics::ContactPose,dynamics::ContactPose,dynamics::ContactPose,
                                           dynamics::ContactPose,double) const override {
        throw std::logic_error("reducer region server only provides discrete queries");
    }
};
}
