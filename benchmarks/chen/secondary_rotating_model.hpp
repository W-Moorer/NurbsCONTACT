#pragma once

#include "nurbscontact/secondary_contact.hpp"
#include <array>
#include <cmath>
#include <numbers>
#include <vector>

namespace rotating {
using nc::Interval;
constexpr double height = .100, curve = 60, extent = .012, trim_y = .0388, start_angle = -.125, turn = .25;
constexpr double initial_speed = 25, inertia = .002, spring = 100000;
constexpr std::array<double, 2> ground_origin{.008, -.012};
struct Pad {
    double y, r;
};
constexpr std::array<Pad, 3> pads{{{-.025, .10165}, {.010, .10027}, {.040, .10027}}};
inline double vmax(Pad p) { return std::min(extent, trim_y - p.y); }
inline double edge(Pad p) { return std::min(0., vmax(p)); }

// Relative to the exact plane trim, rotation leaves material y unchanged.
// The minimizer in u is tan(theta)/(2*curve), interior for this trajectory.
inline Interval penetration(Pad p, Interval theta) {
    const auto sc = nc::sin_cos(theta);
    const auto v = Interval(edge(p));
    return (Interval(p.r) - Interval(curve) * nc::square(v)) * sc.cos - Interval(height) +
           nc::square(sc.sin) / (Interval(4 * curve) * sc.cos);
}
inline double penetration(Pad p, double theta) {
    const double c = std::cos(theta), s = std::sin(theta);
    return (p.r - curve * edge(p) * edge(p)) * c - height + s * s / (4 * curve * c);
}

struct Node {
    double x, w;
};
inline std::vector<Node> gauss(int n) {
    std::vector<Node> q(n);
    for (int i = 0; i < (n + 1) / 2; ++i) {
        double x = std::cos(std::numbers::pi * (i + .75) / (n + .5)), d = 0;
        for (int j = 0; j < 16; ++j) {
            double a = 1, b = x;
            for (int k = 2; k <= n; ++k) {
                const double c = ((2 * k - 1) * x * b - (k - 1) * a) / k;
                a = b;
                b = c;
            }
            d = n * (x * b - a) / (x * x - 1);
            const double step = b / d;
            x -= step;
            if (std::abs(step) < 1e-15)
                break;
        }
        const double w = 2 / ((1 - x * x) * d * d);
        q[i] = {-x, w};
        q[n - i - 1] = {x, w};
    }
    return q;
}

struct Region {
    double x, y, d;
};
inline Region region(Pad p, double theta, const std::vector<Node> &rule) {
    const double c = std::cos(theta), s = std::sin(theta), k = curve * c, u0 = std::tan(theta) / (2 * curve);
    const double D = p.r * c - height + s * s / (4 * k), rad = std::sqrt(std::max(0., D / k));
    const double lo = -rad, hi = std::min(rad, vmax(p));
    if (!(hi > lo))
        return {0, p.y, 0};
    if (std::abs(u0) + rad >= extent || rad >= extent)
        throw std::runtime_error("unsupported pad side clipping");
    const double jac = c + 2 * curve * u0 * s;
    double vol = 0, mx = 0, my = 0;
    // v=rad*sin(alpha) removes the circular endpoint singularities.
    const double a = -std::numbers::pi / 2, b = std::asin(std::clamp(hi / rad, -1., 1.));
    for (auto [xi, w] : rule) {
        const double z = std::midpoint(a, b) + .5 * (b - a) * xi, cz = std::cos(z), v = rad * std::sin(z);
        const double h = rad * cz, base = w * cz * h * h * h;
        const double xc = c * u0 + s * (-p.r + curve * (u0 * u0 + v * v));
        // depth-weighted transverse second moment of a parabolic slice = h²/5.
        vol += base;
        mx += base * (xc + 3 * curve * s * h * h / 5);
        my += base * v;
    }
    const double x = mx / vol, v = my / vol;
    const double xc = c * u0 + s * (-p.r + curve * (u0 * u0 + v * v));
    const double dx = x - xc;
    const double u = 2 * dx / (jac + std::sqrt(jac * jac + 4 * curve * s * dx));
    return {x, p.y + v, std::max(0., D - k * (u * u + v * v))};
}

// Vertical force; moments about rotor pivot and fixed base origin
// respectively. Coordinate z of either origin does not affect these moments.
using Load = std::array<double, 5>; // Fz(rotor), Mx(rotor), My(rotor), Mx(base), My(base)
inline Load wrench(double a, unsigned active, const std::vector<Node> &rule) {
    unsigned count = 0;
    for (unsigned i = 0; i < pads.size(); ++i)
        count += (active >> i) & 1;
    if (!count)
        throw std::runtime_error("lost primary support");
    Load f{};
    for (unsigned i = 0; i < pads.size(); ++i)
        if (active & (1u << i)) {
            const auto r = region(pads[i], a, rule);
            const double n = spring * r.d / count;
            f[0] += n;
            f[1] += r.y * n;
            f[2] -= r.x * n;
            f[3] -= (r.y - ground_origin[1]) * n;
            f[4] += (r.x - ground_origin[0]) * n;
        }
    return f;
}
} // namespace rotating
