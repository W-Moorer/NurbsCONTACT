#include "nurbscontact/contact_dynamics.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>

using namespace nc;
using namespace nc::dynamics;

namespace {
struct Body {
    std::string joint;
    Vec anchor{}, direction{};
    double mass{}, inertia{}, spring{}, damping{}, q0{}, v0{}, rest{}, bias{}, amplitude{}, pulse{};
};
struct Feature {
    std::string kind;
    int body{};
    Vec centre{}, normal{};
    double radius{};
};

// Exact directional height on a plane and centre distance for spherical profiles.
// The resulting regional witness goes through the project's usual force/torque assembly.
struct PrimitiveContact final : PairRegionQuery {
    Feature first, second;
    PrimitiveContact(Feature a, Feature b) : first(a), second(b) {}
    std::vector<ContactRegion> regions(ContactPose a, ContactPose b, ContactWork &) const override {
        const Vec p = a.point(first.centre), q = b.point(second.centre), v = sub(q, p);
        Vec n{};
        double distance;
        if (first.kind == "plane") {
            n = a.rotate(first.normal);
            distance = dot3(v, n) - second.radius;
        } else {
            const double len = length(v);
            if (len < 1e-12)
                throw std::runtime_error("coincident sphere centres");
            n = scale(v, 1. / len);
            distance = len - first.radius - second.radius;
        }
        if (distance >= 0)
            return {};
        return {{sub(q, scale(n, second.radius)), n, -distance}};
    }
    SurfaceTransition transition(ContactPose, ContactPose, ContactPose, ContactPose, double) const override {
        throw std::logic_error("this fixed-step comparison does not request continuous events");
    }
};

struct Scene {
    std::vector<Body> body;
    std::vector<ContactBodyState> state;
    std::vector<ContactPair> pairs;
    ContactWork work;
    double duration{}, step{}, output_step{};
    size_t watched{};

    explicit Scene(std::istream &in) {
        size_t nb, nf, np;
        double k;
        in >> nb >> nf >> np >> watched >> duration >> step >> output_step >> k;
        if (!in || nb == 0 || nf < 2 || watched >= np ||
            !(step > 0 && output_step >= step && duration >= output_step && k > 0))
            throw std::runtime_error("invalid problem header");
        body.resize(nb);
        state.resize(nb + 1);
        for (auto &b : state)
            b.derivative.resize(nb);
        for (size_t i = 0; i < nb; ++i) {
            auto &b = body[i];
            in >> b.joint >> b.anchor[0] >> b.anchor[2] >> b.direction[0] >> b.direction[2] >> b.mass >>
                b.inertia >> b.spring >> b.damping >> b.q0 >> b.v0 >> b.rest >> b.bias >> b.amplitude >>
                b.pulse;
            if (b.joint == "hinge")
                state[i + 1].derivative[i].angular = {0, 1, 0};
            else if (b.joint == "slide")
                state[i + 1].derivative[i].linear = b.direction;
            else
                throw std::runtime_error("unknown joint");
        }
        std::vector<Feature> features(nf);
        for (auto &f : features) {
            in >> f.kind >> f.body >> f.centre[0] >> f.centre[2] >> f.radius >> f.normal[0] >> f.normal[2];
            if (f.body < -1 || f.body >= static_cast<int>(nb) || (f.kind != "sphere" && f.kind != "plane"))
                throw std::runtime_error("invalid contact feature");
        }
        for (size_t i = 0; i < np; ++i) {
            size_t left, right;
            in >> left >> right;
            const auto &a = features.at(left), &b = features.at(right);
            if (b.kind != "sphere" || a.body == b.body)
                throw std::runtime_error("invalid feature pair");
            ContactPair pair{};
            pair.a = a.body + 1;
            pair.b = b.body + 1;
            pair.material = {k, 1, 0, 0, .01, .02};
            pair.regions = std::make_shared<PrimitiveContact>(a, b);
            pairs.push_back(pair);
        }
        if (!in)
            throw std::runtime_error("truncated scene");
    }

    Forces evaluate(const Vector &q, const Vector &v, double t, std::vector<ContactSample> *obs = nullptr) {
        const size_t n = body.size();
        Forces force{Vector(n), Vector(n * n), Vector(n * n)};
        for (size_t i = 0; i < n; ++i) {
            const auto &b = body[i];
            auto &p = state[i + 1].pose;
            p.origin = b.anchor;
            if (b.joint == "hinge") {
                p.axis = {0, 1, 0};
                p.angle = q[i];
            } else
                p.origin = add(p.origin, scale(b.direction, q[i]));
            const double drive =
                t < b.pulse ? b.amplitude * std::pow(std::sin(std::numbers::pi * t / b.pulse), 2) : 0;
            force.value[i] = b.bias + drive - b.spring * (q[i] - b.rest) - b.damping * v[i];
            force.stiffness[i * n + i] = -b.spring;
            force.damping[i * n + i] = -b.damping;
        }
        if (!add_contact_forces(&force, state, pairs, v, work, obs))
            throw std::runtime_error("invalid contact depth");
        return force;
    }
};
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 3)
            throw std::runtime_error("usage: nc_candidate_mechanisms scene.txt trace.csv");
        std::ifstream in(argv[1]);
        Scene scene(in);
        std::ofstream out(argv[2]);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        Vector m, q, v;
        for (const auto &b : scene.body) {
            m.push_back(b.joint == "hinge" ? b.inertia : b.mass);
            q.push_back(b.q0);
            v.push_back(b.v0);
        }
        HhtOptions options;
        options.alpha = 0.;
        options.absolute_tolerance = 1e-8;
        options.relative_tolerance = 1e-10;
        options.nonsymmetric_tangent = true;
        Hht engine(
            m, [&](const Vector &p, const Vector &vel, double t) { return scene.evaluate(p, vel, t); },
            options);
        State state = engine.initialize(q, v);
        HhtStats stats;
        out << std::setprecision(17) << "time_s,force_N";
        for (size_t i = 0; i < m.size(); ++i)
            out << ",q" << i;
        out << '\n';
        const int count = static_cast<int>(std::llround(scene.duration / scene.step));
        const int stride = static_cast<int>(std::llround(scene.output_step / scene.step));
        if (count % stride || std::abs(count * scene.step - scene.duration) > 1e-10 ||
            std::abs(stride * scene.step - scene.output_step) > 1e-10)
            throw std::runtime_error("unaligned steps");
        for (int i = 0; i <= count; ++i) {
            if (i % stride == 0) {
                std::vector<ContactSample> samples;
                scene.evaluate(state.q, state.v, state.time, &samples);
                out << state.time << ',' << samples.at(scene.watched).normal_force;
                for (const double value : state.q)
                    out << ',' << value;
                out << '\n';
            }
            if (i < count)
                engine.step(state, scene.step, stats);
        }
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
