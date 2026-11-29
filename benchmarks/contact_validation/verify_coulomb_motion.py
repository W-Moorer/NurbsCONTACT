"""Verify rational certificates for a free rigid body's frozen Coulomb step.

Input is a JSON certificate. Twists are [Vx,Vy,Vz,wx,wy,wz] at the center of
mass. Positions, unit normals, support velocities and impulses are in world
coordinates. Use strings for fractions. The reference twist must exactly
match every support velocity. With native_step, also check that the positive
predicted depths give the same normal rows in the backend correction variables.
"""

import argparse
import json
from pathlib import Path

import sympy as sp
from sympy.solvers.simplex import lpmax, lpmin


def require(condition, message):
    if not condition:
        raise ValueError(message)


def vector(values, size):
    result = sp.Matrix([sp.Rational(str(value)) for value in values])
    require(result.shape == (size, 1), f"expected {size} entries")
    return result


def point_velocity(twist, arm):
    return twist[:3, :] + twist[3:, :].cross(arm)


def wrench(arm, impulse):
    return impulse.col_join(arm.cross(impulse))


def problem(data):
    mass = sp.Rational(str(data["mass"]))
    inertia = sp.Matrix([[sp.Rational(str(v)) for v in row] for row in data["inertia"]])
    require(mass > 0 and inertia.shape == (3, 3) and inertia.is_symmetric()
            and inertia.is_positive_definite, "invalid mass or inertia")
    metric = sp.diag(mass * sp.eye(3), inertia)
    free = vector(data["free"], 6)
    anchor = vector(data["reference"], 6)
    prediction = vector(data["frictionless"], 6)
    direction = vector(data["direction"], 6)
    require(direction.dot(direction) > 0, "zero readout direction")
    contacts = []
    normal_wrench = sp.zeros(6, 1)
    native = data.get("native_step")
    if native is not None:
        step = sp.Rational(str(native["duration"]))
        max_depth = sp.Rational(str(native["maximum_depth"]))
        require(step > 0 and max_depth > 0, "invalid native step")
    for site in data["contacts"]:
        arm = vector(site["arm"], 3)
        normal = vector(site["normal"], 3)
        support = vector(site["support_velocity"], 3)
        mu = sp.Rational(str(site["mu"]))
        impulse = sp.Rational(str(site["predictor_normal_impulse"]))
        require(mu >= 0 and normal.dot(normal) == 1, "invalid normal or friction coefficient")
        require(point_velocity(anchor, arm) == support, "incompatible reference")
        if native is not None:
            depth = sp.Rational(str(site["predicted_depth"]))
            require(0 < depth <= max_depth, "depth outside the backend input range")
            free_normal = normal.dot(point_velocity(free, arm) - support)
            require(free_normal == -depth / step, "native normal bias mismatch")
        opening = normal.dot(point_velocity(prediction, arm) - support)
        require(opening >= 0 and impulse >= 0 and opening * impulse == 0,
                "invalid frictionless normal contact")
        normal_wrench += wrench(arm, impulse * normal)
        contacts.append((arm, normal, support, mu))
    require(normal_wrench == metric * (prediction - free), "frictionless momentum mismatch")
    cap = data.get("total_normal_impulse_cap")
    cap = None if cap is None else sp.Rational(str(cap))
    require(cap is None or cap >= 0, "negative impulse cap")
    measured = data.get("total_normal_impulse")
    measured = None if measured is None else sp.Rational(str(measured))
    require(measured is None or (measured >= 0 and (cap is None or measured <= cap)),
            "inconsistent total impulse measurement")
    return metric, free, anchor, prediction, direction, contacts, cap, measured


def derive_sliding_witnesses(model):
    """Exact LP on a closed sliding-direction family taken from the normal predictor."""
    metric, free, _, prediction, direction, contacts, cap, measured = model
    loads = sp.symbols(f"n0:{len(contacts)}")
    require(bool(loads), "a sliding family needs contact sites")
    impulses, axes = [], []
    total = sp.zeros(6, 1)
    for load, (arm, normal, support, mu) in zip(loads, contacts):
        velocity = point_velocity(prediction, arm) - support
        slip = velocity - velocity.dot(normal) * normal
        require(slip.dot(slip) > 0, "supply witnesses for a predictor with a sticking site")
        axis = slip / sp.sqrt(slip.dot(slip))
        require(all(x.is_Rational for x in axis), "exact LP requires rational unit slip directions")
        impulse = load * (normal - mu * axis)
        axes.append(axis)
        impulses.append(impulse)
        total += wrench(arm, impulse)
    twist = free + metric.inv() * total
    equalities, nonnegative = [], list(loads)
    for (arm, normal, support, _), axis in zip(contacts, axes):
        velocity = point_velocity(twist, arm) - support
        equalities.extend([normal.dot(velocity), normal.cross(axis).dot(velocity)])
        nonnegative.append(axis.dot(velocity))
    if cap is not None:
        nonnegative.append(cap - sum(loads))
    if measured is not None:
        equalities.append(sum(loads) - measured)
    equations = sp.linear_eq_to_matrix(equalities, loads)
    family = sp.linsolve(equations, loads)
    require(family != sp.EmptySet, "infeasible sliding family")
    coordinates = dict(zip(loads, next(iter(family))))
    constraints = []
    for value in nonnegative:
        bound = value.xreplace(coordinates) >= 0
        require(bound != sp.false, "infeasible sliding inequalities")
        if bound != sp.true:
            constraints.append(bound)
    objective = direction.dot(twist).xreplace(coordinates)
    witnesses = []
    for optimize in (lpmin, lpmax):
        optimum = optimize(objective, constraints)[1] if constraints else {}
        # Free coordinates on a flat optimal face may be absent from a simplex basis.
        # The caller verifies the reconstructed witness against every original equation.
        values = {key: value.subs(optimum).subs(dict.fromkeys(loads, 0))
                  for key, value in coordinates.items()}
        witnesses.append({"twist": [str(x) for x in twist.xreplace(values)],
                          "impulses": [[str(x) for x in impulse.xreplace(values)]
                                       for impulse in impulses]})
    return witnesses


def verify(data, *, derive=False):
    model = problem(data)
    metric, free, anchor, prediction, direction, contacts, cap, measured = model
    center = (prediction + anchor) / 2
    diameter = prediction - anchor
    half_width = sp.sqrt(diameter.dot(metric * diameter)
                         * direction.dot(metric.inv() * direction)) / 2
    low = direction.dot(center) - half_width
    high = direction.dot(center) + half_width
    attained = []
    witnesses = derive_sliding_witnesses(model) if derive else data["witnesses"]
    for witness in witnesses:
        twist = vector(witness["twist"], 6)
        impulses = witness["impulses"]
        require(len(impulses) == len(contacts), "missing contact impulses")
        total_normal = 0
        total_wrench = sp.zeros(6, 1)
        for (arm, normal, support, mu), components in zip(contacts, impulses):
            impulse = vector(components, 3)
            velocity = point_velocity(twist, arm) - support
            n = normal.dot(impulse)
            opening = normal.dot(velocity)
            tangent = impulse - n * normal
            slip = velocity - opening * normal
            limit2 = (mu * n) ** 2
            require(n >= 0 and opening >= 0 and n * opening == 0, "unilateral law failed")
            require(tangent.dot(tangent) <= limit2, "friction disk exceeded")
            if slip.dot(slip) > 0:
                require(tangent.dot(tangent) == limit2 and tangent.dot(slip) <= 0
                        and tangent.cross(slip) == sp.zeros(3, 1), "sliding law failed")
            total_wrench += wrench(arm, impulse)
            total_normal += n
        require(cap is None or total_normal <= cap, "normal impulse cap exceeded")
        require(measured is None or total_normal == measured, "total impulse measurement mismatch")
        require(total_wrench == metric * (twist - free), "coupled momentum mismatch")
        attained.append(direction.dot(twist))
    require(bool(attained), "at least one witness is required")
    witnessed_min, witnessed_max = min(attained), max(attained)
    require(low <= witnessed_min <= witnessed_max <= high, "witness outside energy bound")
    return {"outer": [str(low), str(high)], "attained_extremes": [str(witnessed_min), str(witnessed_max)],
            "sharp_min": bool(low == witnessed_min), "sharp_max": bool(high == witnessed_max)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate", type=Path)
    parser.add_argument("--derive", action="store_true",
                        help="derive new witnesses with exact sliding-direction LPs instead of reading them")
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.certificate.read_text(encoding="utf-8")), derive=args.derive),
                     indent=2))
