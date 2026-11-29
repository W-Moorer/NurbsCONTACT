"""Check the motion-sign query on public flat-support and sphere trajectories."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import sympy as sp

from audit_spatial_contact_sign import algebraic_signs, query_direction
from song_public_scenes import CASES


Q = sp.Rational
G = Q(981, 100)


def check_sign(mobility, incident, coefficient, free_value, mu, truth, counts):
    readout = sp.Matrix([0, coefficient, 0])
    fast = query_direction(mobility, incident, readout, free_value, 0, mu)
    if fast is None:
        signs = algebraic_signs((mobility, incident, readout, free_value, mu), 0)
        counts["algebraic"] += 1
    else:
        signs = {fast}
        counts["friction_disk"] += 1
    if signs != {sp.sign(truth)}:
        raise ValueError(f"certified {signs}, analytical motion gives {truth}")


def corner_witness(bx, by, height, normal, tangent, mu, velocity):
    """Verify one admissible four-corner impulse for the independently reduced step."""
    center = -height*tangent/normal
    totals = [0]*5  # normal, downslope tangent, and the three angular impulses
    for x in (-bx, bx):
        for y in (-by, by):
            n = normal*(1+x*center/bx**2)/4
            f = n*tangent/normal
            if n < 0 or abs(f) > mu*n or f*velocity != -mu*n*abs(velocity):
                raise ValueError("corner violates circular Coulomb friction")
            for i, item in enumerate((n, f, y*n, -x*n-height*f, -y*f)):
                totals[i] += item
    if totals != [normal, tangent, 0, 0, 0]:
        raise ValueError("corner impulses do not close momentum balance")


def certify(name, rate):
    ball = name.startswith("ball")
    incline = name.startswith("incline")
    mu = Q(1, 2) if ball else Q(int(name[-3:]), 100)
    bx, by, height = (Q(1, 2),)*3 if incline else (Q(15, 100), Q(6, 10), Q(3, 10))
    if not ball and mu*height > min(bx, by):
        return dict(scene=name, hz=rate, status="undecided", overhang_m=float(mu*height-bx))
    # For the incline the velocity unit is g*cos(theta) * 1 second, so all
    # sign queries use exact rationals. Apply the scale only to SI outputs.
    scale = 2*float(G)/math.sqrt(5) if incline else 1.
    gn, gt = (1, Q(1, 2)) if incline else (G, Q(0))
    gap = .001 if ball or incline else 0.
    v_initial = Q(2 if name == "ball_paper" else 0 if incline else 4)
    omega_initial = Q(-200 if ball else 0)
    radius = Q(1, 20) if name == "ball_paper" else Q(1, 4)
    mobility = Q(7, 2) if ball else 1
    D = sp.diag(1, mobility, mobility)
    angular_response = -Q(5, 2)/radius if ball else 0
    spin, v = omega_initial, v_initial
    duration = Q(13, 6) if name == "ball_paper" else 4 if name == "ball_code" else 2
    slip0 = v_initial-radius*omega_initial if ball else v_initial
    impact_time = math.sqrt(2*gap/(scale*float(gn)))
    if ball:
        roll_time = float(slip0/(mu*G*mobility))
        roll_speed = float(v_initial-slip0/mobility)
        x_roll = float(v_initial)*roll_time-.5*float(mu*G)*(roll_time**2-impact_time**2)
        edge_time = roll_time+(-15-x_roll)/roll_speed
    contact = False
    counts = Counter()
    steps = 0
    first_reverse = first_roll = None
    for n in range(1, round(duration*rate)+1):
        time = Q(n, rate)
        if ball and float(time) >= edge_time:
            break  # the sphere-plane formula ceases to apply at the platform edge
        steps += 1
        free_v = v+gt/rate
        if float(time) < impact_time:
            v = free_v
            counts["flight_frames"] += 1
            continue
        normal = gn*(Q(1, rate) if contact else time)
        contact = True
        free_slip = free_v-radius*spin if ball else free_v
        w = sp.Matrix([-normal, free_slip, 0])
        tangent = -sp.sign(free_slip)*min(abs(free_slip)/mobility, mu*normal)
        if ball:
            # Independent reference from total friction impulse and angular momentum.
            loss = min(mu*G*time, slip0/mobility)
            ref_v = v_initial-loss
            ref_spin = omega_initial-angular_response*loss
            ref_slip = ref_v-radius*ref_spin
            check_sign(D, w, angular_response, spin, mu, ref_spin, counts)
            check_sign(D, w, mobility, free_slip, mu, ref_slip, counts)
        else:
            ref_spin = 0
            ref_v = max(0, v_initial+(gt-mu*gn)*time)
            corner_witness(bx, by, height, normal, tangent, mu, free_v+tangent)
            counts["four_corner_witnesses"] += 1
        check_sign(D, w, 1, free_v, mu, ref_v, counts)
        spin += angular_response*tangent
        v = free_v+tangent
        if v != ref_v or spin != ref_spin:
            raise ValueError(f"state disagrees with independent solution at {time}")
        if ball and first_reverse is None and v < 0:
            first_reverse = float(time)
        if ball and first_roll is None and v-radius*spin == 0:
            first_roll = float(time)
    result = dict(scene=name, hz=rate, status="verified_on_reference_manifold",
                  frames_advanced=steps, last_time_s=steps/rate, checks=dict(counts),
                  final_tangential_speed_m_s=float(v)*scale, final_wy_rad_s=float(spin))
    if ball:
        result.update(first_reversed_frame_s=first_reverse, first_rolling_frame_s=first_roll,
                      reference_roll_time_s=roll_time)
        if edge_time < float(duration):
            result["reference_edge_time_s"] = edge_time
    if incline:
        result["reference_travel_with_gap_m"] = (
            .5*scale*float(max(0, gt-mu*gn))*float(duration)**2+float(min(mu, Q(1, 2)))*gap)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    runs = [certify(case, rate) for rate in (60, 120) for case in CASES]
    args.output.write_text(json.dumps(runs, indent=2)+"\n", encoding="utf-8")
