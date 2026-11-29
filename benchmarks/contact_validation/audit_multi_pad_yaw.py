"""Exact yaw enclosures and original-law witnesses for irregular multi-arm fixtures."""

import csv
import itertools
import random
import sys
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

from verify_coulomb_motion import verify


def geometry(arms, seed):
    rng = random.Random(seed)
    negative = rng.sample(range(-29, -3), arms // 2)
    positive = rng.sample(range(5, 38), arms - len(negative))
    return [(F(y, 100), F(rng.randint(1, 5), 100), F(rng.randint(3, 12), 10))
            for y in sorted(negative + positive)]


def strict_sign(lo, hi):
    if lo > 0:
        return 1
    if hi < 0:
        return -1
    return ""


def propagate(pads, speed, spin, P, mass, Iy, Iz):
    sites = [(y, side*h, mu) for y, h, mu in pads for side in (-1, 1)]
    ratios = [(-mu, mu) for _, _, mu in sites]  # tangential x impulse / normal impulse
    matrix = [[1/mass + z*zj/Iy + y*yj/Iz for yj, zj, _ in sites] for y, z, _ in sites]
    while True:
        updated = ratios.copy()
        for i, (y, _, mu) in enumerate(sites):
            if ratios[i] != (-mu, mu):
                continue
            gains = [k*r for k, pair in zip(matrix[i], ratios) for r in pair]
            base = speed - y*spin
            sign = strict_sign(base+P*min(gains), base+P*max(gains))
            if sign:
                updated[i] = (-mu, 0) if sign > 0 else (0, mu)
        if updated == ratios:
            break
        ratios = updated
    yaw_gains = [-y*r/Iz for (y, _, _), pair in zip(sites, ratios) for r in pair]
    return spin+P*min(yaw_gains), spin+P*max(yaw_gains)


def check(arms, seed, tilt, speed, spin, P):
    pads = geometry(arms, seed)
    c, s = tilt
    mass = F(1)
    Ix, Iy, Iz = F(3, 100), F(4, 100), F(2, 100)
    max_mu = max(mu for y, h, mu in pads)
    pitch_gain = max(h*mu for y, h, mu in pads)
    yaw_gain = max(abs(y)*mu for y, h, mu in pads)
    slip_floor = min(speed - y*spin - P*(max_mu/mass + h*pitch_gain/Iy + abs(y)*yaw_gain/Iz)
                     for y, h, mu in pads)
    # The friction disk alone has no preferred tangential sign.
    disk_low, disk_high = spin-P*yaw_gain/Iz, spin+P*yaw_gain/Iz
    disk_sign = strict_sign(disk_low, disk_high)
    lower, upper = propagate(pads, speed, spin, P, mass, Iy, Iz)
    sites = []
    for i, (y, height, mu) in enumerate(pads):
        for side in (-1, 1):
            sites.append(dict(arm=[0, y, side*height], normal=[0, c, -side*s],
                              support_velocity=[0]*3, mu=mu,
                              predictor_normal_impulse=P/2 if i == 0 else 0,
                              predicted_depth=c*c*P/(100*mass)))
    witnesses = []
    for i in range(arms):
        y, _, mu = pads[i]
        arrest = (speed-y*spin)/(1/mass+y*y/Iz)
        shear = min(mu*P, max(-mu*P, arrest))
        velocity = speed - shear/mass
        yaw = spin + shear*y/Iz
        impulses = [[-shear/2, c*P/2, -side*s*P/2] if j == i else [0]*3
                    for j in range(arms) for side in (-1, 1)]
        witnesses.append(dict(twist=[velocity, 0, 0, 0, 0, yaw], impulses=impulses))
    witnesses.sort(key=lambda witness: witness["twist"][-1])
    witnesses = [witnesses[0], witnesses[-1]]
    values = [witness["twist"][-1] for witness in witnesses]
    assert lower <= values[0] <= values[1] <= upper
    propagated_closed = values == [lower, upper]
    signs = {int(x > 0) - int(x < 0) for x in values}
    certificate = dict(mass=mass, inertia=[[Ix, 0, 0], [0, Iy, 0], [0, 0, Iz]],
                       free=[speed, -c*P/mass, 0, 0, 0, spin], reference=[0]*6,
                       frictionless=[speed, 0, 0, 0, 0, spin], direction=[0, 0, 0, 0, 0, 1],
                       native_step=dict(duration="1/100", maximum_depth="1/50"),
                       contacts=sites, total_normal_impulse=P, witnesses=witnesses)
    checked = verify(certificate)
    assert checked["attained_extremes"] == [str(min(values)), str(max(values))]
    energy_lo, energy_hi = checked["sharp_min"], checked["sharp_max"]
    baseline_closed = (energy_lo or disk_low == values[0]) and (energy_hi or disk_high == values[1])
    combined_closed = (energy_lo or lower == values[0]) and (energy_hi or upper == values[1])
    center = spin/2
    radius2 = (spin*spin + mass*speed*speed/Iz)/4
    low = checked["outer"][0] if lower < center and (lower-center)**2 > radius2 else str(lower)
    high = checked["outer"][1] if upper > center and (upper-center)**2 > radius2 else str(upper)
    exclusive = strict_sign(lower, upper)
    if disk_sign and exclusive:
        assert disk_sign == exclusive
    return dict(arms=arms, seed=seed, normal_y=str(c), speed=str(speed), spin=str(spin),
                total_impulse=str(P), simple_slip_lower=str(slip_floor), full_interval=int(combined_closed),
                low=low, high=high, reached_low=str(values[0]),
                reached_high=str(values[1]), direction=exclusive,
                disk_only_direction=disk_sign, witnesses=len(witnesses),
                disk_closed=int(values == [disk_low, disk_high]),
                energy_closed=int(energy_lo and energy_hi), baseline_closed=int(baseline_closed),
                propagated_closed=int(propagated_closed),
                opposite_witnesses=int(-1 in signs and 1 in signs))


if __name__ == "__main__":
    tilts = [(F(3, 5), F(4, 5)), (F(5, 13), F(12, 13)), (F(8, 17), F(15, 17))]
    rows = []
    for arms, (seed, tilt), speed, spin, load in itertools.product(
            (3, 6, 12), zip((7, 29, 73), tilts), (F(1, 10), F(7, 20), F(9, 10)),
            (F(-1), F(-1, 4), F(1, 4), F(1)), (F(1, 20), F(3, 25))):
        rows.append(check(arms, seed, tilt, speed, spin, load))
    with Path(sys.argv[1]).open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), Counter(r["full_interval"] for r in rows))
