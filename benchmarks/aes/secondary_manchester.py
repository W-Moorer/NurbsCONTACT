"""Replay a transverse S1002/UIC60 secondary-region pulse at fixed lateral offset."""
import argparse
import hashlib
import io
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator, PPoly
from scipy.optimize import brentq, minimize_scalar

from wheel_profile_input import SHA256, URL


def profile(package, suffix, sign):
    name, = [n for n in package.namelist() if n.endswith(suffix)]
    x, z = np.loadtxt(io.BytesIO(package.read(name)), skiprows=9).T
    order = np.argsort(sign*x)
    return PchipInterpolator(sign*x[order], z[order], extrapolate=False)


def hermite(spline, shift, nodes):
    x = nodes + shift
    delta = np.diff(nodes)
    a, b = spline(x[:-1]), spline(x[1:])
    da, db = delta*spline(x[:-1], 1), delta*spline(x[1:], 1)
    return np.array([a, da, 3*(b-a)-2*da-db, 2*(a-b)+da+db]).T


def pulse_wrench(graph, datum, rail_origin, event_times, order):
    """Vertical centroid-chord spring on each connected transverse overlap."""
    xcrit = np.r_[graph.x[0], np.unique(graph.derivative().roots(extrapolate=False)), graph.x[-1]]
    xcrit.sort()
    heights = graph(xcrit)
    # Polynomial x*h(x) in powers local to each chart.
    cx = np.pad(graph.c, ((0, 1), (0, 0))) + np.pad(graph.c*graph.x[:-1], ((1, 0), (0, 0)))
    first = PPoly(cx, graph.x, extrapolate=False)

    def moment(t):
        approach = .012-.010*((t-.005)/.005)**2
        threshold = datum-approach
        crossings = np.flatnonzero((heights[:-1]-threshold)*(heights[1:]-threshold)<0)
        roots = [brentq(lambda x: graph(x)-threshold, xcrit[i], xcrit[i+1]) for i in crossings]
        if not roots or len(roots)%2:
            raise ValueError("open profile boundary reached")
        m = 0.0
        for a, b in np.reshape(roots, (-1, 2)):
            area = graph.integrate(a,b)-threshold*(b-a)
            if area<1e-13:
                centre = (a+b)/2
            else:
                centre = (first.integrate(a,b)-threshold*(b-a)*(a+b)/2)/area
            chord = max(0.0, graph(centre)-threshold)
            m -= (rail_origin+centre)*chord  # mm lever * mm chord * 10^6 N/m in SI
        return m/(len(roots)//2)

    tau, weights = np.polynomial.legendre.leggauss(order)
    impulse = 0.0
    peak = 0.0
    for a, b in zip([0,*event_times[:1],.005,event_times[1]], [event_times[0],.005,event_times[1],.010]):
        half = (b-a)/2
        impulse += half*sum(wi*moment((a+b)/2+half*ti) for ti,wi in zip(tau,weights))
        # Both one-sided endpoint limits matter when the shared stiffness
        # switches. Use interior probes beyond the 0.1 ns isolation width.
        left, right = a+2e-10, b-2e-10
        interior = minimize_scalar(lambda t: -abs(moment(t)), bounds=(left,right), method="bounded")
        peak = max(peak, abs(moment(left)), abs(moment(right)), -interior.fun)
    return {"peak_abs_moment_Nm": peak, "angular_impulse_Nms": impulse}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/aes/contact-research/secondary-events/manchester.json"))
    args = parser.parse_args()
    data = args.archive.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("profile archive checksum mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        w, r = profile(archive, "whe.txt", -1), profile(archive, "rai.txt", 1)
    gauge = brentq(lambda y: r(y)-14.0, -43.6, -36)
    offset = 5.0
    shift = 1435/2 - gauge - (1360/2 + 70) - offset
    lo, hi = -42.75, 29.0
    knots = np.unique(np.clip(np.r_[w.x-shift, r.x, lo, hi], lo, hi))
    ws, rs = hermite(w, shift, knots), hermite(r, 0.0, knots)
    widths = np.diff(knots)
    coeff = ((ws-rs).T / widths[None, :]**np.arange(4)[:, None])[::-1]
    gap = PPoly(coeff, knots, extrapolate=False)
    crit = gap.derivative().roots(extrapolate=False)
    datum = max(gap(np.r_[crit, lo, hi]))
    peaks = sorted([(float(datum-gap(x)), float(x)) for x in crit if gap(x, 2)<0])
    secondary_depth = peaks[1][0]
    expected = .005*(1+np.array([-1,1])*np.sqrt((.012-secondary_depth)/.010))

    def components(depth):
        roots = gap.solve(datum-depth, extrapolate=False)
        edges = np.r_[lo, np.unique(roots), hi]
        return [[a,b] for a,b in zip(edges, edges[1:]) if gap((a+b)/2)>datum-depth]

    # Even exact continuous time intersection for each point can miss a
    # connected component between points. Here the masks come from the
    # independent source solely to score detections on this same pulse.
    a,b = next((a,b) for a,b in components(.012) if a<peaks[1][1]<b)
    controls = {}
    for count in (32,64,128,256):
        pitch = (hi-lo)/count
        phases = (np.arange(4096)+.5)/4096
        samples = lo+(np.arange(count)[:,None]+phases)*pitch
        heights = np.where((samples>a)&(samples<b),gap(samples),-np.inf)
        depths = datum-np.max(heights,axis=0)
        found = depths<.012
        entry = .005*(1-np.sqrt((.012-depths[found])/.010))
        exact_miss = max(0.,1-(b-a)/pitch)
        observed = 1-found.mean()
        if abs(observed-exact_miss)>1/len(phases)+1e-12:
            raise ValueError("shifted point sweep disagrees with exact phase measure")
        controls[str(count)] = dict(stations=count,pitch_mm=pitch,secondary_width_mm=b-a,
            phase_cases=len(phases),misses=int((~found).sum()),exact_missed_fraction=exact_miss,
            max_entry_delay_s=float(max(entry-expected[0])))
    table = {"source_url": URL, "archive_sha256": SHA256, "gauge_y_mm": gauge, "lateral_mm": offset,
             "roll_rad": 0.0, "rail_y_domain_mm": [lo,hi], "source_datum_wheel_minus_rail_mm": datum,
             "primary_rail_y_mm": peaks[0][1], "secondary_rail_y_mm": peaks[1][1],
             "second_peak_approach_um": 1000*secondary_depth, "reference_event_times_s": expected.tolist(),
             "reference_endpoint_intervals_mm": components(.002), "reference_peak_intervals_mm": components(.012),
             "continuous_point_sweeps": controls, "runs": {}}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "profiles.txt"
        for name, cells in [("source",0),("p2_64",64),("p2_128",128),("p2_256",256),("p2_512",512),("p2_1024",1024)]:
            if cells:
                nodes = np.linspace(lo, hi, cells+1)
                samples = np.column_stack([nodes[:-1], (nodes[1:]+nodes[:-1])/2, nodes[1:]])
                wc, rc = (np.column_stack([z(samples+dx), np.zeros(cells)]) for z, dx in [(w,shift),(r,0)])
            else:
                nodes, wc, rc = knots, ws, rs
            with path.open("w") as f:
                print("p2" if cells else "source", format(datum, ".17g"), file=f)
                np.savetxt(f, np.column_stack([nodes[:-1],nodes[1:],wc,rc]), fmt="%.17g")
            run = json.loads(subprocess.check_output([args.executable.resolve(), path], text=True))
            brackets = np.asarray(run["windows_s"])
            if brackets.shape != (2, 2) or run["endpoint_components"]!=1 or run["midpoint_components"]!=2:
                raise ValueError(f"{name} failed to recover two crossings and two components: {run}")
            run["max_event_time_error_s"] = float(max(abs(brackets.mean(axis=1)-expected)))
            if cells:
                c = (wc-rc).T
                delta = np.diff(nodes)
                reconstructed = PPoly(np.array([2*(c[2]-2*c[1]+c[0])/delta**2,
                    (-3*c[0]+4*c[1]-c[2])/delta, c[0]]), nodes, extrapolate=False)
            else:
                reconstructed = gap
            ends = brackets.mean(axis=1)
            rail_from_wheelset = 1435/2-gauge-offset
            run["wrench_order_48"] = pulse_wrench(reconstructed,datum,rail_from_wheelset,ends,48)
            run["wrench_order_24"] = pulse_wrench(reconstructed,datum,rail_from_wheelset,ends,24)
            table["runs"][name] = run
    if not (table["runs"]["source"]["max_event_time_error_s"] < 1e-10
            and table["runs"]["p2_1024"]["max_event_time_error_s"] < 2e-6):
        raise ValueError("time comparison failed")
    args.output.write_text(json.dumps(table, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__=="__main__":
    main()
