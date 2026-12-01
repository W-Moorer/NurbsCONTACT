"""Experimental impact inputs and shared, SI-valued contact model."""

from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
VALIDATION = ROOT / "results/contact_validation"
OUT = VALIDATION / "measured-four"
BEAM_MASS = 5.1066
BEAM_K = 2011974.879642222
HERTZ = 28666398050.11674


def beam_cases():
    with (VALIDATION / "beam/measured.csv").open() as file:
        for i, row in enumerate(csv.DictReader(file), 1):
            yield dict(key=f"impact-{i:02}", ball=1.4008, radius=.035,
                       velocity=-float(row["impact_velocity_m_s"]), gap=4e-6,
                       beam=BEAM_MASS, spring=BEAM_K, gravity=-9.81,
                       k=HERTZ, exponent=1.5, c=0., dt=1e-6, end=.0005)


def cases(family):
    if family == "beam":
        return list(beam_cases())
    return json.loads((OUT / "panda-inputs.json").read_text())["cases"]


def save_trace(folder, key, t, gap, v):
    if not np.isfinite([t, gap, v]).all() or not np.all(np.diff(t) > 0):
        raise ValueError(f"Invalid trace for {key}")
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder / (key + ".csv"), np.column_stack((t, gap, v)),
               header="time_s,gap_m,normal_velocity_m_s", comments="",
               fmt="%.12g", delimiter=",")
