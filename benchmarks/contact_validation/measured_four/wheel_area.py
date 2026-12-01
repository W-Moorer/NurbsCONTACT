"""Compare a fixed-curvature Hertz control with Brunskill et al., Table 1."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq


def compare(out):
    observations = {
        40: [133.711, 134.201, 137.629, 135.670, 133.221],
        80: [180.245, 185.143, 182.694, 180.735, 179.266],
        120: [222.858, 251.267, 248.328, 248.818, 253.226],
    }
    threshold = 50.0  # MPa = N/mm²
    fit_load = 40000.0
    fit_area = np.mean(observations[40])

    def area_above_threshold(full_area, load):
        peak_pressure = 1.5 * load / full_area
        return full_area * max(0.0, 1 - (threshold / peak_pressure) ** 2)

    # Select the branch with peak pressure above sqrt(3) times the threshold.
    turning_point = 1.5 * fit_load / (np.sqrt(3) * threshold)
    full_at_fit = brentq(
        lambda a: area_above_threshold(a, fit_load) - fit_area,
        fit_area,
        turning_point,
    )
    rows = []
    for load, values in observations.items():
        full_area = full_at_fit * (load * 1000 / fit_load) ** (2 / 3)
        prediction = area_above_threshold(full_area, load * 1000)
        for i, area in enumerate(values, start=1):
            rows.append(
                dict(
                    load_kN=load,
                    pass_id=i,
                    split="fit" if load == 40 else "holdout",
                    measured_mm2=area,
                    predicted_threshold_mm2=prediction,
                    error_mm2=prediction - area,
                    predicted_peak_MPa=1.5 * load * 1000 / full_area,
                )
            )
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "wheel-area.csv", index=False, float_format="%.10g")
    print(
        df.groupby("load_kN")[
            ["measured_mm2", "predicted_threshold_mm2", "error_mm2"]
        ].mean()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    compare(parser.parse_args().out)
