"""Read selected original REASSEMBLE HDF5 members without fetching the 55 GiB archive."""

import argparse
import io
import json
from pathlib import Path
from itertools import combinations
import re
import struct
import zipfile
import zlib
import h5py
import numpy as np
import pandas as pd
import requests

BASE = "https://researchdata.tuwien.ac.at/api/records/0ewrv-8cb44/files/"
RECORDS = ["2025-01-13-14-57-37", "2025-01-13-15-11-07"]


def read_range(url, a, b):
    r = requests.get(
        url,
        params={"part": f"{a}-{b}"},
        headers={"Range": f"bytes={a}-{b}", "Accept-Encoding": "identity"},
        timeout=(20, 120),
        stream=True,
    )
    if r.status_code != 206 or not r.headers.get("Content-Range", "").startswith(
        f"bytes {a}-{b}/"
    ):
        r.close()
        raise ValueError("Unexpected server range")
    return r


def fetch(folder):
    endpoint = BASE + "data.zip"
    size = requests.get(endpoint, timeout=20).json()["size"]
    url = endpoint + "/content"
    with read_range(url, size - 100000, size - 1) as r:
        central = r.content
    z = zipfile.ZipFile(
        io.BytesIO(requests.get(BASE + "poses.zip/content", timeout=25).content)
    )
    for record in RECORDS:
        (folder / (record + ".json")).write_bytes(z.read(f"poses/{record}_poses.json"))
        f = folder / (record + ".h5")
        if f.exists():
            continue
        i = central.index(f"data/{record}.h5".encode()) - 46
        h = central[i : i + 46]
        assert h[:4] == b"PK\x01\x02" and h[10] == 8
        crc, compressed = struct.unpack_from("<II", h, 16)
        offset = struct.unpack_from("<I", h, 42)[0]
        n, k = struct.unpack_from("<HH", h, 28)
        extra = central[i + 46 + n : i + 46 + n + k]
        while offset == 0xFFFFFFFF and extra:
            tag, k = struct.unpack_from("<HH", extra)
            if tag == 1:
                offset = struct.unpack_from("<Q", extra, 4)[0]
            extra = extra[4 + k :]
        with read_range(url, offset, offset + 29) as r:
            header = r.content
        assert header[:4] == b"PK\x03\x04"
        start = offset + 30 + sum(struct.unpack_from("<HH", header, 26))
        dc = zlib.decompressobj(-15)
        actual = 0
        tmp = f.with_suffix(".partial")
        with tmp.open("wb") as dest:
            for at in range(start, start + compressed, 16 * 1024**2):
                end = min(start + compressed, at + 16 * 1024**2) - 1
                with read_range(url, at, end) as r:
                    buf = r.content
                if len(buf) != end - at + 1:
                    raise ValueError("Incomplete archive range")
                data = dc.decompress(buf)
                actual = zlib.crc32(data, actual)
                dest.write(data)
        if actual != crc or not dc.eof:
            raise ValueError("HDF5 checksum mismatch")
        tmp.replace(f)
        print("verified", record, hex(crc), flush=True)


def channels(h, key):
    return np.ravel(h["timestamps"][key][()]), h["robot_state"][key][()]


def sample(series, t):
    clock, values = series
    if np.min(np.diff(clock)) < 0 or t[0] < clock[0] or t[-1] > clock[-1]:
        raise ValueError("Invalid sensor clock")
    return np.column_stack([np.interp(t, clock, x) for x in values.T])


def extract(folder, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial.transform import Rotation

    out.mkdir(exist_ok=True, parents=True)
    cases = []
    frames = []
    release_points = {}
    for record in RECORDS:
        board = json.loads((folder / (record + ".json")).read_text())["NIST_Board1"]
        with h5py.File(folder / (record + ".h5")) as h:
            streams = {
                k: channels(h, k) for k in ["pose", "measured_force", "measured_torque"]
            }
            for i, g in h["segments_info"].items():
                match = re.fullmatch(
                    r"Insert round peg (\d+)\.", g["text"][()].decode(), re.I
                )
                if not match:
                    continue
                start, end = [float(g[k][()]) for k in ["start", "end"]]
                phases = sorted(
                    (float(v["start"][()]), float(v["end"][()]), v["text"][()].decode())
                    for v in g["low_level"].values()
                )
                held = any(x[2] == "Approach" for x in phases)
                stop = min((x[0] for x in phases if x[2] == "Release"), default=end)
                if held and any(x[2] == "Release" for x in phases):
                    t_pose, poses = streams["pose"]
                    at_release = poses[(t_pose >= stop - 0.1) & (t_pose < stop), :3]
                    release_points[record, int(match[1])] = 1000 * np.median(
                        at_release, axis=0
                    )
                ts = np.arange(start, stop, 0.01)
                grip = sample(streams["pose"], ts)
                rawF = sample(streams["measured_force"], ts)
                rawM = sample(streams["measured_torque"], ts)
                # Report raw wrist channels. Origin-shifting base moments would include p x F.
                tc = ts - start
                initial = tc < 0.20
                force = rawF - np.median(rawF[initial], axis=0)
                torque = rawM - np.median(rawM[initial], axis=0)
                flex = np.linalg.norm(torque[:, :2], axis=1)
                normal = Rotation.from_quat(board[1]).apply([0, 0, 1.0])
                # The dataset describes base and board in separate frames. Robot base z is
                # used for travel. Board normal is retained for diagnosing physical leveling.
                travel = (grip[0, 2] - grip[:, 2]) * 1000
                magnitude = np.linalg.norm(force, axis=1)
                above = np.convolve(
                    (magnitude >= 3).astype(int), np.ones(3, dtype=int), "valid"
                )
                hits = np.flatnonzero(above == 3)
                hit = int(hits[0]) if len(hits) else None
                ident = record + "/" + i
                cases.append(
                    dict(
                        trial=ident,
                        peg=int(match[1]),
                        split="fit" if record == RECORDS[0] else "holdout",
                        success=bool(g["success"][()]),
                        phase="approach-to-release" if held else "nudge-only",
                        duration_s=tc[-1],
                        samples=len(ts),
                        tilt_board_z_deg=np.degrees(
                            np.arccos(np.clip(normal[2], -1, 1))
                        ),
                        onset_wrist_z_mm=(
                            float(grip[hit, 2] * 1000) if hit is not None else None
                        ),
                        onset_travel_mm=float(travel[hit]) if hit is not None else None,
                        max_force_N=max(magnitude),
                        peak_bending_Nm=max(flex),
                        p99_bending_Nm=np.quantile(flex, 0.99),
                    )
                )
                frames.append(
                    pd.DataFrame(
                        dict(
                            trial=ident,
                            time_s=tc,
                            travel_mm=travel,
                            fx_N=force[:, 0],
                            fy_N=force[:, 1],
                            fz_N=force[:, 2],
                            mx_Nm=torque[:, 0],
                            my_Nm=torque[:, 1],
                            mz_Nm=torque[:, 2],
                            wrist_z_mm=grip[:, 2] * 1000,
                        )
                    )
                )
    c = pd.DataFrame(cases).sort_values(["trial"])
    data = pd.concat(frames, ignore_index=True)

    # Conditional mechanics control: fit a single fixed sensor-to-resultant arm in the
    # sensor frame on the first recording, validate horizontal moments on the second.
    def design(g):
        x, y, z = g[["fx_N", "fy_N", "fz_N"]].to_numpy().T
        zeros = np.zeros_like(x)
        return np.stack([np.c_[zeros, z, -y], np.c_[-z, zeros, x]], axis=1)

    active = c[c.phase == "approach-to-release"]
    matrices = []
    vectors = []
    for key in active[active.split == "fit"].trial:
        df = data[data.trial == key]
        scale = np.sqrt(len(df))
        matrices.append(design(df).reshape(-1, 3) / scale)
        vectors.append(df[["mx_Nm", "my_Nm"]].to_numpy().ravel() / scale)
    arm, _, rank, _ = np.linalg.lstsq(
        np.vstack(matrices), np.concatenate(vectors), rcond=None
    )
    assert rank == 3
    data[["control_mx_Nm", "control_my_Nm"]] = design(data) @ arm
    for ix, row in active.iterrows():
        df = data[data.trial == row.trial]
        m = df[["mx_Nm", "my_Nm"]].to_numpy()
        pred = df[["control_mx_Nm", "control_my_Nm"]].to_numpy()
        c.loc[ix, "zero_arm_rmse_Nm"] = np.sqrt(np.sum(m**2, axis=1).mean())
        c.loc[ix, "fixed_arm_rmse_Nm"] = np.sqrt(np.sum((pred - m) ** 2, axis=1).mean())
    data.to_csv(
        out / "insertion-samples.csv.gz",
        index=False,
        float_format="%.8g",
        compression={"method": "gzip", "mtime": 0},
    )
    c.to_csv(out / "insertion-trials.csv", index=False, float_format="%.8g")
    heldout = c[(c.phase == "approach-to-release") & (c.split == "holdout")]
    metrics = {
        "arm_mm": (arm * 1000).tolist(),
        "n_held": len(heldout),
        "recordings": RECORDS,
        "heldout_mean_trial_rmse_Nm": {
            k: float(heldout[k].mean())
            for k in ["zero_arm_rmse_Nm", "fixed_arm_rmse_Nm"]
        },
    }
    # Inter-peg distances between wrist positions are invariant to rigid board registration.
    # This specifically tests the shortcut of using the wrist position as the hole centre.
    metrics["pre_release_wrist_distances_mm"] = {
        record: {
            f"{i}-{j}": float(
                np.linalg.norm(release_points[record, i] - release_points[record, j])
            )
            for i, j in combinations(range(1, 5), 2)
        }
        for record in RECORDS
    }
    (out / "insertion-summary.json").write_text(json.dumps(metrics, indent=2) + "\n")
    fig, axes = plt.subplots(
        len(heldout),
        1,
        figsize=(8, max(4, len(heldout) * 1.65)),
        squeeze=False,
        layout="constrained",
    )
    for ax, row in zip(axes[:, 0], heldout.itertuples()):
        df = data[data.trial == row.trial]
        ax.plot(
            df.time_s,
            np.hypot(df.mx_Nm, df.my_Nm),
            color="black",
            label="Measured wrist bending",
        )
        ax.plot(
            df.time_s,
            np.hypot(df.control_mx_Nm, df.control_my_Nm),
            color="#be661b",
            lw=1,
            label="Fixed arm driven by measured force",
        )
        ax.set_ylabel("N m")
        ax.set_title(
            f"Peg {row.peg}, segment {row.trial.split('/')[-1]}, {'success' if row.success else 'failure'}",
            loc="left",
            fontsize=10,
        )
        ax.spines[["right", "top"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[-1, 0].set_xlabel("Time since annotated approach (s)")
    fig.savefig(out / "insertion-wrist.png", dpi=155)
    plt.close(fig)
    print(c.to_string(index=False), metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=True, parents=True)
    if not all(
        (a.folder / (key + ext)).is_file()
        for key in RECORDS
        for ext in [".h5", ".json"]
    ):
        fetch(a.folder)
    if a.out:
        extract(a.folder, a.out)
