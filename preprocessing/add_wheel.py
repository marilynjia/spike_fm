"""Add the POYO decoding target, wheel velocity, to torch_brain Data objects (HDF5),
and record the normalization statistics over TRAINING trials.

To each HDF5, add the target:
    data.behavior   IrregularTimeSeries   timestamps (s), wheel_vel (N, 1) rad/s, 50 Hz

lso write <eid>.wheel.json with the session's training-trial statistics
(n, sum, sum of squares, rms). Valid and test trials are never used for these.

Preprocessing follows IBL's brainbox:
    1. Linearly interpolate the raw encoder position to 1 kHz
    2. Apply 8th-order zero-phase Butterworth low-pass at 20 Hz, then differentiate
    3. Average into 20 ms bins -> 50 Hz; timestamps are bin centers

Velocity is un-normalized and signed, with counter-clockwise being the positive direction.

Usage (from spike_fm/):
    python -m preprocessing.add_wheel <file.h5> [...] # add velocity + write <eid>.wheel.json
    python -m preprocessing.add_wheel --pool data/ibl_bwm/*.h5 [--out target_norm.json] # pool the json files -> normalize_std
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from brainbox.behavior.wheel import interpolate_position, velocity_filtered
from torch_brain.data import Data, IrregularTimeSeries

FS = 1000  # hertz, resampling rate before filter
CUTOFF = 20  # hertz, low-pass frequency
ORDER = 8  # Butterworth low-pass order
BIN = 0.02  # in seconds, bin width (50 Hz)


def wheel_velocity(t, pos):
    """Raw encoder samples -> (bin-center timestamps, signed velocity in rad/s) at 50 Hz."""
    pos_1k, t_1k = interpolate_position(t, pos, freq=FS)
    vel_1k, _ = velocity_filtered(pos_1k, FS, corner_frequency=CUTOFF, order=ORDER)

    per_bin = round(BIN * FS)  # 20 samples
    n = len(vel_1k) // per_bin  # drop the incomplete last bin
    vel = vel_1k[: n * per_bin].reshape(n, per_bin).mean(axis=1)
    timestamps = t_1k[: n * per_bin].reshape(n, per_bin).mean(axis=1)
    return timestamps, vel


def in_intervals(t, start, end):
    """Boolean mask: which timestamps t lie in [start_k, end_k) for some k.
    Assumes the intervals do not overlap (true for whole trials)."""
    order = np.argsort(start)
    start, end = np.asarray(start)[order], np.asarray(end)[order]
    k = np.searchsorted(start, t, side="right") - 1  # last interval starting at or before t
    ok = k >= 0
    ok[ok] = t[ok] < end[k[ok]]
    return ok


def stats_path(path):
    return path.with_suffix(".wheel.json")  # <eid>.h5 -> <eid>.wheel.json


def add_wheel(path):
    with h5py.File(path, "r") as file:
        data = Data.from_hdf5(file)
        data.materialize()

    if not hasattr(data, "wheel"):
        raise RuntimeError(f"{path.name} has no wheel data; reconvert with convert_session.py")
    if not hasattr(data, "train_domain"):
        raise RuntimeError(f"{path.name} has no train_domain; run add_splits.py first")

    t = np.asarray(data.wheel.timestamps, dtype=np.float64)
    pos = np.asarray(data.wheel.position, dtype=np.float64)
    timestamps, vel = wheel_velocity(t, pos)

    data.behavior = IrregularTimeSeries(
        timestamps=timestamps, wheel_vel=vel[:, None].astype(np.float32), domain="auto"
    )

    # write to a temp file first so a crash can't leave a half-written h5
    tmp = path.with_suffix(".tmp.h5")
    with h5py.File(tmp, "w") as file:
        data.to_hdf5(file)
    tmp.replace(path)

    # training-trial statistics (for normalize_std); valid/test bins are excluded
    v = vel[in_intervals(timestamps, data.train_domain.start, data.train_domain.end)]
    if len(v) == 0:
        raise RuntimeError(f"{path.name}: no wheel samples inside train_domain")
    stats = dict(
        eid=str(data.session.id),
        n=int(len(v)),
        sum=float(v.sum()),
        sum_sq=float((v ** 2).sum()),
        rms=float(np.sqrt(np.mean(v ** 2))),
        mean=float(v.mean()),
    )
    stats_path(path).write_text(json.dumps(stats, indent=2))

    print(f"{path.name}: {len(vel):,} bins ({timestamps[-1] - timestamps[0]:.0f} s), "
          f"train rms = {stats['rms']:.3f} rad/s over {stats['n']:,} bins, "
          f"max |v| = {np.abs(vel).max():.2f} rad/s")


def pool(paths, out=None):
    """Pool the <eid>.wheel.json files of the given h5s into one normalize_std."""
    sessions, missing = [], []
    for path in sorted(paths):
        sp = stats_path(path)
        if sp.exists():
            sessions.append(json.loads(sp.read_text()))
        else:
            missing.append(path.name)
    if not sessions:
        raise SystemExit("no .wheel.json files found; run add_wheel.py on the h5s first")

    n = sum(s["n"] for s in sessions)
    mean = sum(s["sum"] for s in sessions) / n
    mean_sq = sum(s["sum_sq"] for s in sessions) / n
    rms = np.array([s["rms"] for s in sessions])

    result = dict(
        global_rms=float(np.sqrt(mean_sq)),  # -> normalize_std
        global_mean=float(mean),
        global_std=float(np.sqrt(mean_sq - mean ** 2)),
        n_samples=int(n),
        n_sessions=len(sessions),
        per_session={s["eid"]: dict(rms=s["rms"], mean=s["mean"], n=s["n"]) for s in sessions},
        missing=missing,
    )

    print(f"{len(sessions)} sessions, {n:,} training bins ({len(missing)} without .wheel.json)")
    print(f"global rms  = {result['global_rms']:.4f}   <- normalize_std")
    print(f"global std  = {result['global_std']:.4f}   (mean {mean:+.4f})")
    print(f"per-session rms: median {np.median(rms):.3f}, "
          f"range {rms.min():.3f} .. {rms.max():.3f}, max/min {rms.max() / rms.min():.1f}")

    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
        print(f"wrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="+", type=Path, help="torch_brain h5 files")
    parser.add_argument("--pool", action="store_true",
                        help="do not process; pool the existing .wheel.json files")
    parser.add_argument("--out", type=Path, default=None, help="with --pool: write a json")
    args = parser.parse_args()

    if args.pool:
        pool(args.files, args.out)
    else:
        for path in args.files:
            add_wheel(path)


if __name__ == "__main__":
    main()
