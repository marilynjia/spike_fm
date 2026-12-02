"""Add the POYO decoding target, wheel velocity, to torch_brain Data objects (HDF5).

To each HDF5, add:
    data.behavior   IrregularTimeSeries   timestamps (s), wheel_vel (N, 1) rad/s, 50 Hz

Preprocessing follows IBL's brainbox (as in the team baseline and BrainWideBench):
    1. linearly interpolate the raw encoder position to 1 kHz
    2. 8th-order zero-phase Butterworth low-pass at 20 Hz, then differentiate
       (brainbox.behavior.wheel.velocity_filtered)
    3. average into 20 ms bins -> 50 Hz; timestamps are bin centers

Velocity is signed (IBL convention: counter-clockwise positive) and not normalized.
Speed (abs), trial windows and splits are chosen downstream, not here.

Usage:
    python add_wheel.py <file.h5> [<file.h5> ...]
"""

import sys
from pathlib import Path

import h5py
import numpy as np
from brainbox.behavior.wheel import interpolate_position, velocity_filtered
from torch_brain.data import Data, IrregularTimeSeries

FS = 1000  # Hz, rate the position is resampled to before filtering
CUTOFF = 20  # Hz, low-pass corner frequency
ORDER = 8  # Butterworth order
BIN = 0.02  # s, output bin width (50 Hz)


def wheel_velocity(t, pos):
    """Raw encoder samples -> (bin-center timestamps, signed velocity in rad/s) at 50 Hz."""
    pos_1k, t_1k = interpolate_position(t, pos, freq=FS)
    vel_1k, _ = velocity_filtered(pos_1k, FS, corner_frequency=CUTOFF, order=ORDER)

    per_bin = round(BIN * FS)  # 20 samples
    n = len(vel_1k) // per_bin  # drop the incomplete last bin
    vel = vel_1k[: n * per_bin].reshape(n, per_bin).mean(axis=1)
    timestamps = t_1k[: n * per_bin].reshape(n, per_bin).mean(axis=1)
    return timestamps, vel


def add_wheel(path):
    with h5py.File(path, "r") as file:
        data = Data.from_hdf5(file)
        data.materialize()

    if not hasattr(data, "wheel"):
        raise RuntimeError(f"{path.name} has no wheel data; reconvert without --no-wheel")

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

    print(f"{path.name}: {len(vel):,} bins ({timestamps[-1] - timestamps[0]:.0f} s), "
          f"wheel_vel std = {vel.std():.3f} rad/s, max |v| = {np.abs(vel).max():.2f} rad/s")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        add_wheel(Path(arg))
