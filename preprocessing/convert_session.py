"""Convert an IBL BWM session to a torch_brain `Data` file (HDF5).
Given an eid, loads the team's AWS export (<aws-root>/<eid>.h5 + <aws-root>/units.parquet),
applies quality controls, and saves a Data object.

Usage (from spike_fm/):
    python -m preprocessing.convert_session --eid <session id> --aws-root <dir>              # good units only
    python -m preprocessing.convert_session --eid <session id> --aws-root <dir> --all-units  # every sorted unit

Output:
    A .h5 file named <out-dir>/<eid> with this structure:
    data.spikes   IrregularTimeSeries  timestamps (s), unit_index (row of data.units)
    data.units    ArrayDict            id, probe, cluster_id, region, atlas_id, label, x, y, z, depth,
                                       waveform (n_units, 40, 128)
    data.trials   Interval             start, end, event times, choice, contrasts, block prior
    data.wheel    IrregularTimeSeries  timestamps (s), position (rad)   [optional]
    data.session / data.subject / data.device / data.brainset   metadata

After, run add_wheel.py (decoding target) and add_splits.py (train/valid/test) on the h5.

Requirements: pip install torch_brain
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from preprocessing.load_session import load_session
from torch_brain.data import (
    ArrayDict,
    BrainsetDescription,
    Data,
    DeviceDescription,
    Interval,
    IrregularTimeSeries,
    SessionDescription,
    SubjectDescription,
)

IBL_PUBLIC_URL = "https://openalyx.internationalbrainlab.org"

def make_trials(sessions):
    """
    Input: sessions dict
    Output: torch_brain Interval object."""

    trials = sessions['trials']
    if "intervals" in trials:
        start, end = np.asarray(trials["intervals"], dtype=np.float64).T
    else:  # older table layout
        start = np.asarray(trials["intervals_0"], dtype=np.float64)
        end = np.asarray(trials["intervals_1"], dtype=np.float64)

    ok = np.isfinite(start) & np.isfinite(end) & (end > start)

    def col(name, dtype=np.float64):
        return np.asarray(trials[name], dtype=dtype)[ok]

    contrast_left = col("contrastLeft")
    contrast_right = col("contrastRight")

    # optional fields, only if the raw table has them
    extra = {}
    if "bwm_mask" in trials:  # 1 = passes the Brain-Wide Map trial criteria
        extra["bwm_mask"] = col("bwm_mask", np.int64)

    return Interval(
        start=start[ok],
        end=end[ok],
        trial_id=np.arange(len(start))[ok],  # row index in IBL's trials table (used by splits)
        **extra,
        stim_on_time=col("stimOn_times"), # all event times can be NaN
        go_cue_time=col("goCue_times"),
        first_movement_time=col("firstMovement_times"),
        response_time=col("response_times"),
        feedback_time=col("feedback_times"),
        choice=col("choice", np.int64),  # -1 / +1 = wheel direction, 0 = no response
        feedback_type=col("feedbackType", np.int64),  # +1 = reward, -1 = error
        contrast_left=contrast_left,  # NaN if the stimulus was on the right
        contrast_right=contrast_right,  # NaN if the stimulus was on the left
        signed_contrast=np.nan_to_num(contrast_right) - np.nan_to_num(contrast_left),
        probability_left=col("probabilityLeft"),  # block prior: 0.2, 0.5 or 0.8
        timekeys=[
            "start",
            "end",
            "stim_on_time",
            "go_cue_time",
            "first_movement_time",
            "response_time",
            "feedback_time",
        ],
    )


def convert_session_aws(root, eid, good_only=True):
    """Build the Data object for one session, loading data from local disk.

    Input: AWS export directory, session eid; good_only keeps only units passing
    all three IBL quality criteria (label == 1), as in the team baseline.
    Output: a Data object"""

    # reads the raw .h5 to a dictionary
    session = load_session(root, eid, ibl_qc_passed=1 if good_only else 0)

    # index for the session's recorded units
    u = session["units"]
    if len(u) == 0:
        raise RuntimeError("No valid units found in this session.")

    units = ArrayDict(
        id=u["unit_uuid"].to_numpy(dtype=str),
        unit_uuid=u["unit_uuid"].to_numpy(dtype=str),
        probe=u["probe"].to_numpy(dtype=str),
        cluster_id=u["cluster_id"].to_numpy(dtype=np.int64),
        region=u["acronym"].fillna("unknown").to_numpy(dtype=str),
        atlas_id=u["atlas_id"].fillna(-1).to_numpy(dtype=np.int64),
        label=u["label"].to_numpy(dtype=np.float64),
        x=u["x"].to_numpy(dtype=np.float64),
        y=u["y"].to_numpy(dtype=np.float64),
        z=u["z"].to_numpy(dtype=np.float64),
        depth=u["depths"].to_numpy(dtype=np.float64),
        waveform=session["waveforms"].astype(np.float32),
    )

    order = np.argsort(session["spike_times"], kind="stable")
    spikes = IrregularTimeSeries(
        timestamps=session["spike_times"][order],
        unit_index=session["spike_unit_index"][order].astype(np.int64),
        domain="auto",
    )

    t, pos = session["wheel_times"], session["wheel_position"]
    ok = np.isfinite(t) & np.isfinite(pos)
    wheel = IrregularTimeSeries(timestamps=t[ok], position=pos[ok], domain="auto")

    attrs = session["attrs"]

    # create the full Data object
    return Data(
        brainset=BrainsetDescription(
            id="ibl_brain_wide_map",
            origin_version=str(attrs.get("release_freeze", "unknown")),
            derived_version=str(attrs.get("build_version", "unknown")),
            source=IBL_PUBLIC_URL,
            description="IBL Brain-Wide Map: Neuropixels recordings in mice "
            "during a visual decision-making task.",
        ),
        subject=SubjectDescription(id=str(attrs.get("subject", "unknown")), species="MUS_MUSCULUS"),
        session=SessionDescription(id=eid, recording_date=datetime.fromisoformat(str(attrs["date"]))),
        device=DeviceDescription(id="+".join(sorted(set(units.probe))), recording_tech="NEUROPIXELS_SPIKES"),
        domain="auto",
        spikes=spikes,
        units=units,
        trials=make_trials(session),
        wheel=wheel,
    )


def save(data, path):
    """Write a Data object to an HDF5 saved at root/<path>."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(data, "save"):
        data.save(str(path))
    else:
        import h5py

        with h5py.File(path, "w") as file:
            data.to_hdf5(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--eid", required=True, help="session id")
    parser.add_argument("--aws-root", required=True,
                        help="directory with <eid>.h5 and units.parquet (team AWS export)")
    parser.add_argument("--out-dir", default="data/ibl_bwm", help="output directory")
    parser.add_argument("--all-units", action="store_true",
                        help="keep all sorted units, not only those with label == 1")
    args = parser.parse_args()

    data = convert_session_aws(args.aws_root, args.eid, good_only=not args.all_units)
    path = Path(args.out_dir) / f"{args.eid}.h5"
    save(data, path)

    # read the file back as a check
    check = Data.load(str(path))
    regions, counts = np.unique(np.asarray(check.units.region).astype(str), return_counts=True)
    top = ", ".join(f"{r} ({c})" for r, c in sorted(zip(regions, counts), key=lambda p: -p[1])[:8])
    print(f"Saved {path}")
    print(f"  units:  {len(check.units.id)} ({'all' if args.all_units else 'label == 1'})")
    print(f"  spikes: {len(check.spikes.timestamps):,}")
    print(f"  trials: {len(check.trials.start)}")
    print(f"  top regions: {top}")


if __name__ == "__main__":
    main()
