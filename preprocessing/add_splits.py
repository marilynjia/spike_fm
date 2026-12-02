"""Add train/valid/test splits to torch_brain Data objects (HDF5).

To each HDF5, add:
    data.train_domain  Interval   start/end of the training trials
    data.valid_domain  Interval   start/end of the validation trials
    data.test_domain   Interval   start/end of the test trials

Two ways to split:
    --table  (default)  read each trial's role from a split table, so every model
                        on the team uses the exact same trials. The default table,
                        splits/ibl_baseline_trial_splits.csv, is the "Trial splits" tab
                        of the team's IBL_baseline_sessions_and_splits.xlsx:
                        columns eid, mouse, trial_id, main, fold0..fold4,
                        values train / valid / test. Trials not in the table get no split.
    --random            assign whole trials at random (70/10/20, seed 0), for
                        sessions that are not in the table.

Trials are matched on data.trials.trial_id (row index in IBL's trials table), which
convert_session.py stores. Domains are whole trials (start to end); evaluation
windows (e.g. -0.2..+1.0 s around first movement) are chosen at evaluation time.

Usage:
    python add_splits.py <file.h5> [...]                    # main split from the table
    python add_splits.py --column fold2 <file.h5> [...]     # 5-fold version, fold 2
    python add_splits.py --random <file.h5> [...]
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from torch_brain.data import Data, Interval

SPLITS = ("train", "valid", "test")
DEFAULT_TABLE = Path(__file__).resolve().parent.parent / "splits" / "ibl_baseline_trial_splits.csv"

SPLIT_FRACTIONS = {"train": 0.7, "valid": 0.1, "test": 0.2}
SEED = 0


def load_split_table(path=DEFAULT_TABLE):
    """Read a split table: one row per trial, columns eid, trial_id and one column per split."""
    return pd.read_csv(path, dtype={"eid": str, "trial_id": np.int64})


def trials_to_intervals(trials, picks):
    """{split: row indices into trials} -> {split: Interval of those trials}."""
    start, end = np.asarray(trials.start), np.asarray(trials.end)
    return {
        name: Interval(start=start[np.sort(idx)], end=end[np.sort(idx)])
        for name, idx in picks.items()
    }


def split_from_table(trials, table, eid, column="main"):
    """Assign trials to splits as listed in the table; return {split: Interval}.

    Raises if the session is not in the table, the h5 has no trial_id, or the table
    lists trials that the h5 does not have (a sign the trial tables differ).
    """
    if not hasattr(trials, "trial_id"):
        raise RuntimeError("data.trials has no trial_id; reconvert with convert_session.py")
    if column not in table.columns:
        raise ValueError(f"no column {column!r} in the split table")

    rows = table[table["eid"] == eid]
    if len(rows) == 0:
        raise KeyError(f"session {eid} is not in the split table (use --random?)")

    trial_id = np.asarray(trials.trial_id)
    missing = np.setdiff1d(rows["trial_id"], trial_id)
    if len(missing):
        raise RuntimeError(f"{len(missing)} trials in the table are not in the h5, "
                           f"e.g. trial_id {missing[:5].tolist()}")

    unknown = set(rows[column]) - set(SPLITS)
    if unknown:
        raise ValueError(f"unknown split names in {column!r}: {unknown}")

    role = dict(zip(rows["trial_id"], rows[column]))
    picks = {name: np.flatnonzero([role.get(i) == name for i in trial_id]) for name in SPLITS}

    # The table's trials should be exactly the BWM-mask trials; warn if not.
    if hasattr(trials, "bwm_mask"):
        in_mask = set(trial_id[np.asarray(trials.bwm_mask) == 1])
        in_table = set(rows["trial_id"])
        if in_mask != in_table:
            print(f"  warning: bwm_mask and the split table disagree "
                  f"({len(in_mask - in_table)} only in mask, {len(in_table - in_mask)} only in table)")

    return trials_to_intervals(trials, picks)


def trial_random_split(trials, seed=SEED):
    """Randomly assign whole trials to splits; return {split: Interval}."""
    n = len(trials.start)
    order = np.random.default_rng(seed).permutation(n)
    n_train = round(SPLIT_FRACTIONS["train"] * n)
    n_valid = round(SPLIT_FRACTIONS["valid"] * n)
    picks = {
        "train": order[:n_train],
        "valid": order[n_train : n_train + n_valid],
        "test": order[n_train + n_valid :],
    }
    return trials_to_intervals(trials, picks)


def add_splits(path, table=None, column="main"):
    """Write {train,valid,test}_domain into the h5. table=None means a random split."""
    with h5py.File(path, "r") as file:
        data = Data.from_hdf5(file)
        data.materialize()

    eid = str(data.session.id)
    if table is None:
        splits = trial_random_split(data.trials)
    else:
        splits = split_from_table(data.trials, table, eid, column)

    for name, interval in splits.items():
        setattr(data, f"{name}_domain", interval)

    # write to a temp file first so a crash can't leave a half-written h5
    tmp = path.with_suffix(".tmp.h5")
    with h5py.File(tmp, "w") as file:
        data.to_hdf5(file)
    tmp.replace(path)

    source = "random" if table is None else f"table, column {column!r}"
    print(f"{path.name} ({source}):")
    for name, interval in splits.items():
        print(f"  {name:5s} {len(interval.start):4d} trials, "
              f"{(interval.end - interval.start).sum():6.0f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="+", type=Path, help="HDF5 files to add splits to")
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE, help="split table (csv)")
    parser.add_argument("--column", default="main", help="split column: main, fold0 .. fold4")
    parser.add_argument("--random", action="store_true", help="random split instead of the table")
    args = parser.parse_args()

    table = None if args.random else load_split_table(args.table)
    for path in args.files:
        add_splits(path, table, args.column)


if __name__ == "__main__":
    main()
