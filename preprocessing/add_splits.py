"""Add train/valid/test splits to torch_brain Data objects (HDF5): time AND units.

Time axis (same for every split):
    data.train_domain, data.valid_domain, data.test_domain   Interval

Unit axis
    data.units.role__<regime>__<name>   int8 per unit: 1 train, 2 val, 3 test, 0 drop, -1 absent
    e.g. role__region_kfold__fold0. Units are matched to the manifest by unit_uuid.

<eid>.splits.json: trial_ids per split and, per manifest, {unit position: test_group} for 
val/test units (held-out region / anchor).

Usage (from spike_fm/; sync s3://foundation-modeling-spiking/ibl-bwm/v1/splits/v1 to splits/v1):
    python -m preprocessing.add_splits --blocks <file.h5> [...]                         # time only
    python -m preprocessing.add_splits --manifest region_kfold/fold0 <file.h5> [...]    # units only
    python -m preprocessing.add_splits --blocks \
        --manifest region_kfold/fold0 --manifest distance_ladder/core_PO_r500 <file.h5> [...]
    python -m preprocessing.add_splits --random <file.h5>

Sessions in session_exclusions.csv are skipped. Run before add_wheel (it reads train_domain).
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from torch_brain.data import Data, Interval

DEFAULT_SPLITS_DIR = Path("splits/v1")
sys.path.insert(0, str(DEFAULT_SPLITS_DIR))
import ibl_splits as S  

SEED = 0

DEFAULT_TIMES = Path("splits/v1/session_times.csv")             # from ibl-bwm/v1/splits/v1/
DEFAULT_EXCLUSIONS = Path("tables/session_exclusions.csv")      # from ibl-bwm/v1/tables/
SPLIT_FRACTIONS = {"train": 0.64, "valid": 0.16, "test": 0.20}  # --random only

# team time blocks: rule and parameters live in ibl_splits
BLOCK_ROLE_TO_SPLIT = {"train": "train", "val": "valid", "test": "test"}  # ibl_splits role -> torch_brain split

# trial rules of the team's region-split baselines (Sophie's doc, section 5)
WINDOW = (-0.4, 1.0)        # s around first movement; must fit inside one block
TARGET = (-0.2, 1.0)        # s around first movement; the wheel must cover it
MIN_RT, MAX_RT = 0.08, 2.0  # s, reaction time = firstMovement - stimOn


def trials_to_intervals(trials, picks):
    """{split: row indices into trials} -> {split: Interval of those trials}."""
    start, end = np.asarray(trials.start), np.asarray(trials.end)
    return {
        name: Interval(start=start[np.sort(idx)], end=end[np.sort(idx)])
        for name, idx in picks.items()
    }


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


def load_session_times(path):
    """eid -> (t0, t1): first and last spike time of the RAW session file (all units)."""
    df = pd.read_csv(path, dtype={"eid": str})
    for col in ("eid", "t0", "t1"):
        if col not in df.columns:
            raise SystemExit(f"{path} has no column {col!r}; its columns are {df.columns.tolist()}. "
                             f"Rename them in load_session_times().")
    return {e: (float(a), float(b)) for e, a, b in zip(df["eid"], df["t0"], df["t1"])}


def load_exclusions(path):
    """Set of eids to skip (spike/behaviour clock offset). Empty set if the file is missing."""
    if path is None or not Path(path).exists():
        print(f"warning: no exclusion file at {path}; no sessions will be skipped")
        return set()
    df = pd.read_csv(path, dtype=str)
    col = "eid" if "eid" in df.columns else df.columns[0]
    return set(df[col])


def merge(start, end):
    """Sort intervals and merge any that overlap, so the Interval is valid."""
    if len(start) == 0:
        return start, end
    order = np.argsort(start)
    start, end = start[order], end[order]
    out_s, out_e = [start[0]], [end[0]]
    for s, e in zip(start[1:], end[1:]):
        if s <= out_e[-1]:
            out_e[-1] = max(out_e[-1], e)
        else:
            out_s.append(s)
            out_e.append(e)
    return np.array(out_s), np.array(out_e)


def wheel_covers(fm, wheel_t):
    """Rule 4: the wheel trace spans the target window of each trial."""
    if wheel_t is None or len(wheel_t) == 0:
        return np.zeros(len(fm), dtype=bool)
    return (wheel_t[0] <= fm + TARGET[0]) & (wheel_t[-1] >= fm + TARGET[1])


def block_split(trials, t0, t1, wheel_t=None, full_train_blocks=False):
    """Team time-block split; return ({split: Interval}, {split: trial_ids})."""
    if not hasattr(trials, "trial_id"):
        raise RuntimeError("data.trials has no trial_id; reconvert with convert_session.py")

    # finite first movement, BWM mask, reaction time
    fm = np.asarray(trials.first_movement_time, dtype=np.float64)
    stim = np.asarray(trials.stim_on_time, dtype=np.float64)
    rt = fm - stim
    ok = np.isfinite(fm) & np.isfinite(rt) & (rt >= MIN_RT) & (rt <= MAX_RT)
    if hasattr(trials, "bwm_mask"):
        ok &= np.asarray(trials.bwm_mask) == 1
    else:
        print("  warning: no bwm_mask in trials; using the reaction-time rule only")

    # wheel covers the target window
    if wheel_t is not None:
        ok &= wheel_covers(np.where(ok, fm, 0.0), wheel_t)
    else:
        print("  warning: no wheel timestamps; rule 4 (wheel coverage) not checked")

    # rule 3: whole window inside one block, using Rohit's blocks.
    # Blocks of the same role are never adjacent in the cycle and the 20 s gap between blocks is
    # longer than the 1.4 s window, so "both window ends in a role-X block" = "inside one X block".
    blocks = S.time_blocks(t0, t1)
    w0, w1 = fm + WINDOW[0], fm + WINDOW[1]
    w0_ok, w1_ok = np.where(ok, w0, -np.inf), np.where(ok, w1 - 1e-9, -np.inf)
    # (w1 - 1e-9: a window ending exactly at the block end still counts as inside)

    trial_id = np.asarray(trials.trial_id)
    splits, ids = {}, {}
    for block_role, name in BLOCK_ROLE_TO_SPLIT.items():
        sel = ok & S.in_blocks(w0_ok, blocks, block_role) & S.in_blocks(w1_ok, blocks, block_role)
        ids[name] = trial_id[sel]
        if name == "train" and full_train_blocks:
            b = blocks[blocks["role"] == "train"]
            s, e = b["start"].to_numpy(), b["end"].to_numpy()
        else:
            s, e = merge(w0[sel], w1[sel])
        splits[name] = Interval(start=np.asarray(s, dtype=np.float64),
                                end=np.asarray(e, dtype=np.float64))
    return splits, ids


ROLE_CODE = {"drop": 0, "train": 1, "val": 2, "test": 3}  # stored per unit; -1 = not in manifest
DEFAULT_SPLITS_ROOT = "splits/v1"  # local copy of s3://foundation-modeling-spiking/ibl-bwm/v1/splits/v1


def role_attr(split_id):
    """'region_kfold/fold0' -> 'role__region_kfold__fold0' (name of the per-unit array)."""
    return "role__" + split_id.replace("/", "__")


def load_manifests(split_ids, root):
    """{split_id: {eid: DataFrame(unit_uuid, role, test_group)}}, each manifest read once."""
    out = {}
    for sid in split_ids:
        m = S.load_split(sid, root=root, with_units=True)
        if "unit_uuid" not in m.columns:
            raise SystemExit(f"{sid}: units_index.parquet has no unit_uuid column; "
                             f"columns are {m.columns.tolist()}")
        cols = ["unit_uuid", "role"] + (["test_group"] if "test_group" in m.columns else [])
        m = m[["eid"] + cols].copy()
        m["eid"] = m["eid"].astype(str)
        m["unit_uuid"] = m["unit_uuid"].astype(str)
        out[sid] = {eid: g[cols].set_index("unit_uuid") for eid, g in m.groupby("eid")}
        print(f"loaded {sid}: {len(m):,} units, {len(out[sid])} sessions")
    return out


def unit_roles(data, manifest_eid):
    """Role code per unit of this h5 (via unit_uuid), and {unit position: test_group}."""
    if not hasattr(data.units, "unit_uuid"):
        raise RuntimeError("data.units has no unit_uuid; reconvert with convert_session.py")
    uuids = np.array([u.decode() if isinstance(u, bytes) else str(u)
                      for u in np.asarray(data.units.unit_uuid)])
    codes = np.full(len(uuids), -1, dtype=np.int8)
    groups = {}
    if manifest_eid is None:  # session not in this manifest: every unit absent
        return codes, groups
    found = np.isin(uuids, manifest_eid.index)
    rows = manifest_eid.loc[uuids[found]]
    codes[found] = rows["role"].map(ROLE_CODE).to_numpy(dtype=np.int8)
    if "test_group" in rows.columns:
        for pos, (role, grp) in zip(np.flatnonzero(found), zip(rows["role"], rows["test_group"])):
            if role in ("val", "test") and isinstance(grp, str) and grp:
                groups[int(pos)] = grp
    return codes, groups


def add_splits(path, mode=None, times=None, full_train_blocks=False, manifests=None):
    """Write the time domains (if mode is set) and per-split unit roles (if manifests) into the h5."""
    with h5py.File(path, "r") as file:
        data = Data.from_hdf5(file)
        data.materialize()

    eid = str(data.session.id)
    sidecar_path = path.with_suffix(".splits.json")
    sidecar = json.loads(sidecar_path.read_text()) if sidecar_path.exists() else {"eid": eid}
    lines = [f"{path.name}:"]

    # time axis
    if mode is not None:
        ids = None
        if mode == "blocks":
            if eid not in times:
                raise KeyError(f"session {eid} is not in session_times.csv")
            t0, t1 = times[eid]
            wheel_t = np.asarray(data.wheel.timestamps) if hasattr(data, "wheel") else None
            splits, ids = block_split(data.trials, t0, t1, wheel_t, full_train_blocks)
            source = "team time blocks" + (", full train blocks" if full_train_blocks else "")
        else:
            splits = trial_random_split(data.trials)
            source = "random"

        for name, interval in splits.items():
            setattr(data, f"{name}_domain", interval)
        if ids is not None:
            sidecar["trials"] = {k: v.tolist() for k, v in ids.items()}

        lines.append(f"  time ({source})")
        for name, interval in splits.items():
            n = len(ids[name]) if ids is not None else len(interval.start)
            lines.append(f"    {name:5s} {n:4d} trials, {(interval.end - interval.start).sum():6.0f} s")

    # unit axis
    for sid, by_eid in (manifests or {}).items():
        codes, groups = unit_roles(data, by_eid.get(eid))
        setattr(data.units, role_attr(sid), codes)
        sidecar.setdefault("test_groups", {})[sid] = groups
        n = {r: int((codes == c).sum()) for r, c in ROLE_CODE.items()}
        missing = int((codes == -1).sum())
        lines.append(f"  units {sid}: train {n['train']}, val {n['val']}, test {n['test']}, "
                     f"drop {n['drop']}" + (f", NOT IN MANIFEST {missing}" if missing else ""))

    # write to a temp file first so a crash can't leave a half-written h5
    tmp = path.with_suffix(".tmp.h5")
    with h5py.File(tmp, "w") as file:
        data.to_hdf5(file)
    tmp.replace(path)
    sidecar_path.write_text(json.dumps(sidecar))
    print("\n".join(lines))


def session_id(path):
    """Read the eid of an h5."""
    with h5py.File(path, "r") as file:
        data = Data.from_hdf5(file)
        return str(data.session.id)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="+", type=Path, help="HDF5 files to add splits to")
    time = parser.add_mutually_exclusive_group()
    time.add_argument("--blocks", action="store_true", help="time: team time blocks (ibl_splits)")
    time.add_argument("--random", action="store_true", help="time: random trial split")
    parser.add_argument("--manifest", action="append", default=[],
                        help="units: split id, e.g. region_kfold/fold0 (repeat for several)")
    parser.add_argument("--splits-root", default=DEFAULT_SPLITS_ROOT,
                        help="folder (or s3 path) with SPLITS.json, units_index.parquet, manifests")
    parser.add_argument("--session-times", type=Path, default=DEFAULT_TIMES,
                        help="with --blocks: session_times.csv (eid, t0, t1)")
    parser.add_argument("--exclusions", type=Path, default=DEFAULT_EXCLUSIONS,
                        help="session_exclusions.csv; listed sessions are skipped")
    parser.add_argument("--full-train-blocks", action="store_true",
                        help="with --blocks: train_domain = whole train blocks, not trial windows")
    args = parser.parse_args()

    mode = "blocks" if args.blocks else "random" if args.random else None
    if mode is None and not args.manifest:
        parser.error("nothing to do: give --blocks/--random and/or --manifest")

    times = load_session_times(args.session_times) if mode == "blocks" else None
    manifests = load_manifests(args.manifest, args.splits_root) if args.manifest else None
    excluded = load_exclusions(args.exclusions)

    for path in args.files:
        if session_id(path) in excluded:
            print(f"{path.name}: skipped (in session_exclusions.csv)")
            continue
        add_splits(path, mode=mode, times=times,
                   full_train_blocks=args.full_train_blocks, manifests=manifests)


if __name__ == "__main__":
    main()