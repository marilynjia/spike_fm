"""Load IBL BWM split manifests and apply them to session files.

    import ibl_splits as S
    S.list_splits()                                   # every split id with its description and counts
    m = S.load_split("region_kfold/fold0")            # one row per unit: eid, unit_index, role, ...
    roles = S.session_roles(m, eid)                   # {"train": unit_index array, "val": ..., "test": ..., "drop": ...}
    blocks = S.time_blocks(spike_times.min(), spike_times.max())
    keep = S.in_blocks(spike_times, blocks, "train")
"""

import json

import numpy as np
import pandas as pd

ROOT = "s3://foundation-modeling-spiking/ibl-bwm/v1/splits/v1"
BLOCK_S = 300.0
EDGE_S = 10.0
PATTERN = ("train", "test", "train", "val", "test")


def _read_json(path):
    if path.startswith("s3://"):
        import fsspec
        with fsspec.open(path, "r") as fh:
            return json.load(fh)
    with open(path) as fh:
        return json.load(fh)


def index(root=ROOT):
    return _read_json(f"{root.rstrip('/')}/SPLITS.json")


def list_splits(root=ROOT, regime=None):
    rows = []
    for e in index(root)["splits"]:
        if regime and e["regime"] != regime:
            continue
        rows.append({"id": e["id"], "regime": e["regime"], "description": e["description"],
                     "n_test_targets": e["counts"]["test"]["targets"],
                     "n_val_targets": e["counts"]["val"]["targets"],
                     "n_train_units": e["counts"]["train"]["units"],
                     "pct_targets_held_out": e["pct_targets_held_out"]})
    return pd.DataFrame(rows)


def load_units(root=ROOT):
    return pd.read_parquet(f"{root.rstrip('/')}/units_index.parquet")


def load_split(split_id, root=ROOT, with_units=True):
    root = root.rstrip("/")
    entry = next((e for e in index(root)["splits"] if e["id"] == split_id), None)
    if entry is None:
        raise KeyError(f"unknown split {split_id!r}; see list_splits()")
    m = pd.read_parquet(f"{root}/{entry['path']}")
    if with_units:
        u = load_units(root).drop(columns=["eid", "unit_index"])
        m = pd.concat([m.reset_index(drop=True), u.reset_index(drop=True)], axis=1)
    return m


def sessions(manifest, roles=("train", "val", "test")):
    """Sessions that contain at least one unit with one of these roles."""
    return sorted(manifest.loc[manifest["role"].isin(roles), "eid"].astype(str).unique())


def session_roles(manifest, eid):
    s = manifest[manifest["eid"].astype(str) == str(eid)]
    return {r: s.loc[s["role"] == r, "unit_index"].to_numpy() for r in ("train", "val", "test", "drop")}


def time_blocks(t0, t1, block_s=BLOCK_S, edge_s=EDGE_S, pattern=PATTERN):
    """Interleaved blocks for one session; t0, t1 = first and last spike time in its file."""
    n = int(np.ceil((t1 - t0) / block_s))
    starts = t0 + block_s * np.arange(n)
    return pd.DataFrame({"start": starts + edge_s,
                         "end": np.minimum(starts + block_s - edge_s, t1),
                         "role": [pattern[i % len(pattern)] for i in range(n)]}).query("end > start")


def in_blocks(times, blocks, role):
    b = blocks[blocks["role"] == role]
    lo, hi = b["start"].to_numpy(), b["end"].to_numpy()
    i = np.searchsorted(lo, times, side="right") - 1
    ok = i >= 0
    ok[ok] = times[ok] < hi[i[ok]]
    return ok
