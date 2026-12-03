"""Direct reader for the team's IBL BWM session files and split manifests (no bwm.py needed).

Follows splits/v1/README.md: one manifest row per unit (role = train / val / test / drop), 5-minute time blocks
cycling train, test, train, val, test from the session's first spike, 10 s trimmed from each block edge.
Gives each session the same methods the EC2 guide documents for bwm sessions, so the pipeline can use either.

Data root (first that exists): --root, $BWM_ROOT, /data/cache/ibl-bwm/v1, ./real_sample
  <root>/sessions/<eid>.h5                      team session file (needs h5py), downloaded from S3 if missing
  <root>/splits/v1/<regime>/<name>.parquet      split manifest; <root>/splits/v1/units_index.parquet
or, for testing on a laptop, the unpacked copies written by export_for_claude.py:
  <root>/<eid>/spikes__times.npy ...            <root>/splits/fold0.csv.gz, units_index.csv.gz
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

S3_BUCKET, S3_PREFIX = "foundation-modeling-spiking", "ibl-bwm/v1"
BLOCK_S, EDGE_S, PATTERN = 300.0, 10.0, ("train", "test", "train", "val", "test")
QC_COL = {"ibl_good": "is_good", "target": "is_target", "all": None}


def find_root(root=None):
    for c in [root, os.environ.get("BWM_ROOT"), "/data/cache/ibl-bwm/v1", str(Path(__file__).resolve().parent / "real_sample")]:
        if c and Path(c).is_dir():
            return Path(c)
    raise FileNotFoundError("No data folder found. Pass --root or set BWM_ROOT.")


def _s3_get(key, dest):
    import boto3
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    boto3.client("s3").download_file(S3_BUCKET, f"{S3_PREFIX}/{key}", str(tmp))
    tmp.rename(dest)


def _table(root, rel, download):
    """Read a split table: parquet under splits/v1/, or the unpacked csv.gz; download the parquet if allowed."""
    name = Path(rel).stem
    cands = [root / "splits" / "v1" / f"{rel}.parquet", root / "splits" / f"{rel}.parquet",
             root / "splits" / f"{rel.replace('/', '__')}.csv.gz", root / "splits" / f"{name}.csv.gz"]
    for p in cands:
        if p.exists():
            return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, keep_default_na=True, low_memory=False)
    if download:
        _s3_get(f"splits/v1/{rel}.parquet", cands[0])
        return pd.read_parquet(cands[0])
    raise FileNotFoundError(f"split table {rel} not found under {root}/splits")


class DirectSession:
    def __init__(self, eid, units, root, download):
        self.eid, self.units, self._root, self._download = eid, units.reset_index(drop=True), root, download
        self._d = None

    # ---- files
    def _paths(self):
        return self._root / "sessions" / f"{self.eid}.h5", self._root / self.eid

    def available(self):
        h5, npy = self._paths()
        return h5.exists() or (npy / "spikes__times.npy").exists() or self._download

    def _load(self):
        if self._d is not None:
            return self._d
        h5, npy = self._paths()
        d = {}
        if not h5.exists() and not (npy / "spikes__times.npy").exists():
            _s3_get(f"sessions/{self.eid}.h5", h5)
        if h5.exists():
            import h5py
            with h5py.File(h5, "r") as f:
                d["t"] = f["spikes/times"][:]; d["u"] = f["spikes/unit_index"][:].astype(np.int64)
                d["trials"] = pd.DataFrame({k: f["trials"][k][:] for k in f["trials"] if f["trials"][k].ndim == 1}) if "trials" in f else None
                d["wheel"] = pd.DataFrame({k: f["wheel"][k][:] for k in ("timestamps", "position")}) if "wheel" in f else None
        else:
            d["t"] = np.load(npy / "spikes__times.npy"); d["u"] = np.load(npy / "spikes__unit_index.npy").astype(np.int64)
            tr = {p.stem.split("__", 1)[1]: np.load(p) for p in sorted(npy.glob("trials__*.npy"))}
            d["trials"] = pd.DataFrame({k: v for k, v in tr.items() if v.ndim == 1}) if tr else None
            w = npy / "wheel__timestamps.npy"
            d["wheel"] = pd.DataFrame({"timestamps": np.load(w), "position": np.load(npy / "wheel__position.npy")}) if w.exists() else None
        t0, t1 = float(d["t"].min()), float(d["t"].max())
        n = int(np.ceil((t1 - t0) / BLOCK_S)); starts = t0 + BLOCK_S * np.arange(n)
        b = pd.DataFrame({"start": starts + EDGE_S, "end": np.minimum(starts + BLOCK_S - EDGE_S, t1),
                          "role": [PATTERN[i % len(PATTERN)] for i in range(n)]}).query("end > start")
        d["blocks"] = b
        self._d = d
        return d

    def release(self):
        self._d = None

    # ---- the documented session methods
    def unit_ids(self, role):
        return self.units.loc[self.units.role == role, "unit_index"].to_numpy(np.int64)

    def in_blocks(self, times, role):
        b = self._load()["blocks"]; b = b[b.role == role]
        lo, hi = b.start.to_numpy(), b.end.to_numpy()
        times = np.asarray(times, float)
        i = np.searchsorted(lo, times, side="right") - 1
        ok = i >= 0
        ok[ok] = times[ok] < hi[i[ok]]
        return ok

    def _sel(self, unit_role, block_role):
        d = self._load(); ids = self.unit_ids(unit_role)
        lut = np.zeros(int(max(d["u"].max(), ids.max(initial=0))) + 1, bool); lut[ids] = True
        m = lut[d["u"]]
        m[m] = self.in_blocks(d["t"][m], block_role)
        return d["t"][m], d["u"][m]

    def train(self): return self._sel("train", "train")
    def context(self, r): return self._sel("train", r)
    def targets(self, r): return self._sel(r, r)
    def descriptor_spikes(self, r): return self._sel(r, "train")
    def trials(self): return self._load()["trials"]
    def wheel(self): return self._load()["wheel"]


class DirectSplit:
    def __init__(self, sessions):
        self._all = sessions
        self.sessions = [s for s in sessions if s.available()]
        if len(self.sessions) < len(sessions):
            print(f"[direct_loader] {len(self.sessions)} of {len(sessions)} sessions have data here; the rest are skipped.")

    def __len__(self): return len(self.sessions)
    def __getitem__(self, i): return self.sessions[i]
    def __iter__(self): return iter(self.sessions)


def load_split(split_id, train_qc="ibl_good", root=None, download=None):
    """Sessions of one split. train_qc: which TRAIN units to keep (all | ibl_good | target). Val/test units are fixed by the split."""
    if train_qc not in QC_COL:
        raise ValueError(f"train_qc must be one of {list(QC_COL)} with the direct loader (ks2_good is not in units_index)")
    root = find_root(root)
    if download is None:
        download = (root / "sessions").is_dir() or str(root).startswith("/data")
    m = _table(root, split_id, download); u = _table(root, "units_index", download)
    if len(m) != len(u) or not (m["unit_index"].to_numpy() == u["unit_index"].to_numpy()).all() or not (m["eid"].astype(str).to_numpy() == u["eid"].astype(str).to_numpy()).all():
        raise ValueError("split manifest and units_index are not in the same row order")
    df = pd.concat([m.reset_index(drop=True), u.drop(columns=["eid", "unit_index"]).reset_index(drop=True)], axis=1)
    df["eid"] = df["eid"].astype(str); df["role"] = df["role"].astype(str)
    hold = [r for r in os.environ.get("BWM_CODE_TEST_HOLDOUT", "").split(",") if r]
    if hold:      # CODE TESTING ONLY: pretend these regions are held out, to exercise the unseen-unit code on a laptop
        print(f"[direct_loader] WARNING: BWM_CODE_TEST_HOLDOUT={hold} overrides the split file. Scores from this run are not results.")
        m_ = (df.role == "train") & df["beryl"].astype(str).isin(hold) & df["is_target"].astype(bool)
        df.loc[m_, "role"] = "test"; df["test_group"] = df["test_group"].astype(object); df.loc[m_, "test_group"] = df.loc[m_, "beryl"].astype(str)
        df.loc[(df.role == "train") & df["beryl"].astype(str).isin(hold), "role"] = "drop"
    qc = QC_COL[train_qc]
    if qc is not None:                                    # train units failing the QC choice are left out of this run
        fail = (df.role == "train") & ~df[qc].astype(bool)
        df.loc[fail, "role"] = "drop"
    df = df[df.role != "drop"]
    sessions = [DirectSession(eid, g, root, download) for eid, g in df.groupby("eid", sort=True) if (g.role == "train").any()]
    return DirectSplit(sessions)
