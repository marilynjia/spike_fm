"""Load IBL Brain-Wide Map data for one split, with the split's rules applied.

    from bwm import load_split

    split = load_split("region_kfold/fold0")              # train_qc="all" by default
    for s in split:                                        # one session at a time
        t, u = s.train()                                   # train units, train blocks
        t, u = s.context("test")                           # train units, test blocks: model input when scoring test
        t, u = s.targets("test")                           # test units, test blocks: what gets scored
        trials = s.trials()

Command line:
    python -m bwm list                                     # every split
    python -m bwm fetch region_kfold/fold0 [--dry-run]     # download the split's sessions ahead of time
"""

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import NamedTuple

import boto3
import h5py
import numpy as np
import pandas as pd

BUCKET = "foundation-modeling-spiking"
PREFIX = "ibl-bwm/v1"
ROOT = Path(os.environ.get("BWM_ROOT", "/data/cache/ibl-bwm/v1"))
ROLES = ("train", "val", "test")
TRAIN_QC = ("all", "ibl_good", "ks2_good", "target")
RESERVE_GB = 50
EXCLUSIONS_KEY = "tables/session_exclusions.csv"

_s3 = None


def _client():
    global _s3
    if _s3 is None:
        _s3 = boto3.client("s3")
    return _s3


def _download(key, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.part")
    _client().download_file(BUCKET, f"{PREFIX}/{key}", str(tmp))
    tmp.replace(dest)


def _sync_prefix(key_prefix, root):
    pages = _client().get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=f"{PREFIX}/{key_prefix}")
    for page in pages:
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(PREFIX) + 1:]
            dest = root / rel
            if not dest.exists() or dest.stat().st_size != obj["Size"]:
                _download(rel, dest)


def load_exclusions(root=ROOT, download=True):
    """Sessions excluded from every split by default (eid, subject, reason). Re-fetched from S3 on each call."""
    path = Path(root) / EXCLUSIONS_KEY
    if download:
        try:
            _download(EXCLUSIONS_KEY, path)
        except Exception as e:
            if "404" not in str(e) and "Not Found" not in str(e):
                raise
            return pd.DataFrame(columns=["eid", "subject", "reason"])
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["eid", "subject", "reason"])


def _splits_module(root):
    splits_dir = Path(root) / "splits/v1"
    if not (splits_dir / "SPLITS.json").exists():
        _sync_prefix("splits/v1/", Path(root))
    if str(splits_dir) not in sys.path:
        sys.path.insert(0, str(splits_dir))
    import ibl_splits
    return ibl_splits


class Spikes(NamedTuple):
    times: np.ndarray
    unit_index: np.ndarray


class Split:
    """One split's manifest joined with unit metadata. Iterate it to get Session objects."""

    def __init__(self, split_id, train_qc="all", root=ROOT, download=True, include_excluded=False):
        if train_qc not in TRAIN_QC:
            raise ValueError(f"train_qc must be one of {TRAIN_QC}")
        self.id, self.train_qc, self.root, self.download = split_id, train_qc, Path(root), download
        self._S = _splits_module(self.root) if download else self._local_splits_module()
        m = self._S.load_split(split_id, root=str(self.root / "splits/v1"), with_units=True)
        m["eid"] = m["eid"].astype(str)
        self.excluded = set() if include_excluded else set(load_exclusions(self.root, download)["eid"].astype(str))
        keep = (m["role"] != "drop") & ~m["eid"].isin(self.excluded)
        train = m["role"] == "train"
        keep &= ~train | self._passes_qc(m)
        self.units = m[keep].reset_index(drop=True)
        self.eids = sorted(self.units["eid"].unique())

    def _local_splits_module(self):
        sys.path.insert(0, str(self.root / "splits/v1"))
        import ibl_splits
        return ibl_splits

    def _passes_qc(self, m):
        if self.train_qc == "all":
            return pd.Series(True, index=m.index)
        if self.train_qc == "ibl_good":
            return m["is_good"].astype(bool)
        if self.train_qc == "target":
            return m["is_target"].astype(bool)
        path = self.root / "tables/units.parquet"
        if not path.exists():
            _download("tables/units.parquet", path)
        ks2 = pd.read_parquet(path, columns=["unit_uuid", "ks2_label"])
        good = ks2["ks2_label"].astype(str).str.lower().isin({"good", "1", "1.0"})
        return m["unit_uuid"].astype(str).isin(set(ks2.loc[good, "unit_uuid"].astype(str)))

    def __len__(self):
        return len(self.eids)

    def __iter__(self):
        for eid in self.eids:
            yield self.session(eid)

    def session(self, eid):
        return Session(self, str(eid))

    def counts(self):
        return self.units.groupby("role", observed=True).size().reindex(list(ROLES), fill_value=0)

    def fetch(self, dry_run=False):
        sizes = {}
        pages = _client().get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=f"{PREFIX}/sessions/")
        for page in pages:
            for obj in page.get("Contents", []):
                sizes[obj["Key"].rsplit("/", 1)[-1].removesuffix(".h5")] = obj["Size"]
        missing = [e for e in self.eids if e not in sizes]
        if missing:
            raise FileNotFoundError(f"{len(missing)} sessions not on S3, e.g. {missing[:3]}")
        path = lambda e: self.root / "sessions" / f"{e}.h5"
        todo = [e for e in self.eids if not path(e).exists() or path(e).stat().st_size != sizes[e]]
        need = sum(sizes[e] for e in todo) / 1e9
        self.root.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(self.root).free / 1e9
        print(f"{self.id}: {len(self.eids)} sessions, {len(self.eids) - len(todo)} cached, "
              f"{len(todo)} to download ({need:.1f} GB); {free:.0f} GB free")
        if dry_run or not todo:
            return
        if need > free - RESERVE_GB:
            raise OSError(f"not enough disk: need {need:.0f} GB and keep {RESERVE_GB} GB free")
        for i, e in enumerate(todo, 1):
            _download(f"sessions/{e}.h5", path(e))
            print(f"[{i}/{len(todo)}] {e}")

    def __repr__(self):
        c = self.counts()
        return (f"Split({self.id!r}, train_qc={self.train_qc!r}, sessions={len(self)}, "
                f"train={c['train']}, val={c['val']}, test={c['test']}, excluded_sessions={len(self.excluded)})")


class Session:
    """One session of a split. Spike methods return Spikes(times, unit_index) with the split's rules applied."""

    def __init__(self, split, eid):
        self.split, self.eid = split, eid
        self.units = split.units[split.units["eid"] == eid].reset_index(drop=True)
        self.path = split.root / "sessions" / f"{eid}.h5"
        self._spikes = None
        self._blocks = None

    def _file(self):
        if not self.path.exists():
            if not self.split.download:
                raise FileNotFoundError(self.path)
            _download(f"sessions/{self.eid}.h5", self.path)
        return h5py.File(self.path, "r")

    def _load(self):
        if self._spikes is None:
            with self._file() as f:
                t = f["spikes/times"][:]
                u = f["spikes/unit_index"][:].astype(np.int64)
                file_units = set(f["units/unit_index"][:].astype(np.int64).tolist())
            unknown = set(self.units["unit_index"].astype(np.int64)) - file_units
            if unknown:
                raise ValueError(f"{self.eid}: {len(unknown)} manifest units not in the session file")
            self._spikes = (t, u)
            self._blocks = self.split._S.time_blocks(t.min(), t.max())
        return self._spikes

    @property
    def blocks(self):
        self._load()
        return self._blocks

    def unit_ids(self, role):
        return self.units.loc[self.units["role"] == role, "unit_index"].to_numpy(np.int64)

    def in_blocks(self, times, role):
        """Boolean mask: which of `times` fall in this session's `role` time blocks."""
        return self.split._S.in_blocks(np.asarray(times), self.blocks, role)

    def _select(self, unit_role, block_role):
        if unit_role not in ROLES or block_role not in ROLES:
            raise ValueError(f"roles must be in {ROLES}")
        t, u = self._load()
        keep = np.isin(u, self.unit_ids(unit_role)) & self.in_blocks(t, block_role)
        return Spikes(t[keep], u[keep])

    def train(self):
        """Train units in train blocks: model input and training targets."""
        return self._select("train", "train")

    def context(self, role):
        """Train units in val or test blocks: model input when scoring that role."""
        if role not in ("val", "test"):
            raise ValueError("context role must be 'val' or 'test'")
        return self._select("train", role)

    def targets(self, role):
        """Val or test units in their own blocks: what gets scored."""
        if role not in ("val", "test"):
            raise ValueError("targets role must be 'val' or 'test'")
        return self._select(role, role)

    def descriptor_spikes(self, role):
        """Val or test units in train blocks. Only for computing unit descriptors (Aim 1), never as targets."""
        if role not in ("val", "test"):
            raise ValueError("descriptor role must be 'val' or 'test'")
        return self._select(role, "train")

    def _group(self, name):
        with self._file() as f:
            if name not in f:
                return None
            g = f[name]
            cols = {k: g[k][:] for k in g if isinstance(g[k], h5py.Dataset) and g[k].ndim == 1}
        df = pd.DataFrame(cols)
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].map(lambda v: v.decode() if isinstance(v, bytes) else v)
        return df

    def trials(self):
        return self._group("trials")

    def wheel(self):
        return self._group("wheel")

    def pose(self):
        return self._group("pose/left")

    def motion_energy(self):
        return self._group("motion_energy/left")

    def licks(self):
        return self._group("licks")

    def waveforms(self, kind="mean"):
        """Per-unit waveforms for this session's non-drop units, indexed like `self.units`."""
        with self._file() as f:
            w = f[f"waveforms/{kind}"][:]
        return w[self.units["unit_index"].to_numpy(np.int64)]

    def __repr__(self):
        return f"Session({self.eid}, " + ", ".join(f"{r}={len(self.unit_ids(r))}" for r in ROLES) + ")"


def load_split(split_id, train_qc="all", root=ROOT, download=True, include_excluded=False):
    """split_id: e.g. 'region_kfold/fold0' (see `python -m bwm list`).
    train_qc: which train units to keep. 'all' | 'ibl_good' | 'ks2_good' | 'target'. Never affects val/test units.
    download: fetch missing manifests and session files from S3 on first use.
    include_excluded: keep sessions listed in tables/session_exclusions.csv (skipped by default)."""
    return Split(split_id, train_qc=train_qc, root=root, download=download, include_excluded=include_excluded)


def list_splits(root=ROOT):
    return _splits_module(root).list_splits(root=str(Path(root) / "splits/v1"))


def _main():
    p = argparse.ArgumentParser(prog="python -m bwm", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list every split")
    f = sub.add_parser("fetch", help="download a split's sessions")
    f.add_argument("split")
    f.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.cmd == "list":
        cols = ["id", "regime", "n_train_units", "n_val_targets", "n_test_targets"]
        print(list_splits()[cols].to_string(index=False))
    else:
        load_split(a.split).fetch(dry_run=a.dry_run)


if __name__ == "__main__":
    _main()
