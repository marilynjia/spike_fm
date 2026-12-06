"""Check the split manifests against the session files on S3.

For every session, reads only units/unit_index, units/unit_uuid and the first and last spike time
(byte-range reads, no full download) and confirms they match units_index.parquet.
Writes session_times.csv (eid, t0, t1, n_units) next to the manifests.

Usage:
  python check_sessions.py --splits splits/v1 --profile bwm
  python check_sessions.py --splits splits/v1 --profile bwm --sample 20
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import s3fs

SESSIONS = "foundation-modeling-spiking/ibl-bwm/v1/sessions"


def check_one(fs, eid, expected):
    with fs.open(f"{SESSIONS}/{eid}.h5", "rb", block_size=1 << 20) as fh, h5py.File(fh, "r") as f:
        idx = f["units/unit_index"][:].astype(np.int64)
        uuid = np.array([v.decode() if isinstance(v, bytes) else str(v) for v in f["units/unit_uuid"][:]])
        t = f["spikes/times"]
        t0, t1 = float(t[0]), float(t[-1])
    problems = []
    exp = expected.sort_values("unit_index")
    if len(idx) != len(exp):
        problems.append(f"{len(idx)} units in file, {len(exp)} in units_index")
    else:
        order = np.argsort(idx)
        if not (idx[order] == exp["unit_index"].to_numpy()).all():
            problems.append("unit_index values differ")
        elif not (uuid[order] == exp["unit_uuid"].astype(str).to_numpy()).all():
            problems.append("unit_uuid differs for some unit_index")
    if not t1 > t0:
        problems.append("spike times not increasing")
    elif t1 - t0 < 1500:
        problems.append(f"session only {t1 - t0:.0f} s; fewer than 5 blocks")
    return eid, t0, t1, len(idx), problems


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", default="splits/v1")
    p.add_argument("--profile", default=None)
    p.add_argument("--sample", type=int, default=None, help="check a random subset of sessions")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    units = pd.read_parquet(Path(args.splits) / "units_index.parquet", columns=["eid", "unit_index", "unit_uuid"])
    units["eid"] = units["eid"].astype(str)
    eids = sorted(units["eid"].unique())
    if args.sample:
        eids = list(np.random.default_rng(0).choice(eids, args.sample, replace=False))
    groups = dict(tuple(units.groupby("eid")))
    fs = s3fs.S3FileSystem(profile=args.profile)

    rows, bad = [], {}
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(check_one, fs, e, groups[e]): e for e in eids}
        for i, fut in enumerate(as_completed(futs), 1):
            e = futs[fut]
            try:
                eid, t0, t1, n, problems = fut.result()
                rows.append({"eid": eid, "t0": t0, "t1": t1, "n_units": n})
                if problems:
                    bad[eid] = problems
            except Exception as err:
                bad[e] = [repr(err)]
            if i % 25 == 0 or i == len(eids):
                print(f"{i}/{len(eids)} sessions checked, {len(bad)} with problems", flush=True)

    if not args.sample:
        pd.DataFrame(rows).sort_values("eid").to_csv(Path(args.splits) / "session_times.csv", index=False)
    if bad:
        for e, pr in sorted(bad.items()):
            print(f"  {e}: {'; '.join(pr)}")
        sys.exit(1)
    print(f"all {len(eids)} sessions match units_index")


if __name__ == "__main__":
    main()
