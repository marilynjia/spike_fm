"""Independent checks on a splits folder, using only the files in it.

Usage:
  python verify_splits.py splits/v1          (local copy)
  python verify_splits.py s3://foundation-modeling-spiking/ibl-bwm/v1/splits/v1 --profile bwm
"""

import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def read_json(path):
    if path.startswith("s3://"):
        import fsspec
        with fsspec.open(path, "r") as fh:
            return json.load(fh)
    with open(path) as fh:
        return json.load(fh)


def main(root):
    root = root.rstrip("/")
    idx = read_json(f"{root}/SPLITS.json")
    units = pd.read_parquet(f"{root}/units_index.parquet")
    regions = pd.read_csv(f"{root}/regions.csv", index_col="beryl")
    key = units["eid"].astype(str) + "/" + units["unit_index"].astype(str)
    tgt = units["is_target"].to_numpy()
    beryl = units["beryl"].astype(str).to_numpy()
    cosmos = units["cosmos"].astype(str).to_numpy()
    xyz = units[["x_um", "y_um", "z_um"]].to_numpy(float)
    ftype = units["func_type"].to_numpy()
    failures = []

    def check(cond, msg):
        if not cond:
            failures.append(msg)

    kfold_test = []
    for e in idx["splits"]:
        m = pd.read_parquet(f"{root}/{e['path']}")
        sid = e["id"]
        check(len(m) == len(units), f"{sid}: {len(m)} rows, expected {len(units)}")
        check(((m["eid"].astype(str) + "/" + m["unit_index"].astype(str)).to_numpy() == key.to_numpy()).all(),
              f"{sid}: unit order differs from units_index")
        role = m["role"].astype(str).to_numpy()
        check(set(role) <= {"train", "val", "test", "drop"}, f"{sid}: unknown role")
        check(not (np.isin(role, ["val", "test"]) & ~tgt).any(), f"{sid}: non-target unit in val/test")
        for r in ["train", "val", "test", "drop"]:
            check(int((role == r).sum()) == e["counts"][r]["units"], f"{sid}: {r} count differs from SPLITS.json")
        held = np.isin(role, ["val", "test"])
        check(np.isnan(m["nn_train_um"].to_numpy()[~held]).all(), f"{sid}: nn_train_um set on non-held units")

        p = e["params"]
        if e["regime"] in ("region_kfold", "region_kfold_breadth"):
            r = np.isin(beryl, p["test_regions"] if "test_regions" in p else
                        regions.index[(regions.kfold_role == "test") & (regions.kfold_fold == p["fold"])])
            check(not (r & np.isin(role, ["train", "val"])).any(), f"{sid}: test-region unit in train/val")
            check(((role == "test") == (r & tgt)).all(), f"{sid}: test set is not exactly the test-region targets")
            v = np.isin(beryl, regions.index[regions.kfold_role == "val"])
            check(((role == "val") == (v & tgt)).all(), f"{sid}: val set is not exactly the val-region targets")
            if e["regime"] == "region_kfold":
                kfold_test.append(np.where(role == "test")[0])
            else:
                check(not (np.isin(beryl, p["dropped_regions"]) & (role != "drop")).any(),
                      f"{sid}: unit of a dropped training region not dropped")
        if e["regime"] == "leave_cosmos_out":
            d = cosmos == p["division"]
            check(((role == "test") == (d & tgt)).all() and not (d & (role != "test") & (role != "drop")).any(),
                  f"{sid}: division not cleanly held out")
        if e["regime"] == "distance_ladder" and "anchors" in p and "radius_um" in p:
            a = np.isin(beryl, p["anchors"])
            dist = cKDTree(xyz[a & tgt]).query(np.nan_to_num(xyz, nan=1e9), k=1)[0]
            check(dist[role == "train"].min() > p["radius_um"], f"{sid}: train unit inside the buffer")
            check(((role == "test") == (a & tgt)).all(), f"{sid}: test set is not exactly the anchor targets")
            removed = (a & tgt).sum() + (~a & tgt & (dist <= p["radius_um"])).sum()
            check(100 * removed / tgt.sum() <= 25.0, f"{sid}: buffer removes more than 25% of targets")
        if e["regime"] == "distance_ladder" and "matched_radius_um" in p:
            a = np.isin(beryl, p["anchors"])
            dist = cKDTree(xyz[a & tgt]).query(np.nan_to_num(xyz, nan=1e9), k=1)[0]
            extra = (role == "drop") & ~a & (dist > p["control_min_um"])
            twin = next(x for x in idx["splits"] if x["id"] == f"distance_ladder/{p['group']}_r{p['matched_radius_um']}")
            tm = pd.read_parquet(f"{root}/{twin['path']}")["role"].astype(str).to_numpy()
            buf = (tm == "drop") & ~a & (dist <= p["matched_radius_um"]) & (role == "train")
            check(extra.sum() - ((tm == "drop") & ~a & (dist > p["control_min_um"])).sum() == buf.sum(),
                  f"{sid}: control removal count does not match its buffer")
            check(((role == "test") == (a & tgt)).all(), f"{sid}: control test set differs from anchors")
        if e["regime"] == "distance_ladder" and "held_sessions" in p:
            eid = units["eid"].astype(str).to_numpy()
            for anchor, sess in p["held_sessions"].items():
                hm = (beryl == anchor) & np.isin(eid, sess)
                check(not (hm & (role == "train")).any(), f"{sid}: {anchor} unit in a held session is in train")
                check(((beryl == anchor) & ~np.isin(eid, sess) & (role != "train")).sum() == 0,
                      f"{sid}: {anchor} unit outside held sessions is not in train")
        if e["regime"] in ("random", "functional"):
            held = list(p["test_regions"]) if e["regime"] == "random" else list(p["ood_regions"]) + list(p["id_regions"])
            r = np.isin(beryl, held)
            v = np.isin(beryl, p["val_regions"])
            check(not (r & np.isin(role, ["train", "val"])).any(), f"{sid}: held-out region unit in train/val")
            check(((role == "test") == (r & tgt)).all(), f"{sid}: test set is not exactly the held-out-region targets")
            check(((role == "val") == (v & tgt)).all(), f"{sid}: val set is not exactly the val-region targets")
            check(not ((role == "drop") & ~r & ~v).any(), f"{sid}: unit dropped outside held-out/val regions")
            check(not (set(held) & set(regions.index[regions.kfold_role != "test"])),
                  f"{sid}: held-out region not in the eligible test pool")
        if e["regime"] == "random":
            share = (role == "test").sum() / tgt.sum()
            check(abs(share - p["share_goal"]) <= p["share_band"], f"{sid}: test share {share:.3f} outside band")
        if e["regime"] == "functional":
            grp = m["test_group"].astype(str).to_numpy()
            check(not (set(p["ood_regions"]) & set(p["id_regions"])), f"{sid}: OOD and ID regions overlap")
            check(((grp == "ood") == (np.isin(beryl, p["ood_regions"]) & tgt)).all(), f"{sid}: ood group mislabeled")
            check(((grp == "id") == (np.isin(beryl, p["id_regions"]) & tgt)).all(), f"{sid}: id group mislabeled")
            pm = e.get("test_nn_profile_median", {})
            check(pm.get("ood", 0) >= 1.2 * pm.get("id", np.inf), f"{sid}: OOD regions not farther than ID in profile space")
            prof = m["nn_train_profile"].to_numpy()
            check(np.isnan(prof[~np.isin(role, ["val", "test"])]).all(), f"{sid}: nn_train_profile set on non-held units")

    if kfold_test:
        allt = np.concatenate(kfold_test)
        check(len(allt) == len(np.unique(allt)), "region_kfold: a unit is tested in two folds")
        elig = np.isin(beryl, regions.index[regions.kfold_role == "test"]) & tgt
        check(set(allt) == set(np.where(elig)[0]), "region_kfold: folds do not cover every eligible test-region target")

    print(f"{len(idx['splits'])} manifests, {len(units):,} units, {int(tgt.sum()):,} targets")
    if failures:
        print(f"{len(failures)} FAILED:")
        for f in failures:
            print("  " + f)
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    import argparse
    import os
    p = argparse.ArgumentParser()
    p.add_argument("root", nargs="?", default="splits/v1")
    p.add_argument("--profile", help="AWS profile for s3:// roots")
    a = p.parse_args()
    if a.profile:
        os.environ["AWS_PROFILE"] = a.profile
    main(a.root)
