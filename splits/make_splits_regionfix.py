"""Rebuild the random and functional regimes of splits/v1 so they hold out whole Beryl regions.

Every other regime in splits/v1 is left byte-for-byte unchanged. This script writes only:
  random/seed{0-4}.parquet, functional/fold*.parquet, functional_regions.csv, region_profiles.parquet
into --out (a staging folder), plus regionfix.json with the new SPLITS.json entries and checks.

Random (region level): per seed, shuffle the 116 eligible test regions and add whole regions until the held-out
test targets land within 15% +- 0.5% of all targets. 15% matches the v1 random test share, so v1 -> v2 changes
only *what* is held out (whole regions vs scattered neurons), not how much. The 12 validation regions are the same
as in every other regime.

Functional (region level): a region's profile is the mean functional-feature vector (the 19-PC space used for
func_type) of its featurized target units. The 116 test-region profiles are clustered with Ward linkage; the cut
is the cluster count with the largest merge-height gap among 6-12 clusters. A cluster becomes an OOD fold if
(a) its quiz neurons' regions sit >= 1.2x farther from the nearest training-region profile than the matched ID
control's (medians weighted by target units, since scores are averaged per neuron; same 1.2 threshold as v1) and (b) it holds between 1,000 target units and 15% of all targets (the random split's share), so OOD + ID
stays near 30% of targets and training is not gutted. Each fold also holds out an ID control: random
test-pool regions outside every passing OOD cluster (chosen in a first pass, then ratios recomputed), matched to the OOD target count (+-10%), scored by the same model.

Usage:
  python make_splits_regionfix.py --features features/unit_features.parquet \
      --folds census_out_v2/folds_preview.csv --v1 splits/v1 --out splits/_regionfix_staging
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree

import make_splits as M

RANDOM_SHARE, RANDOM_BAND, RANDOM_SEEDS = 0.15, 0.005, (0, 1, 2, 3, 4)
PROFILE_MIN_UNITS = 20
K_RANGE = range(6, 13)
FUNC_MIN_RATIO = 1.2
FUNC_MIN_TARGETS = 1000
FUNC_MAX_SHARE = 0.15
ID_MATCH_TOL = 0.10


def held_roles(b, test_regions, val_regions):
    role = np.full(len(b.u), "train", dtype=object)
    r = np.isin(b.beryl, list(test_regions))
    role[r & b.tgt] = "test"
    role[r & ~b.tgt] = "drop"
    return M.apply_val_regions(role, b.beryl, b.tgt, val_regions).astype(str), r


def build_random(b, pool, n_tgt, val_regions):
    lo, hi = (RANDOM_SHARE - RANDOM_BAND) * b.n_targets, (RANDOM_SHARE + RANDOM_BAND) * b.n_targets
    for seed in RANDOM_SEEDS:
        rng = np.random.default_rng([M.SEED, 11, seed])
        picked, s = [], 0
        for r in rng.permutation(sorted(pool)):
            if s + n_tgt[r] <= hi:
                picked.append(r)
                s += n_tgt[r]
            if s >= lo:
                break
        role, rmask = held_roles(b, picked, val_regions)
        share = s / b.n_targets
        b.write("random", f"seed{seed}", role, np.where(rmask, b.beryl, "val"),
                f"Random whole regions: {len(picked)} of the {len(pool)} eligible test regions drawn until held-out "
                f"test targets reach {RANDOM_SHARE:.0%} of targets; 12 validation regions held out.",
                {"seed": seed, "test_regions": sorted(picked), "val_regions": sorted(val_regions),
                 "target_share": round(share, 4), "share_goal": RANDOM_SHARE, "share_band": RANDOM_BAND},
                {"test_regions_absent_from_train_and_val": b.held_regions_clean(role, picked),
                 "val_regions_absent_from_train": b.held_regions_clean(np.where(role == "val", "drop", role), val_regions),
                 "share_in_band": bool(lo <= s <= hi)})


def region_profiles(b):
    fit = b.tgt & b.u["has_features"].to_numpy()
    g = pd.DataFrame(b.z[fit].astype(np.float64)).groupby(b.beryl[fit])
    prof, n = g.mean(), g.size()
    return prof[n >= PROFILE_MIN_UNITS], n


def choose_k(link):
    h = link[::-1, 2]
    gaps = {k: h[k - 2] - h[k - 1] for k in K_RANGE}
    return max(gaps, key=gaps.get), {int(k): round(float(v), 3) for k, v in gaps.items()}


def id_control(pool, need, n_tgt, rng):
    out, s = [], 0
    for r in rng.permutation(sorted(pool)):
        if s + n_tgt[r] <= need * (1 + ID_MATCH_TOL):
            out.append(r)
            s += n_tgt[r]
        if s >= need * (1 - ID_MATCH_TOL):
            break
    return out


def build_functional(b, pool, n_tgt, val_regions, regions_out):
    prof, n_feat = region_profiles(b)
    pool = sorted(pool)
    link = linkage(prof.loc[pool].to_numpy(), "ward")
    k, gaps = choose_k(link)
    cl = pd.Series(fcluster(link, k, "maxclust"), index=pool)

    def evaluate(c, id_pool):
        ood = list(cl.index[cl == c])
        need = int(n_tgt[ood].sum())
        rng = np.random.default_rng([M.SEED, 12, int(c)])
        idr = id_control(set(id_pool) - set(ood), need, n_tgt, rng)
        train_reg = [r for r in prof.index if r not in set(ood) | set(idr) | set(val_regions)]
        tree = cKDTree(prof.loc[train_reg].to_numpy())
        d_ood, d_id = tree.query(prof.loc[ood].to_numpy())[0], tree.query(prof.loc[idr].to_numpy())[0]
        w_ood = np.repeat(d_ood, n_tgt[ood].to_numpy())
        w_id = np.repeat(d_id, n_tgt[idr].to_numpy())
        ratio = float(np.median(w_ood) / np.median(w_id))
        size_ok = FUNC_MIN_TARGETS <= need <= FUNC_MAX_SHARE * b.n_targets
        return {"cluster": int(c), "ood_regions": sorted(ood), "id_regions": sorted(idr),
                "ood_targets": need, "id_targets": int(n_tgt[idr].sum()),
                "profile_dist_median": {"ood": round(float(np.median(w_ood)), 3),
                                        "id": round(float(np.median(w_id)), 3)},
                "ratio": round(ratio, 3), "size_ok": bool(size_ok),
                "passes": bool(ratio >= FUNC_MIN_RATIO and size_ok)}

    first = [evaluate(c, pool) for c in sorted(cl.unique())]
    atypical = {r for cand in first if cand["passes"] for r in cand["ood_regions"]}
    id_pool = [r for r in pool if r not in atypical]
    candidates = [evaluate(c["cluster"], id_pool) if c["passes"] else c for c in first]

    letters, fold_of, id_of = iter("ABCDEFGHIJ"), {}, {}
    for cand in candidates:
        if not cand["passes"]:
            cand["fold"] = None
            continue
        name = next(letters)
        cand["fold"] = name
        ood, idr = cand["ood_regions"], cand["id_regions"]
        for r in ood:
            fold_of[r] = name
        for r in idr:
            id_of.setdefault(r, []).append(name)
        role, rmask = held_roles(b, ood + idr, val_regions)
        grp = np.where(np.isin(b.beryl, ood), "ood", np.where(np.isin(b.beryl, idr), "id", "val"))
        train_reg = [r for r in prof.index if r not in set(ood) | set(idr) | set(val_regions)]
        tree = cKDTree(prof.loc[train_reg].to_numpy())
        entry = b.write("functional", f"fold{name}", role, grp,
                        f"Functional fold {name}: {len(ood)} regions of profile cluster {cand['cluster']} held out (OOD) "
                        f"plus {len(idr)} random target-matched regions (ID control); 12 validation regions held out.",
                        {"k": k, "cluster": cand["cluster"], "ood_regions": ood, "id_regions": idr,
                         "val_regions": sorted(val_regions), "profile_ratio": cand["ratio"],
                         "profile_dist_median": cand["profile_dist_median"]},
                        {"held_regions_absent_from_train_and_val": b.held_regions_clean(role, ood + idr),
                         "ood_id_disjoint": not (set(ood) & set(idr)),
                         f"profile_ratio_ge_{FUNC_MIN_RATIO}": cand["ratio"] >= FUNC_MIN_RATIO,
                         "id_target_matched": abs(cand["id_targets"] - cand["ood_targets"]) <= ID_MATCH_TOL * cand["ood_targets"]},
                        feat_dist=True)
        path = b.out / entry["path"]
        m = pd.read_parquet(path)
        held = m["role"].isin(["val", "test"]).to_numpy()
        held_reg = pd.Series(b.beryl[held]).unique()
        dmap = {}
        for r in held_reg:
            dmap[r] = float(tree.query(prof.loc[r].to_numpy())[0]) if r in prof.index else np.nan
        col = np.full(len(m), np.nan, np.float32)
        col[held] = [dmap[r] for r in b.beryl[held]]
        m["nn_train_profile"] = col
        m.to_parquet(path, index=False, compression="zstd")
        test = (m["role"] == "test").to_numpy()
        g = m["test_group"].astype(str).to_numpy()
        entry["test_nn_profile_median"] = {kk: M._r(np.nanmedian(col[test & (g == kk)]), 3) for kk in ("ood", "id")}
        entry["test_nn_um_by_group"] = {kk: M._r(np.nanmedian(m["nn_train_um"].to_numpy()[test & (g == kk)]))
                                        for kk in ("ood", "id")}

    reg = pd.DataFrame({"cosmos": b.u[b.u["in_brain"]].groupby("beryl")["cosmos"].agg(lambda s: s.mode().iloc[0])})
    reg = reg.loc[[r for r in pool]]
    reg["n_target_units"] = n_tgt[pool].to_numpy()
    reg["n_featurized_targets"] = n_feat.reindex(pool).fillna(0).astype(int).to_numpy()
    reg["profile_cluster"] = cl.reindex(pool).to_numpy()
    reg["ood_fold"] = [fold_of.get(r, "") for r in pool]
    reg["id_control_in_folds"] = [";".join(id_of.get(r, [])) for r in pool]
    reg.index.name = "beryl"
    reg.sort_values(["profile_cluster", "cosmos"]).to_csv(regions_out / "functional_regions.csv")
    p = prof.copy()
    p.columns = [f"pc{i:02d}" for i in range(p.shape[1])]
    p.insert(0, "n_featurized_targets", n_feat.reindex(p.index).astype(int))
    p.index.name = "beryl"
    p.reset_index().to_parquet(regions_out / "region_profiles.parquet", index=False)
    return {"profile_space": "mean of featurized target units' 19-PC functional coordinates (same space as func_type)",
            "profile_min_units": PROFILE_MIN_UNITS, "linkage": "ward", "k": k, "k_gaps": gaps,
            "id_pool": "test regions outside every passing OOD cluster", "min_ratio": FUNC_MIN_RATIO, "min_ood_targets": FUNC_MIN_TARGETS, "max_ood_share": FUNC_MAX_SHARE, "id_match_tol": ID_MATCH_TOL,
            "candidates": candidates}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--folds", required=True)
    p.add_argument("--v1", default="splits/v1")
    p.add_argument("--out", default="splits/_regionfix_staging")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(a.features).reset_index(drop=True)
    u = M.load_units(df)
    z, ftype, _ = M.functional_types(df, u)
    u["func_type"] = ftype
    order = np.lexsort((u["unit_index"].to_numpy(), u["eid"].to_numpy()))
    u, z = u.iloc[order].reset_index(drop=True), z[order]

    v1 = pd.read_parquet(Path(a.v1) / "units_index.parquet")
    same = all((v1[c].astype(str).to_numpy() == u[c].astype(str).to_numpy()).all()
               for c in ["eid", "unit_index", "beryl", "is_target", "func_type"])
    if not same:
        sys.exit("units do not reproduce splits/v1/units_index.parquet; refusing to mix manifests")

    folds = pd.read_csv(a.folds, index_col="beryl")
    val_regions = set(folds.index[folds.role == "val"])
    pool = set(folds.index[folds.role == "test"])
    n_tgt = folds["n_target_units"]

    b = M.Builder(u, z, out)
    build_random(b, pool, n_tgt, val_regions)
    finfo = build_functional(b, pool, n_tgt, val_regions, out)
    (out / "regionfix.json").write_text(json.dumps(
        {"generator": "make_splits_regionfix.py", "generator_sha256": M.sha256(__file__),
         "features_sha256": M.sha256(a.features), "folds_sha256": M.sha256(a.folds),
         "random": {"share": RANDOM_SHARE, "band": RANDOM_BAND, "seeds": list(RANDOM_SEEDS)},
         "functional_regions": finfo, "splits": b.index}, indent=1, default=str))
    print(f"\n{len(b.index)} manifests written to {out}")


if __name__ == "__main__":
    main()
