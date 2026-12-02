"""Build the split manifests for the IBL BWM spiking foundation model.

Every manifest lists every unit once with its role for one training run:
  train  model input and training target (train time blocks)
  val    held out; scored for early stopping and hyperparameters (val time blocks)
  test   held out; scored at evaluation (test time blocks)
  drop   absent from this run entirely, as input and as target

Writes under --out:
  units_index.parquet                 one row per unit: ids, region, mirrored CCF position (um), QC flags, functional type
  regions.csv                         one row per Beryl region: counts, eligibility, k-fold role, ladder group
  <regime>/<name>.parquet             one manifest per training run
  SPLITS.json                         index of every manifest with counts, checks and provenance
  time_blocks.json                    interleaved time-block rule shared by all manifests

Usage:
  python make_splits.py --features features/unit_features.parquet \
      --folds census_out_v2/folds_preview.csv --out splits/v1

Test-region eligibility (set in split_census.py, frozen in folds_preview.csv): IBL's region rule
(>= 5 target units in >= 2 sessions), plus >= 2 mice and >= 100 target units in total.
"""

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.spatial import cKDTree

VERSION = "v1"
SEED = 0
ROLES = ["train", "val", "test", "drop"]
OUT_OF_BRAIN = ["root", "void", "nan", "None"]
TARGET_FR_HZ = 1.0
MIN_CALIB_SPIKES = 50
RANDOM_TEST, RANDOM_VAL, RANDOM_SEEDS = 0.15, 0.05, (0, 1, 2)
BREADTH_PCT = (25, 50, 75)
LADDER_CAP_PCT = 25.0
CONTROL_MIN_UM = 2000.0
LADDER = [
    ("core_PO", ["PO"], [250, 500, 1000]),
    ("core_CA1", ["CA1"], [250, 500, 1000]),
    ("core_SCm", ["SCm"], [250, 500, 1000]),
    ("core_CP", ["CP"], [250, 500, 1000]),
    ("periph_A", ["MV", "MOs", "PIR"], [250, 500, 1000]),
    ("periph_B", ["IP", "MOp", "LHA"], [250, 500, 1000]),
    ("periph_C", ["SIM", "LSr", "VISa"], [250, 500, 1000]),
    ("periph_D", ["IRN", "EPd"], [250, 500, 1000]),
    ("far_IRN", ["IRN"], [2000]),
    ("far_PIR", ["PIR"], [2000]),
    ("far_VISa", ["VISa"], [2000]),
]
FUNC_K = 8
FUNC_VAR = 0.95
FUNC_ID_TEST, FUNC_VAL = 0.10, 0.05
FUNC_MIN_RATIO = 1.20
TIME_BLOCKS = {
    "block_s": 300.0,
    "edge_s": 10.0,
    "pattern": ["train", "test", "train", "val", "test"],
    "t0": "first spike time in the session file",
    "t1": "last spike time in the session file",
    "rule": "block i covers [t0 + i*block_s, t0 + (i+1)*block_s); its role is pattern[i % 5]; "
            "edge_s is trimmed from both ends of every block; the last block is cut at t1",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_units(df):
    need = ["eid", "unit_index", "unit_uuid", "pid", "subject", "beryl", "cosmos",
            "label", "firing_rate", "x", "y", "z", "n_spikes_calib"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        sys.exit(f"features table is missing columns {missing}")
    u = pd.DataFrame({c: df[c].astype(str).to_numpy()
                      for c in ["eid", "unit_uuid", "pid", "subject", "beryl", "cosmos"]})
    u["unit_index"] = df["unit_index"].astype(np.int32).to_numpy()
    xyz = df[["x", "y", "z"]].to_numpy(float)
    finite = np.isfinite(xyz).all(1)
    if np.nanmax(np.abs(xyz[finite])) < 0.1:
        xyz = xyz * 1e6
    xyz[:, 0] = np.abs(xyz[:, 0])
    u["x_um"], u["y_um"], u["z_um"] = xyz.astype(np.float32).T
    u["is_good"] = df["label"].astype(float).to_numpy() >= 1.0
    u["firing_rate_hz"] = df["firing_rate"].astype(np.float32).to_numpy()
    u["in_brain"] = ~u["beryl"].isin(OUT_OF_BRAIN) & ~u["cosmos"].isin(OUT_OF_BRAIN)
    u["is_target"] = u["is_good"] & (u["firing_rate_hz"] > TARGET_FR_HZ) & finite & u["in_brain"]
    u["has_features"] = df["n_spikes_calib"].to_numpy() >= MIN_CALIB_SPIKES
    return u


def functional_matrix(df):
    fr = df["fr_calib_hz"].to_numpy(float)
    blocks = [np.log10(fr + 0.1)[:, None],
              np.sqrt(df[[f"isi_h{i:02d}" for i in range(20)]].to_numpy(float)),
              np.c_[np.log10(df["isi_cv"].clip(0.05, 20)), df["isi_lv"].clip(0, 3),
                    np.sqrt(df["frac_isi_lt2ms"]), np.sqrt(df["frac_isi_lt10ms"])],
              np.log10(df[[f"acg_{i:02d}" for i in range(10)]].to_numpy(float) + 0.05)]
    for ev in ("stim", "move", "fb"):
        p = df[[f"peth_{ev}_{i:02d}" for i in range(14)]].to_numpy(float)
        blocks.append(np.log((p + 0.5) / (fr[:, None] + 0.5)))
    return np.concatenate(blocks, 1)


def sqd(a, b):
    return (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T


def kmeans(x, k, seed, iters=40, chunk=20000):
    r = np.random.default_rng(seed)
    centers = [x[r.integers(len(x))]]
    sub = x[r.choice(len(x), min(20000, len(x)), replace=False)]
    for _ in range(k - 1):
        dm = sqd(sub, np.array(centers)).min(1).clip(0)
        centers.append(sub[r.choice(len(sub), p=dm / dm.sum())])
    c = np.array(centers)
    for _ in range(iters):
        a = np.concatenate([sqd(x[i:i + chunk], c).argmin(1) for i in range(0, len(x), chunk)])
        c = np.array([x[a == j].mean(0) if (a == j).any() else c[j] for j in range(k)])
    return a, c


def functional_types(df, u):
    """Return Z for every featurized unit, the type of every unit (-1 without features), and centers."""
    fit = (u["is_target"] & u["has_features"]).to_numpy()
    feat = u["has_features"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        x_all = functional_matrix(df)
    x = x_all[fit]
    med = np.nanmedian(x, 0)
    x = np.where(np.isnan(x), med, x)
    mu, sd = x.mean(0), x.std(0)
    x = (x - mu) / sd
    xm = x.mean(0)
    uu, s, vt = np.linalg.svd(x - xm, full_matrices=False)
    ev = s ** 2 / (s ** 2).sum()
    k = int(np.searchsorted(np.cumsum(ev), FUNC_VAR) + 1)
    z_fit = (uu[:, :k] * s[:k]).astype(np.float32).astype(np.float64)
    labels, centers = kmeans(z_fit, FUNC_K, SEED)

    xo = x_all[feat & ~fit]
    xo = (np.where(np.isnan(xo), med, xo) - mu) / sd
    z_other = (xo - xm) @ vt[:k].T
    z = np.full((len(u), k), np.nan, np.float32)
    z[fit] = z_fit
    z[feat & ~fit] = z_other
    ftype = np.full(len(u), -1, np.int16)
    ftype[fit] = labels
    ftype[feat & ~fit] = np.argmin(sqd(z_other, centers), 1)
    info = {"n_fit_units": int(fit.sum()), "n_features": int(x_all.shape[1]), "n_pcs": k,
            "variance_kept": round(float(np.cumsum(ev)[k - 1]), 4), "k": FUNC_K,
            "type_sizes_fit": np.bincount(labels, minlength=FUNC_K).tolist()}
    return z, ftype, info


def nn_dist(points_train, points_query):
    if len(points_query) == 0 or len(points_train) == 0:
        return np.full(len(points_query), np.nan)
    return cKDTree(points_train).query(points_query, k=1)[0]


class Builder:
    def __init__(self, u, z, out):
        self.u, self.z, self.out = u, z, out
        self.xyz = u[["x_um", "y_um", "z_um"]].to_numpy(float)
        self.tgt = u["is_target"].to_numpy()
        self.beryl = u["beryl"].to_numpy()
        self.n_targets = int(self.tgt.sum())
        self.index = []

    def write(self, regime, name, role, group, description, params, checks, feat_dist=False):
        u = self.u
        assert len(role) == len(u)
        assert np.isin(role, ROLES).all()
        bad = np.isin(role, ["val", "test"]) & ~self.tgt
        checks["val_test_only_targets"] = bool(not bad.any())
        train_t = (role == "train") & self.tgt
        nn = np.full(len(u), np.nan, np.float32)
        held = np.isin(role, ["val", "test"])
        nn[held] = nn_dist(self.xyz[train_t], self.xyz[held])
        cols = {"eid": pd.Categorical(u["eid"]), "unit_index": u["unit_index"].to_numpy(np.int32),
                "role": pd.Categorical(role, categories=ROLES),
                "test_group": pd.Categorical(np.where(held, group, "")),
                "nn_train_um": nn}
        if feat_dist:
            nf = np.full(len(u), np.nan, np.float32)
            tz = train_t & u["has_features"].to_numpy()
            hz = held & u["has_features"].to_numpy()
            nf[hz] = nn_dist(self.z[tz], self.z[hz])
            cols["nn_train_feat"] = nf
        m = pd.DataFrame(cols)
        rel = f"{regime}/{name}.parquet"
        path = self.out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        m.to_parquet(path, index=False, compression="zstd")

        counts = {r: {"units": int((role == r).sum()), "targets": int(((role == r) & self.tgt).sum())}
                  for r in ROLES}
        test = role == "test"
        entry = {"id": f"{regime}/{name}", "regime": regime, "path": rel, "description": description,
                 "params": params, "counts": counts,
                 "pct_targets_held_out": round(100 * (self.n_targets - counts["train"]["targets"]) / self.n_targets, 2),
                 "test_nn_um": {"median": _r(np.nanmedian(nn[test])), "p10": _r(np.nanpercentile(nn[test], 10)),
                                "p90": _r(np.nanpercentile(nn[test], 90))} if test.any() else None,
                 "checks": checks}
        if feat_dist:
            g = np.where(held, group, "")
            entry["test_nn_feat_median"] = {k: _r(np.nanmedian(nf[test & (g == k)]), 3)
                                            for k in ("ood", "id") if (test & (g == k)).any()}
        if not all(checks.values()):
            sys.exit(f"check failed for {entry['id']}: {checks}")
        self.index.append(entry)
        print(f"{entry['id']:<40} test {counts['test']['targets']:>6} val {counts['val']['targets']:>5} "
              f"drop {counts['drop']['units']:>7} held-out targets {entry['pct_targets_held_out']:>5}%", flush=True)
        return entry

    def held_regions_clean(self, role, regions):
        r = np.isin(self.beryl, list(regions))
        return bool(not (r & np.isin(role, ["train", "val"])).any())


def _r(v, nd=1):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def apply_val_regions(role, beryl, tgt, val_regions):
    v = np.isin(beryl, list(val_regions)) & (role == "train")
    role[v & tgt] = "val"
    role[v & ~tgt] = "drop"
    return role


def build_random(b):
    u = b.u
    for seed in RANDOM_SEEDS:
        rng = np.random.default_rng([SEED, 1, seed])
        role = np.full(len(u), "train", dtype=object)
        idx = np.where(b.tgt)[0]
        grp = (u["eid"].to_numpy()[idx] + "|" + b.beryl[idx])
        order = rng.permutation(len(idx))
        idx, grp = idx[order], grp[order]
        df = pd.DataFrame({"i": idx, "g": grp})
        df["rank"] = df.groupby("g").cumcount()
        n = df.groupby("g")["i"].transform("size").to_numpy()
        ug = {g: rng.random(2) for g in np.unique(grp)}
        uu = np.array([ug[g] for g in df["g"]])
        n_test = np.floor(RANDOM_TEST * n + uu[:, 0])
        n_val = np.floor(RANDOM_VAL * n + uu[:, 1])
        rk, ii = df["rank"].to_numpy(), df["i"].to_numpy()
        role[ii[rk < n_test]] = "test"
        role[ii[(rk >= n_test) & (rk < n_test + n_val)]] = "val"
        role = role.astype(str)
        b.write("random", f"seed{seed}", role, "random",
                "Random 15% test / 5% val of target units within every session x Beryl region; in-distribution ceiling.",
                {"seed": seed, "test_frac": RANDOM_TEST, "val_frac": RANDOM_VAL, "stratify": "eid x beryl"},
                {})


def build_kfold(b, folds):
    val_regions = set(folds.index[folds.role == "val"])
    for f in sorted(folds.loc[folds.role == "test", "fold"].unique()):
        test_regions = set(folds.index[(folds.role == "test") & (folds.fold == f)])
        role = np.full(len(b.u), "train", dtype=object)
        r = np.isin(b.beryl, list(test_regions))
        role[r & b.tgt] = "test"
        role[r & ~b.tgt] = "drop"
        role = apply_val_regions(role, b.beryl, b.tgt, val_regions).astype(str)
        b.write("region_kfold", f"fold{int(f)}", role, np.where(r, b.beryl, "val"),
                f"Region k-fold {int(f)}: all units of {len(test_regions)} Beryl regions held out; "
                f"{len(val_regions)} validation regions held out.",
                {"fold": int(f), "test_regions": sorted(test_regions), "val_regions": sorted(val_regions)},
                {"test_regions_absent_from_train_and_val": b.held_regions_clean(role, test_regions),
                 "val_regions_absent_from_train": b.held_regions_clean(
                     np.where(role == "val", "drop", role), val_regions)})


def build_breadth(b, folds):
    val_regions = set(folds.index[folds.role == "val"])
    region_cosmos = b.u[b.u["in_brain"]].groupby("beryl")["cosmos"].agg(lambda s: s.mode().iloc[0])
    for f in sorted(folds.loc[folds.role == "test", "fold"].unique()):
        test_regions = set(folds.index[(folds.role == "test") & (folds.fold == f)])
        train_regions = region_cosmos.drop(list((test_regions | val_regions) & set(region_cosmos.index)))
        rng = np.random.default_rng([SEED, 2, int(f)])
        order = {cz: list(rng.permutation(sorted(g.index))) for cz, g in train_regions.groupby(train_regions)}
        for pct in BREADTH_PCT:
            keep = set()
            for cz, names in order.items():
                keep |= set(names[:int(np.ceil(pct / 100 * len(names)))])
            dropped = set(train_regions.index) - keep
            role = np.full(len(b.u), "train", dtype=object)
            r = np.isin(b.beryl, list(test_regions))
            role[r & b.tgt] = "test"
            role[r & ~b.tgt] = "drop"
            role[np.isin(b.beryl, list(dropped))] = "drop"
            role = apply_val_regions(role, b.beryl, b.tgt, val_regions).astype(str)
            b.write("region_kfold_breadth", f"fold{int(f)}_keep{pct}", role, np.where(r, b.beryl, "val"),
                    f"Region k-fold {int(f)} with training restricted to {pct}% of training regions "
                    f"(nested, Cosmos-stratified); test and validation sets identical to region_kfold/fold{int(f)}.",
                    {"fold": int(f), "keep_pct": pct, "n_train_regions_kept": len(keep),
                     "n_train_regions_total": len(train_regions), "dropped_regions": sorted(dropped)},
                    {"test_regions_absent_from_train_and_val": b.held_regions_clean(role, test_regions),
                     "dropped_regions_absent": b.held_regions_clean(role, dropped)})


def build_cosmos(b, folds):
    val_regions = set(folds.index[folds.role == "val"])
    cosmos = b.u["cosmos"].to_numpy()
    for div in sorted(set(b.u.loc[b.u["in_brain"], "cosmos"])):
        r = cosmos == div
        role = np.full(len(b.u), "train", dtype=object)
        role[r & b.tgt] = "test"
        role[r & ~b.tgt] = "drop"
        role = apply_val_regions(role, b.beryl, b.tgt, val_regions).astype(str)
        b.write("leave_cosmos_out", div, role, np.where(r, div, "val"),
                f"Stress test: every unit in Cosmos division {div} held out.",
                {"division": div, "val_regions": sorted(val_regions - set(b.beryl[r]))},
                {"division_absent_from_train_and_val": bool(not (r & np.isin(role, ["train", "val"])).any())})


def build_ladder(b, folds):
    val_regions = set(folds.index[folds.role == "val"])
    eids = b.u["eid"].to_numpy()
    anchors_all = sorted({a for _, anchors, _ in LADDER for a in anchors})

    rng = np.random.default_rng([SEED, 3])
    role = np.full(len(b.u), "train", dtype=object)
    held_sessions = {}
    for a in anchors_all:
        m = (b.beryl == a)
        sess = np.unique(eids[m & b.tgt])
        held = rng.permutation(sess)[:max(1, len(sess) // 2)]
        held_sessions[a] = sorted(held.tolist())
        hm = m & np.isin(eids, held)
        role[hm & b.tgt] = "test"
        role[hm & ~b.tgt] = "drop"
    role = apply_val_regions(role, b.beryl, b.tgt, val_regions).astype(str)
    clean = all(not ((b.beryl == a) & np.isin(eids, s) & (role == "train")).any() for a, s in held_sessions.items())
    b.write("distance_ladder", "L0_intra", role, b.beryl,
            "L0 intra-region: each of the 15 anchors held out in half of its sessions, kept in the rest.",
            {"anchors": anchors_all, "held_sessions": held_sessions},
            {"held_session_regions_absent_from_train": clean})

    for name, anchors, radii in LADDER:
        a_mask = np.isin(b.beryl, anchors)
        d = cKDTree(b.xyz[a_mask & b.tgt]).query(np.nan_to_num(b.xyz, nan=1e9), k=1)[0]
        base = np.full(len(b.u), "train", dtype=object)
        base[a_mask & b.tgt] = "test"
        base[a_mask & ~b.tgt] = "drop"
        base = apply_val_regions(base, b.beryl, b.tgt, val_regions)
        group = np.where(a_mask, b.beryl, "val")
        for r in radii:
            role = base.copy()
            buf = ~a_mask & (d <= r)
            role[buf] = "drop"
            role = role.astype(str)
            removed_t = int((buf & b.tgt).sum() + (a_mask & b.tgt).sum())
            pct = round(100 * removed_t / b.n_targets, 2)
            b.write("distance_ladder", f"{name}_r{r}", role, group,
                    f"{', '.join(anchors)} held out with every unit within {r} um of them removed from training.",
                    {"group": name, "anchors": anchors, "radius_um": r,
                     "pct_targets_removed_census_def": pct},
                    {"no_train_within_radius": bool(d[role == "train"].min() > r),
                     f"removed_le_{LADDER_CAP_PCT:g}pct": pct <= LADDER_CAP_PCT})
        r = max(radii)
        buf = ~a_mask & (d <= r) & (base == "train")
        pool = (base == "train") & (d > CONTROL_MIN_UM)
        role = base.copy()
        crng = np.random.default_rng([SEED, 4, LADDER.index((name, anchors, radii))])
        for is_t in (True, False):
            need = int((buf & (b.tgt == is_t)).sum())
            cand = np.where(pool & (b.tgt == is_t))[0]
            role[crng.choice(cand, need, replace=False)] = "drop"
        role = role.astype(str)
        b.write("distance_ladder", f"{name}_control_r{r}", role, group,
                f"Control for {name}_r{r}: same anchors held out; the same number of units removed at random from more than {CONTROL_MIN_UM:g} um away.",
                {"group": name, "anchors": anchors, "matched_radius_um": r, "control_min_um": CONTROL_MIN_UM},
                {"removal_matched": int(((role == "drop") & (base == "train")).sum()) == int(buf.sum()),
                 "removals_outside_control_min": bool((d[(role == "drop") & (base == "train")] > CONTROL_MIN_UM).all())})


def build_functional(b, ftype):
    u = b.u
    feat = u["has_features"].to_numpy()
    fit = b.tgt & feat
    labels, counts = np.unique(ftype[fit], return_counts=True)
    load, group_of = np.zeros(5), {}
    for i in np.argsort(-counts):
        g = int(load.argmin())
        group_of[int(labels[i])] = g
        load[g] += counts[i]
    groups = sorted(set(group_of.values()))

    def assign(types, rng):
        role = np.full(len(u), "train", dtype=object)
        ood = np.isin(ftype, types)
        role[ood & b.tgt] = "test"
        role[ood & ~b.tgt] = "drop"
        rest = np.where(fit & ~ood)[0]
        perm = rng.permutation(rest)
        n_id, n_val = int(FUNC_ID_TEST * len(rest)), int(FUNC_VAL * len(rest))
        role[perm[:n_id]] = "test"
        role[perm[n_id:n_id + n_val]] = "val"
        grp = np.where(ood, "ood", np.where(np.isin(np.arange(len(u)), perm[:n_id]), "id", "val"))
        return role.astype(str), grp

    results, letter = [], iter("ABCDEFGH")
    always_train = []
    for g in groups:
        types = sorted(t for t, gg in group_of.items() if gg == g)
        rng = np.random.default_rng([SEED, 5, g])
        role, grp = assign(types, rng)
        tz = (role == "train") & fit
        ood_t = (role == "test") & (grp == "ood")
        id_t = (role == "test") & (grp == "id")
        d_ood = np.median(nn_dist(b.z[tz], b.z[ood_t & feat]))
        d_id = np.median(nn_dist(b.z[tz], b.z[id_t]))
        ratio = d_ood / d_id
        results.append({"types": types, "ood_feat_median": round(float(d_ood), 3),
                        "id_feat_median": round(float(d_id), 3), "ratio": round(float(ratio), 3),
                        "passes": bool(ratio >= FUNC_MIN_RATIO)})
        if ratio < FUNC_MIN_RATIO:
            always_train += types
    for g, res in zip(groups, results):
        if not res["passes"]:
            res["fold"] = None
            continue
        types = res["types"]
        name = next(letter)
        res["fold"] = name
        rng = np.random.default_rng([SEED, 5, g])
        role, grp = assign(types, rng)
        b.write("functional", f"fold{name}", role, grp,
                f"Functional fold {name}: units of functional types {types} held out (OOD); "
                f"random {FUNC_ID_TEST:.0%} of other featurized targets as ID test, {FUNC_VAL:.0%} as val.",
                {"ood_types": types, "always_train_types": always_train, "k": FUNC_K,
                 "id_test_frac": FUNC_ID_TEST, "val_frac": FUNC_VAL},
                {"ood_types_absent_from_train": bool(not (np.isin(ftype, types) & (role == "train")).any()),
                 f"ood_id_ratio_ge_{FUNC_MIN_RATIO}": res["ratio"] >= FUNC_MIN_RATIO},
                feat_dist=True)
    return results


def regions_table(u, folds):
    g = u.groupby("beryl")
    t = u[u["is_target"]].groupby("beryl")
    reg = pd.DataFrame({"cosmos": g["cosmos"].agg(lambda s: s.mode().iloc[0]),
                        "n_units_all": g.size(),
                        "n_target_units": t.size(),
                        "n_sessions_with_targets": t["eid"].nunique(),
                        "n_mice_with_targets": t["subject"].nunique()})
    reg[["n_target_units", "n_sessions_with_targets", "n_mice_with_targets"]] = (
        reg[["n_target_units", "n_sessions_with_targets", "n_mice_with_targets"]].fillna(0).astype(int))
    reg["eligible_test_region"] = reg.index.isin(folds.index)
    reg["kfold_role"] = folds["role"].reindex(reg.index).fillna("train")
    reg["kfold_fold"] = folds["fold"].reindex(reg.index).where(reg["kfold_role"] == "test").astype("Int64")
    lad = {}
    for name, anchors, _ in LADDER:
        for a in anchors:
            lad.setdefault(a, []).append(name)
    reg["ladder_groups"] = [";".join(lad.get(r, [])) for r in reg.index]
    reg.index.name = "beryl"
    return reg.sort_values(["cosmos", "n_target_units"], ascending=[True, False])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True, help="features/unit_features.parquet (includes units-table columns)")
    p.add_argument("--folds", required=True, help="census_out/folds_preview.csv: frozen region k-fold assignment")
    p.add_argument("--out", default="splits/v1")
    p.add_argument("--data-manifest", help="ibl-bwm/v1/MANIFEST.json, hashed into provenance")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.features)
    df = df.reset_index(drop=True)
    u = load_units(df)
    z, ftype, finfo = functional_types(df, u)
    u["func_type"] = ftype

    order = np.lexsort((u["unit_index"].to_numpy(), u["eid"].to_numpy()))
    u, z, ftype = u.iloc[order].reset_index(drop=True), z[order], ftype[order]

    folds = pd.read_csv(args.folds, index_col="beryl")
    census_n = folds["n_target_units"]
    ours = u[u["is_target"]].groupby("beryl").size().reindex(census_n.index)
    if not (ours == census_n).all():
        sys.exit("target counts per region differ from the census; regenerate folds_preview.csv first")

    b = Builder(u, z, out)
    build_random(b)
    build_kfold(b, folds)
    build_breadth(b, folds)
    build_cosmos(b, folds)
    build_ladder(b, folds)
    func_results = build_functional(b, ftype)

    ui = u[["eid", "unit_index", "unit_uuid", "pid", "subject", "beryl", "cosmos", "x_um", "y_um", "z_um",
            "is_good", "firing_rate_hz", "in_brain", "is_target", "has_features", "func_type"]].copy()
    for c in ["eid", "pid", "subject", "beryl", "cosmos"]:
        ui[c] = ui[c].astype("category")
    ui.to_parquet(out / "units_index.parquet", index=False, compression="zstd")
    regions_table(u, folds).to_csv(out / "regions.csv")
    (out / "time_blocks.json").write_text(json.dumps(TIME_BLOCKS, indent=1))

    index = {
        "version": VERSION,
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "s3_prefix": "s3://foundation-modeling-spiking/ibl-bwm/v1/splits/v1/",
        "roles": {"train": "model input and training target, train time blocks",
                  "val": "held out; early stopping and hyperparameters, val time blocks",
                  "test": "held out; scored at evaluation, test time blocks",
                  "drop": "absent from the run, as input and as target"},
        "target_definition": f"IBL good (label == 1), firing rate > {TARGET_FR_HZ:g} Hz, Beryl and Cosmos not root/void, "
                             "CCF position present; probe alignment QC not applied (column absent from units table)",
        "coordinates": "CCF um with ML mirrored to one hemisphere (x_um = |x|)",
        "n_units": int(len(u)), "n_targets": int(u["is_target"].sum()), "n_sessions": int(u["eid"].nunique()),
        "functional_types": finfo, "functional_fold_checks": func_results,
        "time_blocks": TIME_BLOCKS,
        "provenance": {
            "generator": "make_splits.py", "generator_sha256": sha256(__file__),
            "features_sha256": sha256(args.features), "folds_sha256": sha256(args.folds),
            "data_manifest_sha256": sha256(args.data_manifest) if args.data_manifest else None,
            "seed": SEED, "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "splits": b.index,
    }
    (out / "SPLITS.json").write_text(json.dumps(index, indent=1, default=str))
    print(f"\n{len(b.index)} manifests written to {out.resolve()}")


if __name__ == "__main__":
    main()
