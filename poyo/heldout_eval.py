"""Evaluate a POYO + unit-encoder checkpoint on one split, scored on Sophie's exact test rows.

Two scores, both on TEST-block trials, at the 60 bins of predictions_test_trials (Sophie's file):

  1. In-region (reference): input = TRAIN units only. Per-session R^2 pooled over that session's
     test bins, then the median over sessions. Compare with Sophie's CNN 0.322 / ridge 0.268
     (this script recomputes her medians on the SAME sessions, from her file).
  2. Held-out regions (the main result): for every held-out group (test_group) with >= 5 units,
     input = THAT group's units only. Pearson r between predicted and true velocity over the
     session's test bins; median over groups. Also speed r = corr(|pred|, |true|).
     Compare with Sophie's held-out medians (velocity r: co-firing 0.10, position 0.01,
     upper bound 0.21; speed r: co-firing 0.32, position 0.07, upper bound 0.44).

The model's targets may be normalized; the script measures the scale from the data (its own
stitched target against Sophie's true velocity) and prints the match, which doubles as the
add_wheel check (correlation should be ~1.000).

Usage (from spike_fm/, same overrides as training plus three):
    python -m poyo.heldout_eval --config-name train_ibl \\
        +split=region_kfold/fold0 +session_times=splits/v1/session_times.csv \\
        unit_encoder.enabled=true +unit_encoder.population=true unit_encoder.waveforms=true \\
        dataset.normalize_std=1.349 "dataset.recording_ids=[$IDS]" \\
        +ckpt=outputs/<date>/<time>/checkpoints/epoch_030.pt \\
        +sophie_preds=<path>/predictions_test_trials.parquet \\
        +out_dir=results/heldout_fold0
Writes in_region_sessions.csv, heldout_groups.csv and summary.json to out_dir.
"""

import json
import logging
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate, to_absolute_path
from omegaconf import DictConfig
from tqdm import tqdm

from poyo.datasets.wrapper import PoyoDatasetWrapper
from poyo.unit_encoder import load_with_encoder
from poyo.utils import move_to_device
from torch_brain.batching import collate
from torch_brain.samplers import SequentialFixedWindowSampler

ROLE_TRAIN = 1
MIN_GROUP_UNITS = 5
BIN_CENTER = 0.01  # s: Sophie's bins start at bin_start_rel_move_s and are 20 ms wide


class KeepUnits:
    """Keep only the spikes of chosen unit positions (per recording), then tokenize."""

    def __init__(self, tokenize, keep):
        self.tokenize = tokenize
        self.keep = keep  # {recording_id: array of unit positions}

    def __call__(self, data):
        rid = str(data.session.id)
        mask = np.isin(np.asarray(data.spikes.unit_index), self.keep[rid])
        data.spikes = data.spikes.select_by_mask(mask)
        return self.tokenize(data)


def predict(model, ds_raw, keep, rids, window, batch_size, device):
    """Stitched (timestamps, prediction, target) per recording, over its test domain."""
    ds = PoyoDatasetWrapper(ds_raw, KeepUnits(model.tokenize, keep))
    intervals = ds.get_sampling_intervals("test")
    intervals = {r: intervals[r] for r in rids if r in intervals}
    if not intervals:
        return {}
    sampler = SequentialFixedWindowSampler(sampling_intervals=intervals, window_length=window,
                                           step=window / 2.0)
    loader = torch.utils.data.DataLoader(ds, sampler=sampler, batch_size=batch_size,
                                         collate_fn=collate, num_workers=0)
    acc = {}
    with torch.no_grad():
        for X, Y in loader:
            X, Y = move_to_device((X, Y), device)
            pred = model(**X, output_timestamps=Y["timestamps"])
            for i in range(len(pred)):
                m = Y["eval_mask"][i]
                rid = Y["session_id"][i]
                t = (Y["timestamps"][i][m] + Y["absolute_start"][i]).cpu().numpy()
                acc.setdefault(rid, []).append((t, pred[i][m].squeeze(-1).cpu().numpy(),
                                                Y["values"][i][m].squeeze(-1).cpu().numpy()))
    out = {}
    for rid, parts in acc.items():
        t = np.concatenate([p[0] for p in parts])
        p = np.concatenate([p[1] for p in parts])
        y = np.concatenate([p[2] for p in parts])
        # overlapping windows predict the same bins twice: average by timestamp
        key = np.round(t, 4)
        uniq, inv = np.unique(key, return_inverse=True)
        n = np.bincount(inv)
        out[rid] = (uniq, np.bincount(inv, p) / n, np.bincount(inv, y) / n)
    return out


def at_rows(stitched, t_query):
    """Interpolate stitched prediction and target at query times; NaN outside the covered range."""
    t, p, y = stitched
    inside = (t_query >= t[0]) & (t_query <= t[-1])
    pq = np.where(inside, np.interp(t_query, t, p), np.nan)
    yq = np.where(inside, np.interp(t_query, t, y), np.nan)
    return pq, yq


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def pearson(a, b):
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


@hydra.main(version_base="1.3", config_path="./configs")
def main(cfg: DictConfig):
    log = logging.getLogger(__name__)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(to_absolute_path(cfg.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    role_attr = "role__" + cfg.split.replace("/", "__")

    # data and model (same recordings as training, so the vocab matches the checkpoint)
    ds_raw = instantiate(cfg.dataset, root=cfg.data_root)
    ds_raw.transform = instantiate(cfg.eval_transform)
    model = load_with_encoder(cfg.model, to_absolute_path(cfg.ckpt), ds_raw,
                              hidden_dim=cfg.unit_encoder.hidden_dim,
                              anatomy=cfg.unit_encoder.get("anatomy", False))
    model = model.to(device).eval()
    window, bs = model.sequence_length, cfg.batch_size

    # Sophie's test rows
    path = to_absolute_path(cfg.sophie_preds)
    rows = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    rows["eid"] = rows["eid"].astype(str)
    rows["t"] = rows["first_movement_time_s"] + rows["bin_start_rel_move_s"] + BIN_CENTER
    rids = [r for r in ds_raw.recording_ids if r in set(rows["eid"])]
    log.info(f"{len(rids)} of {len(ds_raw.recording_ids)} recordings have Sophie test rows")

    # unit roles and held-out groups per recording
    keep_train, groups = {}, {}
    data_root = Path(to_absolute_path(cfg.data_root))
    for rid in ds_raw.recording_ids:
        data = ds_raw.get_recording(rid)
        roles = np.asarray(getattr(data.units, role_attr)[:])
        keep_train[rid] = np.flatnonzero(roles == ROLE_TRAIN)
        side = data_root / "ibl_bwm" / f"{rid}.splits.json"
        side = side if side.exists() else next(data_root.rglob(f"{rid}.splits.json"), None)
        tg = json.loads(side.read_text()).get("test_groups", {}).get(cfg.split, {}) if side else {}
        by_group = {}
        for pos, g in tg.items():
            if roles[int(pos)] == 3:  # test units only (val units are for model selection)
                by_group.setdefault(g, []).append(int(pos))
        groups[rid] = {g: np.array(p) for g, p in by_group.items() if len(p) >= MIN_GROUP_UNITS}

    # 1. in-region
    log.info("in-region: train units as input")
    stitched = predict(model, ds_raw, keep_train, rids, window, bs, device)
    in_rows, scales = [], []
    for rid in rids:
        if rid not in stitched:
            continue
        r = rows[rows["eid"] == rid]
        p, y = at_rows(stitched[rid], r["t"].to_numpy())
        ok = np.isfinite(p)
        true = r["true_velocity_rad_s"].to_numpy()[ok]
        if ok.sum() < 30:
            continue
        scales.append(true.std() / max(y[ok].std(), 1e-9))
        in_rows.append(dict(eid=rid, n_bins=int(ok.sum()), coverage=float(ok.mean()),
                            target_match_r=pearson(y[ok], true), p=p[ok], true=true,
                            ridge=r["ridge_pred_velocity"].to_numpy()[ok],
                            cnn=r["cnn_pred_velocity"].to_numpy()[ok]))
    scale = float(np.median(scales))
    log.info(f"target scale (rad/s per model unit) = {scale:.4f}; expect ~normalize_std or 1")
    for d in in_rows:
        d["r2_poyo"] = r2(d["true"], d["p"] * scale)
        d["r2_ridge"] = r2(d["true"], d["ridge"])
        d["r2_cnn"] = r2(d["true"], d["cnn"])
        d["r_poyo"] = pearson(d["p"], d["true"])
    in_df = pd.DataFrame([{k: v for k, v in d.items() if k not in ("p", "true", "ridge", "cnn")}
                          for d in in_rows])
    in_df.to_csv(out_dir / "in_region_sessions.csv", index=False)

    # 2. held-out groups (one pass per group: only that group's units as input)
    log.info("held-out: each group's units alone as input")
    ho_rows = []
    for rid in tqdm([r for r in rids if groups[r]], desc="sessions with held-out groups"):
        r = rows[rows["eid"] == rid]
        true_all = r["true_velocity_rad_s"].to_numpy()
        for g, pos in groups[rid].items():
            st = predict(model, ds_raw, {rid: pos}, [rid], window, bs, device)
            if rid not in st:
                continue
            p, _ = at_rows(st[rid], r["t"].to_numpy())
            ok = np.isfinite(p)
            if ok.sum() < 30:
                continue
            p, true = p[ok], true_all[ok]
            ho_rows.append(dict(eid=rid, test_group=g, n_units=len(pos), n_bins=int(ok.sum()),
                                r_velocity=pearson(p, true),
                                r_speed=pearson(np.abs(p), np.abs(true))))
    ho_df = pd.DataFrame(ho_rows)
    ho_df.to_csv(out_dir / "heldout_groups.csv", index=False)

    # summary
    summary = dict(
        checkpoint=str(cfg.ckpt), split=cfg.split, target_scale=scale,
        target_match_r_median=float(in_df["target_match_r"].median()),
        in_region=dict(n_sessions=len(in_df),
                       median_r2_poyo=float(in_df["r2_poyo"].median()),
                       median_r2_cnn_same_sessions=float(in_df["r2_cnn"].median()),
                       median_r2_ridge_same_sessions=float(in_df["r2_ridge"].median())),
        heldout=dict(n_groups=len(ho_df), n_sessions=int(ho_df["eid"].nunique()) if len(ho_df) else 0,
                     median_r_velocity=float(ho_df["r_velocity"].median()) if len(ho_df) else None,
                     median_r_speed=float(ho_df["r_speed"].median()) if len(ho_df) else None,
                     sophie_reference=dict(velocity_r=dict(cofiring=0.10, position=0.01, upper=0.21),
                                           speed_r=dict(cofiring=0.32, position=0.07, upper=0.44))),
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
