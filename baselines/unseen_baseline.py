#!/usr/bin/env python3
"""Wheel-decoding baselines on the team's IBL split files (run on EC2 with /data/tools/bwm.py).

For one split file (default region_kfold/fold0) and every session in it:

  A. Reference score (known neurons)
     Ridge trained on the TRAIN units in train-block trials, settings chosen on val-block trials,
     scored on test-block trials. Optional small CNN on the first --cnn sessions.

  B. Unseen neurons (TEST units, never trained on)
     Each hidden unit gets decoder weights copied from the known units:
       none      every hidden unit gets the average known-unit weights
       position  average weights of the 10 known units nearest in the brain (CCF um)
       cofire    all known units, weighted by how strongly they fire together with the hidden unit
                 in the train blocks (20 ms spike-count correlation; opposite-firing units count
                 with flipped sign)
       upper     ceiling: ridge fitted directly on the hidden units with wheel data (train blocks)
     The wheel is then decoded on test-block trials from the hidden units alone.
     Hidden units' own spikes are used only (i) in train blocks, to describe them (co-firing,
     scaling) and (ii) in test blocks, as the decoder input being scored. Their wheel data is
     never used, except for the clearly-labelled 'upper' and 'calibrated' columns.

Scores: R^2 (0 = guessing the average, 1 = perfect), Pearson r (ignores overall scale), and
'r2_cal' = R^2 after a gain+offset fitted on the other half of the test trials (uses test data;
shown for comparison with the pilot only). For copied weights, the plain R^2 uses a prediction whose
size is set without any wheel data from the hidden units: it is rescaled to the size of the known
units' predictions, using the hidden units' train-block spikes only.

Commands
  python unseen_baseline.py inspect  --split region_kfold/fold0          # look at the loader, run nothing
  python unseen_baseline.py run      --split region_kfold/fold0 --out results/fold0 [--max-sessions 3]
  python unseen_baseline.py summarize --out results/fold0
`run` is resumable: finished sessions are skipped. Use --shard k/n to run n copies side by side.
"""
import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
try:
    from scipy import signal
except ImportError:          # scipy missing: a slower built-in copy of the wheel filter is used
    signal = None

BIN = 0.02            # 20 ms slices
HIST = 10             # current slice + 10 earlier = 220 ms of spikes per prediction
PRE, POST = 0.2, 1.0  # wheel target window around first movement
NB = int(round((PRE + POST) / BIN))          # 60 target slices per trial
NC = NB + HIST                               # 70 spike-count slices per trial (-0.4 .. +1.0 s)
RT_MIN, RT_MAX = 0.08, 2.0                   # reaction-time limits (IBL Brain-Wide Map)
ALPHAS = [10.0 ** k for k in range(0, 8)]
K_POS = 10
MIN_GROUP = 5        # smallest held-out group that is scored
TARGETS = ("velocity", "speed")
CNN_BACKEND = "numpy"
# CNN settings tried per session; the one with the lowest error on validation trials is scored on test trials.
# "full" is the pilot's grid (width x learning rate x weight decay, 8 settings), the same tuning budget ridge got.
CNN_GRIDS = {"wide": [dict(width=w, lr=l, weight_decay=d) for w in (16, 32, 64, 128) for l in (1e-3, 3e-4) for d in (1e-2, 1e-3, 1e-4)],   # 24, for the search
             "full": [dict(width=w, lr=l, weight_decay=d) for w in (32, 64) for l in (1e-3, 3e-4) for d in (1e-2, 1e-3)],
             "small": [dict(width=w, lr=1e-3, weight_decay=d) for w in (32, 64) for d in (1e-2, 1e-3)],   # lr 3e-4 won only 3 of 50 pilot folds
             "fixed": [dict(width=32, lr=1e-3, weight_decay=1e-2)]}
CNN_GRID = "full"
CNN_SETTINGS = CNN_GRIDS["full"]       # the list actually used; set from --cnn-grid (a name above, or a .json file written by pick-cnn)
COPY_METHODS = ("none", "position", "cofire", "cofire_pos")
SAVE_PREDICTIONS = False   # --save-predictions: write per-bin test-trial predictions (velocity) for every session
REGION_PAIRS = False     # --region-pairs: decode from each training region alone, and copy from each training region to each held-out region
_NO_REGION = {"root", "void", "nan", "None", ""}

# ---- firing profiles (Rohit's per-unit features, features/unit_features.parquet): optional, turned on with --features
FEATURES = None          # DataFrame of z-scored feature columns, indexed by unit_uuid or by (eid, unit_index)
FEATURE_SETS = {}        # copy-rule name -> list of feature columns
TIMING_REGEX = r"peth|psth|resp|event|stim|move|feedback|choice|reward|task"   # columns tied to task-event timing
_NOT_FEATURES = {"eid", "unit_index", "unit_uuid", "pid", "subject", "beryl", "cosmos", "x_um", "y_um", "z_um", "is_good", "firing_rate_hz",
                 "in_brain", "is_target", "has_features", "func_type", "role", "test_group", "nn_train_um", "nn_train_feat"}


def load_features(path, timing_regex=TIMING_REGEX):
    """Read the per-unit feature table, z-score every feature across all units, and define two copy rules:
    profile (all features) and profile_notiming (without columns whose names look tied to task-event timing, e.g. PETHs)."""
    global FEATURES, FEATURE_SETS
    df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
    num = [c for c in df.columns if c not in _NOT_FEATURES and pd.api.types.is_numeric_dtype(df[c])]
    if not num:
        sys.exit(f"no numeric feature columns in {path}: {list(df.columns)[:30]}")
    Z = (df[num] - df[num].mean()) / (df[num].std() + 1e-12)
    if "unit_uuid" in df.columns:
        Z.index = df["unit_uuid"].astype(str)
    elif {"eid", "unit_index"} <= set(df.columns):
        Z.index = pd.MultiIndex.from_arrays([df["eid"].astype(str), df["unit_index"].astype(int)])
    else:
        sys.exit(f"feature table needs unit_uuid or eid + unit_index columns: {list(df.columns)[:30]}")
    FEATURES = Z[~Z.index.duplicated()]
    timing = [c for c in num if re.search(timing_regex, c, re.I)]
    FEATURE_SETS = {"profile": num}
    if timing and len(timing) < len(num):
        FEATURE_SETS["profile_notiming"] = [c for c in num if c not in timing]
    print(f"features: {len(FEATURES):,} units x {len(num)} columns from {path}")
    print(f"  profile: all {len(num)} columns")
    if "profile_notiming" in FEATURE_SETS:
        print(f"  profile_notiming: {len(FEATURE_SETS['profile_notiming'])} columns (left out as task-timed: {timing[:12]}{' ...' if len(timing) > 12 else ''})")
    else:
        print(f"  no columns matched the timing pattern ({timing_regex}); only 'profile' is used")


def unit_features(eid, units, ids, cols):
    """(len(ids), len(cols)) z-scored features, and which units have them (at least half the columns)."""
    if FEATURES.index.nlevels == 1:
        key = units.loc[ids, "unit_uuid"].astype(str).to_numpy() if "unit_uuid" in units.columns else None
    else:
        key = pd.MultiIndex.from_arrays([np.full(len(ids), str(eid)), np.asarray(ids, int)])
    if key is None:
        return np.zeros((len(ids), len(cols))), np.zeros(len(ids), bool)
    F = FEATURES.reindex(key)[cols].to_numpy(float)
    ok = np.isfinite(F).mean(1) >= 0.5
    return np.nan_to_num(F), ok


def knn_matrix(Dist, ok_h=None, ok_k=None, k=K_POS):
    """Each hidden unit borrows equally from its k nearest known units (by the given distance).
    Known units without a distance are never picked; hidden units without one borrow from every known unit equally."""
    Dist = np.array(Dist, float)
    if ok_k is not None:
        Dist[:, ~ok_k] = np.inf
    n_h, n_k = Dist.shape; k = min(k, int(np.isfinite(Dist).any(0).sum()) or n_k)
    idx = np.argsort(Dist, axis=1, kind="stable")[:, :k]
    A = np.zeros((n_h, n_k)); np.put_along_axis(A, idx, 1.0 / k, axis=1)
    if ok_h is not None:
        A[~ok_h] = 1.0 / n_k
    return A


def _cfg_name(c):
    return f"w{c['width']}_lr{c['lr']:g}_wd{c['weight_decay']:g}"


# =============================================================================== loader adapter
def _col(df, pattern, exclude=None):
    hits = [c for c in df.columns if re.search(pattern, str(c), re.I) and not (exclude and re.search(exclude, str(c), re.I))]
    return sorted(hits, key=len)[0] if hits else None


def _pair(x):
    """(times, unit_index) from whatever the loader returns."""
    if isinstance(x, pd.DataFrame):
        return np.asarray(x[_col(x, r"time")], float), np.asarray(x[_col(x, r"unit")], np.int64)
    t, u = x[0], x[1]
    return np.asarray(t, float), np.asarray(u, np.int64)


def _session_id(s, i):
    for a in ("eid", "session_id", "id", "name"):
        if hasattr(s, a) and not callable(getattr(s, a)):
            return str(getattr(s, a))
    return f"session{i:04d}"


def to_session(s, i=0):
    """Turn one loader session into plain arrays. Uses only the documented bwm methods."""
    units = s.units.copy() if isinstance(s.units, pd.DataFrame) else pd.DataFrame(s.units)
    if "unit_index" not in units.columns:
        units = units.reset_index().rename(columns={"index": "unit_index"})
    known, hidden = np.asarray(s.unit_ids("train"), np.int64), np.asarray(s.unit_ids("test"), np.int64)
    trials = s.trials()
    wheel = s.wheel()
    if trials is None or wheel is None:
        raise ValueError("session has no trials or wheel data")
    fm_c = _col(trials, r"first.?move")
    st_c = _col(trials, r"stim.?on", exclude=r"trigger")
    if fm_c is None:
        raise KeyError(f"no first-movement column in trials table: {list(trials.columns)}")
    if isinstance(wheel, pd.DataFrame):
        wt_c, wp_c = _col(wheel, r"time"), _col(wheel, r"pos")
        if wt_c is None or wp_c is None:
            raise KeyError(f"wheel table needs time and position columns: {list(wheel.columns)}")
        wt, wp = np.asarray(wheel[wt_c], float), np.asarray(wheel[wp_c], float)
    elif isinstance(wheel, dict):
        kt = [k for k in wheel if re.search(r"time", k, re.I)][0]; kp = [k for k in wheel if re.search(r"pos", k, re.I)][0]
        wt, wp = np.asarray(wheel[kt], float), np.asarray(wheel[kp], float)
    else:
        wt, wp = np.asarray(wheel[0], float), np.asarray(wheel[1], float)
    return dict(
        eid=_session_id(s, i), units=units, known=np.sort(known), hidden=np.sort(hidden),
        spikes={("known", "train"): _pair(s.train()), ("known", "val"): _pair(s.context("val")),
                ("known", "test"): _pair(s.context("test")), ("hidden", "train"): _pair(s.descriptor_spikes("test")),
                ("hidden", "test"): _pair(s.targets("test"))},
        fm=np.asarray(trials[fm_c], float), stim=np.asarray(trials[st_c], float) if st_c else None,
        mask=np.asarray(trials["bwm_mask"]).astype(bool) if "bwm_mask" in trials.columns else None,
        wheel_t=wt, wheel_pos=wp, in_blocks=s.in_blocks)


# Butterworth low-pass (8th order, 20 Hz at 1 kHz) as second-order sections, and its steady-state start values.
# Hard-coded from scipy.signal.butter / sosfilt_zi so the wheel filter also works where scipy is not installed.
_SOS = np.array([[1.778379388073475e-10, 3.55675877614695e-10, 1.778379388073475e-10, 1.0, -1.7670186514632635, 0.7810628641245774], [1.0, 2.0, 1.0, 1.0, -1.796966165642348, 0.8112484002721682], [1.0, 2.0, 1.0, 1.0, -1.8550590203998147, 0.8698029753434761], [1.0, 2.0, 1.0, 1.0, -1.9368704016430212, 0.9522645910566718]])
_ZI = np.array([[5.047304384318662e-08, -3.938368485627224e-08], [1.4135051312533914e-05, -1.1457477330094173e-05], [0.0038343616512183684, -0.0033332922365542973], [0.9961514526465916, -0.9484160437032632]])


def _sosfiltfilt_numpy(x):
    """Same result as scipy.signal.sosfiltfilt(_SOS, x) (odd padding, 27 samples); slow, for scipy-free testing only."""
    pad = 27
    ext = np.concatenate([2 * x[0] - x[pad:0:-1], x, 2 * x[-1] - x[-2:-pad - 2:-1]])

    def run(y):
        y = y.astype(float).copy(); first = y[0]
        for (b0, b1, b2, _, a1, a2), z in zip(_SOS, _ZI):
            z1, z2 = z[0] * first, z[1] * first
            out = np.empty_like(y)
            for i, v in enumerate(y.tolist()):
                o = b0 * v + z1
                z1 = b1 * v - a1 * o + z2
                z2 = b2 * v - a2 * o
                out[i] = o
            y = out
        return y
    return run(run(ext)[::-1])[::-1][pad:-pad]


def lowpass(pos):
    if signal is not None:
        return signal.sosfiltfilt(signal.butter(8, 20, fs=1000, output="sos"), pos)
    return _sosfiltfilt_numpy(pos)


# =============================================================================== data shaping
def wheel_velocity(wt, wp, fs=1000):
    """IBL-style: position resampled to 1 kHz, 8th-order 20 Hz low-pass (forward-backward), differentiated."""
    ok = np.isfinite(wt) & np.isfinite(wp)
    wt, wp = wt[ok], wp[ok]
    grid = np.arange(wt[0], wt[-1], 1 / fs)
    pos = np.interp(grid, wt, wp)
    return grid[0], np.gradient(lowpass(pos)) * fs, fs


def trial_roles(S):
    """Which trials are usable, and which time-block role each one falls in (whole window inside one role)."""
    fm, stim = S["fm"], S["stim"]
    ok = np.isfinite(fm)
    if S.get("mask") is not None:                 # the team file's copy of IBL's standard Brain-Wide Map trial selection
        ok &= S["mask"]
    if stim is not None and len(stim) == len(fm):
        rt = fm - stim
        ok &= np.isfinite(rt) & (rt >= RT_MIN) & (rt <= RT_MAX)
    lo, hi = fm - PRE - HIST * BIN, fm + POST
    roles = np.full(len(fm), "", dtype=object)
    safe = np.where(ok, fm, 0.0)
    for r in ("train", "val", "test"):
        m = ok & np.asarray(S["in_blocks"](safe - PRE - HIST * BIN, r)) & np.asarray(S["in_blocks"](safe + POST, r))
        roles[m] = r
    return roles


def trial_counts(times, units, ids, fm):
    """Spike counts (trials, 70, len(ids)) in 20 ms slices from -0.4 to +1.0 s around each first movement."""
    order = np.argsort(times, kind="stable"); times, units = times[order], units[order]
    lut = np.full(int(max(units.max(initial=0), ids.max(initial=0))) + 1, -1); lut[ids] = np.arange(len(ids))
    col = lut[units]; keep = col >= 0; times, col = times[keep], col[keep]
    out = np.zeros((len(fm), NC, len(ids)), np.float32)
    for i, t0 in enumerate(fm):
        start = t0 - PRE - HIST * BIN
        a, b = np.searchsorted(times, [start, start + NC * BIN])
        bi = np.minimum(((times[a:b] - start) / BIN).astype(int), NC - 1)
        np.add.at(out[i], (bi, col[a:b]), 1)
    return out


def trial_velocity(S, fm):
    t0, vel, fs = wheel_velocity(S["wheel_t"], S["wheel_pos"])
    spb = int(round(BIN * fs)); out = np.full((len(fm), NB), np.nan, np.float32)
    for i, f in enumerate(fm):
        a = int(round((f - PRE - t0) * fs))
        if a >= 0 and a + NB * spb <= len(vel):
            out[i] = vel[a:a + NB * spb].reshape(NB, spb).mean(1)
    return out


def block_counts(times_list, ids_list, in_blocks, role="train"):
    """20 ms spike counts over ALL time in the given role's blocks: (slices, units). Used for co-firing and scaling."""
    tmin = min(t.min() for t, _ in times_list if len(t)); tmax = max(t.max() for t, _ in times_list if len(t))
    n = int(np.ceil((tmax - tmin) / BIN))
    edges = tmin + BIN * np.arange(n + 1)
    good = np.asarray(in_blocks(edges[:-1], role)) & np.asarray(in_blocks(edges[1:], role))
    comp = np.full(n, -1); comp[good] = np.arange(good.sum())
    outs = []
    for (t, u), ids in zip(times_list, ids_list):
        lut = np.full(int(max(u.max(initial=0), ids.max(initial=0))) + 1, -1); lut[ids] = np.arange(len(ids))
        col = lut[u]; b = np.minimum(((t - tmin) / BIN).astype(int), n - 1); row = comp[b]
        k = (col >= 0) & (row >= 0)
        M = np.zeros((int(good.sum()), len(ids)), np.float32)
        np.add.at(M, (row[k], col[k]), 1)
        outs.append(M)
    return outs


def lagged(counts, mu, sd):
    """(trials, 70, N) -> (trials, 60, 11, N) scaled counts: each target slice with its 10 earlier slices."""
    z = (counts - mu) / sd
    return np.lib.stride_tricks.sliding_window_view(z, HIST + 1, axis=1).transpose(0, 1, 3, 2)


# =============================================================================== models
def r2(y, p):
    y, p = np.ravel(y).astype(float), np.ravel(p).astype(float)
    den = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - p) ** 2) / den) if den > 0 else float("nan")


def corr(y, p):
    y, p = np.ravel(y).astype(float), np.ravel(p).astype(float)
    if y.std() == 0 or p.std() == 0:
        return float("nan")
    return float(np.corrcoef(y, p)[0, 1])


def cal_r2(y, p):
    """R^2 after gain+offset fitted on the other half of the trials (uses test wheel data; comparison only)."""
    out = np.zeros_like(p, dtype=float); idx = np.arange(len(y))
    for a, b in ((idx % 2 == 0, idx % 2 == 1), (idx % 2 == 1, idx % 2 == 0)):
        if a.sum() < 2 or b.sum() < 2:
            return float("nan")
        A = np.column_stack([p[a].ravel(), np.ones(p[a].size)])
        g = np.linalg.lstsq(A, y[a].ravel(), rcond=None)[0]
        out[b] = p[b] * g[0] + g[1]
    return r2(y, out)


def fit_ridge(Ltr, Ytr, Lva, Yva):
    """Ridge for several targets from one decomposition. L: (trials, 60, 11, N). Y: {target: (trials, 60)}.
    Returns {target: (weights (N, 11), intercept, alpha)}; alpha chosen on the validation trials."""
    N = Ltr.shape[-1]
    X = Ltr.reshape(-1, (HIST + 1) * N).astype(np.float64); Xv = Lva.reshape(-1, (HIST + 1) * N).astype(np.float64)
    xm = X.mean(0); A = X - xm; Av = Xv - xm
    primal = A.shape[1] <= A.shape[0]
    if primal:
        w, V = np.linalg.eigh(A.T @ A); Bv = Av @ V
    else:
        w, U = np.linalg.eigh(A @ A.T); Kv = Av @ A.T
    w = np.maximum(w, 0)
    out = {}
    for t in Ytr:
        y = Ytr[t].ravel().astype(np.float64); ym = y.mean(); yv = Yva[t].ravel()
        proj = (V.T @ (A.T @ (y - ym))) if primal else (U.T @ (y - ym))
        best = None
        for a in ALPHAS:
            pv = (Bv @ (proj / (w + a)) if primal else Kv @ (U @ (proj / (w + a)))) + ym
            sc = r2(yv, pv)
            if best is None or sc > best[0]:
                best = (sc, a)
        a = best[1]
        coef = V @ (proj / (w + a)) if primal else A.T @ (U @ (proj / (w + a)))
        out[t] = (coef.reshape(HIST + 1, N).T, float(ym - xm @ coef), a)
    return out


def decode(L, W, b, scale=1.0):
    return b + scale * np.einsum("tbln,nl->tb", L, W)


def copy_matrix(method, C=None, D=None):
    """How much each hidden unit borrows from each known unit: (N_hidden, N_known).
    Hidden unit i gets weights  A[i] @ W  (ridge); equivalently, the stand-in for known unit j is  sum_i A[i, j] * hidden_i  (CNN).
      none:       every known unit equally
      position:   the 10 known units nearest in the brain, equally
      cofire:     every known unit, by co-firing (opposite-firing units count with flipped sign)
      cofire_pos: co-firing x closeness; a known unit at this hidden unit's median distance counts half as much as one right next to it"""
    n_h, n_k = (C if C is not None else D).shape
    if method == "none":
        return np.full((n_h, n_k), 1.0 / n_k)
    if method == "position":
        k = min(K_POS, n_k); idx = np.argsort(D, axis=1, kind="stable")[:, :k]
        A = np.zeros((n_h, n_k)); np.put_along_axis(A, idx, 1.0 / k, axis=1); return A
    if method == "cofire":
        return C / (np.abs(C).sum(1, keepdims=True) + 1e-12)
    if method == "cofire_pos":
        G = C * 2.0 ** (-D / (np.median(D, axis=1, keepdims=True) + 1e-9))
        return G / (np.abs(G).sum(1, keepdims=True) + 1e-12)
    raise ValueError(method)


def copy_weights(W, method, C=None, D=None):
    """Weights for hidden units from the known units' weight table W (N_known, 11)."""
    return copy_matrix(method, C, D) @ W


# =============================================================================== one session
def run_session(S, cnn=False, seed=0, unseen=True):
    eid, units = S["eid"], S["units"].set_index("unit_index", drop=False)
    known, hidden = S["known"], S["hidden"]
    ref = dict(eid=eid, n_known=len(known), n_hidden=len(hidden))
    roles = trial_roles(S)
    Yall = trial_velocity(S, np.where(np.isfinite(S["fm"]), S["fm"], 0.0))
    roles[~np.isfinite(Yall).all(1)] = ""
    idx = {r: np.where(roles == r)[0] for r in ("train", "val", "test")}
    ref.update(trials_train=len(idx["train"]), trials_val=len(idx["val"]), trials_test=len(idx["test"]),
               trials_total=int(np.isfinite(S["fm"]).sum()))
    if len(known) < 5 or len(idx["train"]) < 30 or len(idx["test"]) < 10:
        ref["status"] = "skipped: too few known units or trials"; return ref, []
    Y = {r: {"velocity": Yall[idx[r]], "speed": np.abs(Yall[idx[r]])} for r in idx}
    if len(idx["val"]) < 5:                       # no usable val-block trials: borrow 20% of the training trials
        rng = np.random.default_rng(seed); perm = rng.permutation(len(idx["train"])); cut = max(5, len(perm) // 5)
        sub_va, sub_tr = np.sort(perm[:cut]), np.sort(perm[cut:]); ref["val_source"] = "20% of train trials"
    else:
        sub_va, sub_tr = None, None; ref["val_source"] = "val blocks"

    # scaling and co-firing from ALL train-block time (spikes only)
    Bk, Bh = block_counts([S["spikes"][("known", "train")], S["spikes"][("hidden", "train")]], [known, hidden], S["in_blocks"])
    ref["train_block_minutes"] = round(len(Bk) * BIN / 60, 1)
    mu_k, sd_k = Bk.mean(0), Bk.std(0); sd_k[sd_k == 0] = 1
    Ck = {r: trial_counts(*S["spikes"][("known", r)], known, S["fm"][idx[r]]) for r in ("train", "val", "test")}
    Lk = {r: lagged(Ck[r], mu_k, sd_k) for r in Ck}
    # timing check: when does population firing change most, relative to first movement?
    prof = Ck["train"].mean((0, 2)); sm = np.convolve(prof, np.ones(5) / 5, mode="valid")
    ref["pop_rate_biggest_rise_s"] = round(float(-0.4 + BIN * (np.argmax(np.diff(sm)) + 3)), 3)

    if sub_va is None:
        fits = fit_ridge(Lk["train"], Y["train"], Lk["val"], Y["val"])
    else:
        fits = fit_ridge(Lk["train"][sub_tr], {t: Y["train"][t][sub_tr] for t in TARGETS},
                         Lk["train"][sub_va], {t: Y["train"][t][sub_va] for t in TARGETS})
    preds = {}
    for t in TARGETS:
        W, b, a = fits[t]; p = decode(Lk["test"], W, b)
        preds[f"ridge_{t}"] = p
        ref[f"ridge_r2_{t}"] = r2(Y["test"][t], p); ref[f"ridge_alpha_{t}"] = a
        ref[f"mean_r2_{t}"] = r2(Y["test"][t], np.full_like(Y["test"][t], Y["train"][t].mean()))
    cnn_fit = None
    if cnn:
        if CNN_BACKEND == "torch":
            from cnn_torch import train_cnn
        else:
            from cnn_numpy import train_cnn
        N = len(known); t0 = time.time()
        tr = Lk["train"] if sub_va is None else Lk["train"][sub_tr]; va = Lk["val"] if sub_va is None else Lk["train"][sub_va]
        ytr = Y["train"]["velocity"] if sub_va is None else Y["train"]["velocity"][sub_tr]
        yva = Y["val"]["velocity"] if sub_va is None else Y["train"]["velocity"][sub_va]
        ym, ys = ytr.mean(), ytr.std() + 1e-8
        xtr, xva = tr.reshape(-1, HIST + 1, N), va.reshape(-1, HIST + 1, N)
        best, val_by = None, {}                       # try every setting; keep the one with the lowest validation error
        for cfg in CNN_SETTINGS:
            m, val_mse, ep = train_cnn(xtr, (ytr.ravel() - ym) / ys, xva, (yva.ravel() - ym) / ys, seed=seed, **cfg)
            val_by[_cfg_name(cfg)] = round(float(val_mse), 5)
            if best is None or val_mse < best[1]:
                best = (m, val_mse, ep, cfg)
        m, val_mse, ep, cfg = best
        p = m.predict(np.ascontiguousarray(Lk["test"].reshape(-1, HIST + 1, N), dtype=np.float32)) * ys + ym
        preds["cnn_velocity"] = p.reshape(Y["test"]["velocity"].shape)
        ref.update(cnn_r2_velocity=r2(Y["test"]["velocity"], p), cnn_best_epoch=ep, cnn_seconds=round(time.time() - t0),
                   cnn_width=cfg["width"], cnn_lr=cfg["lr"], cnn_wd=cfg["weight_decay"], cnn_val_mse=round(float(val_mse), 4),
                   cnn_settings_tried=len(CNN_SETTINGS), cnn_val_by_setting=val_by)
        pk_cnn = m.predict(np.ascontiguousarray(xva, dtype=np.float32)) * ys + ym    # known units' CNN output on trials it was not fitted on
        cnn_fit = (m, cfg, ym, ys, pk_cnn)
    ref["status"] = "ok"
    if SAVE_PREDICTIONS:                          # test trials only: trial id = row in the session's trials table
        tid = idx["test"]; P = dict(eid=eid, trial_id=np.repeat(tid, NB), first_movement_time_s=np.repeat(S["fm"][tid], NB),
                                    bin=np.tile(np.arange(NB), len(tid)), bin_start_rel_move_s=np.round(np.tile(-PRE + BIN * np.arange(NB), len(tid)), 3),
                                    true_velocity_rad_s=Y["test"]["velocity"].ravel(), ridge_pred_velocity=preds["ridge_velocity"].ravel())
        if "cnn_velocity" in preds:
            P["cnn_pred_velocity"] = preds["cnn_velocity"].ravel()
        ref["_predictions"] = pd.DataFrame(P)
    region_fits = {}
    if REGION_PAIRS and "beryl" in units.columns:  # each training region on its own: how much wheel velocity do its units carry?
        kreg = units.loc[known, "beryl"].astype(str).to_numpy()
        kcos = units.loc[known, "cosmos"].astype(str).to_numpy() if "cosmos" in units.columns else kreg
        alone = []
        for rname in pd.unique(kreg):
            ki = np.where(kreg == rname)[0]
            if len(ki) < MIN_GROUP or rname in _NO_REGION:
                continue
            Ltr_r = Lk["train"][..., ki] if sub_va is None else Lk["train"][sub_tr][..., ki]
            Lva_r = Lk["val"][..., ki] if sub_va is None else Lk["train"][sub_va][..., ki]
            ytr_r = Y["train"]["velocity"] if sub_va is None else Y["train"]["velocity"][sub_tr]
            yva_r = Y["val"]["velocity"] if sub_va is None else Y["train"]["velocity"][sub_va]
            W_r, b_r, _ = fit_ridge(Ltr_r, {"velocity": ytr_r}, Lva_r, {"velocity": yva_r})["velocity"]
            p_r = decode(Lk["test"][..., ki], W_r, b_r)
            region_fits[rname] = (ki, W_r, decode(Lva_r, W_r, b_r), pd.Series(kcos[ki]).mode()[0])
            alone.append(dict(eid=eid, train_region=rname, train_cosmos=region_fits[rname][3], n_train=len(ki),
                              alone_r2=r2(Y["test"]["velocity"], p_r), alone_corr=corr(Y["test"]["velocity"], p_r)))
        ref["region_alone"] = alone
        ref["region_pairs"] = []
    if not unseen:                                # --ref-only: reference scores only (the unseen-unit part is skipped)
        return ref, []

    # ------------------------------------------------------------------ unseen (hidden) units
    rows = []
    if len(hidden) >= MIN_GROUP:
        mu_h, sd_h = Bh.mean(0), Bh.std(0); alive = sd_h > 0; sd_h[~alive] = 1
        zk = (Bk - mu_k) / sd_k; zh = (Bh - mu_h) / sd_h
        C = (zh.T @ zk) / len(zk)                                      # co-firing: hidden x known
        del zk, zh
        pos_cols = [c for c in ("x_um", "y_um", "z_um") if c in units.columns]
        D = None
        if len(pos_cols) == 3:
            pk, ph = units.loc[known, pos_cols].to_numpy(float), units.loc[hidden, pos_cols].to_numpy(float)
            if np.isfinite(pk).all() and np.isfinite(ph).all():
                D = np.sqrt(((ph[:, None, :] - pk[None, :, :]) ** 2).sum(-1))
        Ch = {r: trial_counts(*S["spikes"][("hidden", r)], hidden, S["fm"][idx[r]]) for r in ("train", "test")}
        Lh = {r: lagged(Ch[r], mu_h, sd_h) for r in Ch}
        prof = {}                                                      # firing-profile distances (hidden x known), if --features
        if FEATURES is not None:
            for fname, cols in FEATURE_SETS.items():
                Fk, okk = unit_features(eid, units, known, cols); Fh, okh = unit_features(eid, units, hidden, cols)
                if okk.sum() >= K_POS and okh.any():
                    Dp = np.sqrt(((Fh[:, None, :] - Fk[None, :, :]) ** 2).mean(-1))
                    prof[fname] = (Dp, okh, okk)
        gcol = next((c for c in ("test_group", "beryl") if c in units.columns), None)
        labels = units.loc[hidden, gcol].astype(str).to_numpy() if gcol else np.full(len(hidden), "all")
        groups = [("ALL", np.arange(len(hidden)))] + [(g, np.where(labels == g)[0]) for g in pd.unique(labels)]
        if len(groups) == 2:
            groups = groups[:1] + [(groups[1][0], groups[1][1])]
        # inner split of train trials for the upper bound's alpha
        rng = np.random.default_rng(seed + 1); perm = rng.permutation(len(idx["train"])); cut = max(5, len(perm) // 5)
        u_va, u_tr = np.sort(perm[:cut]), np.sort(perm[cut:])
        for g, gi in groups:
            if len(gi) < MIN_GROUP:
                continue
            base = dict(eid=eid, group=g, n_hidden=len(gi), n_known=len(known))
            for c in ("nn_train_um",):
                if c in units.columns:
                    base["median_" + c] = float(np.nanmedian(units.loc[hidden[gi], c].to_numpy(float)))
            if D is not None:
                base["median_dist_to_known_um"] = float(np.median(D[gi].min(1)))
            if "func_type" in units.columns:
                ft_known = set(units.loc[known, "func_type"]); ft = units.loc[hidden[gi], "func_type"]
                base["frac_func_type_seen_in_session"] = float(ft.isin(ft_known).mean())
            base["mean_abs_cofiring_top10"] = float(np.sort(np.abs(C[gi]), axis=1)[:, -10:].mean())
            Lte, Ltr_h = Lh["test"][..., gi], Lh["train"][..., gi]
            up = fit_ridge(Lh["train"][u_tr][..., gi], {t: Y["train"][t][u_tr] for t in TARGETS},
                           Lh["train"][u_va][..., gi], {t: Y["train"][t][u_va] for t in TARGETS})
            mats = {mname: copy_matrix(mname, C=C[gi], D=None if D is None else D[gi])
                    for mname in COPY_METHODS if D is not None or mname in ("none", "cofire")}
            for fname, (Dp, okh, okk) in prof.items():
                mats[fname] = knn_matrix(Dp[gi], okh[gi], okk)
                base[f"frac_with_{fname}"] = float(okh[gi].mean())
            for t in TARGETS:
                W, b, _ = fits[t]; y = Y["test"][t]
                cand = {mname: A @ W for mname, A in mats.items()}
                # size of a normal prediction, taken from the known units on trials they were not fitted on
                pk = decode(Lk["val"], W, b) if sub_va is None else decode(Lk["train"][sub_va], W, b)
                for mname, Wb in cand.items():
                    raw_tr = decode(Ltr_h, Wb, 0.0); raw_te = decode(Lte, Wb, 0.0)
                    # put the hidden units' prediction on that scale using their train-block SPIKES only (no wheel data)
                    p = (raw_te - raw_tr.mean()) / (raw_tr.std() + 1e-12) * pk.std() + pk.mean()
                    rows.append(dict(base, target=t, method=mname, r2=r2(y, p), corr=corr(y, p), r2_cal=cal_r2(y, p)))
                p = decode(Lte, up[t][0], up[t][1])
                rows.append(dict(base, target=t, method="upper", r2=r2(y, p), corr=corr(y, p), r2_cal=cal_r2(y, p)))
            if cnn_fit is not None:
                rows += cnn_unseen(cnn_fit, base, mats, gi, Bh, Ch, Lh, mu_h, sd_h, Y, u_tr, u_va, seed)
            if region_fits and g != "ALL":            # copy from ONE training region at a time into this held-out region (co-firing)
                y = Y["test"]["velocity"]; pu = decode(Lte, up["velocity"][0], up["velocity"][1])
                tcos = pd.Series(units.loc[hidden[gi], "cosmos"].astype(str)).mode()[0] if "cosmos" in units.columns else g
                for rname, (ki, W_r, pk_r, rcos) in region_fits.items():
                    A = C[gi][:, ki]; A = A / (np.abs(A).sum(1, keepdims=True) + 1e-12)
                    Wb = A @ W_r; raw_tr = decode(Ltr_h, Wb, 0.0); raw_te = decode(Lte, Wb, 0.0)
                    p = (raw_te - raw_tr.mean()) / (raw_tr.std() + 1e-12) * pk_r.std() + pk_r.mean()
                    ref["region_pairs"].append(dict(eid=eid, train_region=rname, train_cosmos=rcos, n_train=len(ki), test_region=g, test_cosmos=tcos,
                                                    n_test=len(gi), copy_r2=r2(y, p), copy_corr=corr(y, p), copy_r2_cal=cal_r2(y, p),
                                                    test_upper_corr=corr(y, pu), mean_abs_cofiring=float(np.abs(C[gi][:, ki]).mean())))
    return ref, rows


def cnn_unseen(cnn_fit, base, mats, gi, Bh, Ch, Lh, mu_h, sd_h, Y, u_tr, u_va, seed):
    """Held-out units -> wheel velocity with the CNN trained on the known units (velocity only).
    For each copy rule, build a stand-in for every known unit from the held-out units (A[:, j] weights), put each stand-in
    on the scale the CNN was trained on (average 0, spread 1 over all train-block time; spikes only, no wheel data), and
    run the trained CNN unchanged. The output is then put on the known units' output scale, as for ridge."""
    if CNN_BACKEND == "torch":
        from cnn_torch import train_cnn
    else:
        from cnn_numpy import train_cnn
    m, cfg, ym, ys, pk = cnn_fit
    y = Y["test"]["velocity"]; rows = []
    zb = (Bh[:, gi] - mu_h[gi]) / sd_h[gi]                       # held-out units, train-block time, scaled
    mb, M2 = zb.mean(0), (zb.T @ zb) / len(zb)
    zt = {r: (Ch[r][..., gi] - mu_h[gi]) / sd_h[gi] for r in ("train", "test")}
    for mname, A in mats.items():
        ms = mb @ A; ss = np.sqrt(np.maximum(np.sum(A * (M2 @ A), 0) - ms ** 2, 0)); ss[ss < 1e-6] = 1.0
        out = {}
        for r in ("train", "test"):
            X = lagged(zt[r] @ A, ms, ss)                            # (trials, 60, 11, N_known)
            out[r] = (m.predict(np.ascontiguousarray(X.reshape(-1, HIST + 1, A.shape[1]), dtype=np.float32)) * ys + ym).reshape(X.shape[:2])
        p = (out["test"] - out["train"].mean()) / (out["train"].std() + 1e-12) * pk.std() + pk.mean()
        rows.append(dict(base, target="velocity", method="cnn_" + mname, r2=r2(y, p), corr=corr(y, p), r2_cal=cal_r2(y, p)))
    # upper bound: a CNN trained on the held-out units themselves (their wheel data), with the setting chosen for the known units
    H = len(gi); ytr = Y["train"]["velocity"]; yu = ytr[u_tr]; um, us = yu.mean(), yu.std() + 1e-8
    xtr = Lh["train"][u_tr][..., gi].reshape(-1, HIST + 1, H); xva = Lh["train"][u_va][..., gi].reshape(-1, HIST + 1, H)
    mu, _, _ = train_cnn(xtr, (yu.ravel() - um) / us, xva, (ytr[u_va].ravel() - um) / us, seed=seed, **cfg)
    p = mu.predict(np.ascontiguousarray(Lh["test"][..., gi].reshape(-1, HIST + 1, H), dtype=np.float32)).reshape(y.shape) * us + um
    rows.append(dict(base, target="velocity", method="cnn_upper", r2=r2(y, p), corr=corr(y, p), r2_cal=cal_r2(y, p)))
    return rows


# =============================================================================== commands
def get_split(args):
    if args.mock or args.loader == "mock":
        from mock_bwm import load_split
        return load_split(args.split)
    if args.loader == "bwm":
        try:
            from bwm import load_split
        except ImportError:
            sys.exit("Cannot import bwm. On EC2: `export PYTHONPATH=/data/tools` (or activate your venv), then retry.")
        return load_split(args.split, train_qc=args.train_qc)
    from direct_loader import load_split
    return load_split(args.split, train_qc=args.train_qc, root=args.root)


def cmd_inspect(args):
    split = get_split(args)
    print("split object:", type(split).__name__, "| len:", len(split) if hasattr(split, "__len__") else "n/a",
          "| indexable:", hasattr(split, "__getitem__"))
    t0 = time.time(); s = next(iter(split)); print(f"first session ready in {time.time() - t0:.1f} s:", type(s).__name__)
    print("public attributes:", [a for a in dir(s) if not a.startswith("_")])
    print("session id guess:", _session_id(s, 0))
    u = s.units; print("units table:", u.shape, list(u.columns)); print(u.head(3).to_string())
    if "role" in u.columns:
        print("roles:", u["role"].value_counts().to_dict())
    for name in ("trials", "wheel"):
        x = getattr(s, name)()
        if isinstance(x, pd.DataFrame):
            print(f"{name}():", x.shape, list(x.columns)); print(x.head(3).to_string())
        else:
            print(f"{name}():", type(x).__name__, (list(x.keys()) if isinstance(x, dict) else ""))
    for label, x in (("train()", s.train()), ("context('test')", s.context("test")), ("targets('test')", s.targets("test")),
                     ("descriptor_spikes('test')", s.descriptor_spikes("test"))):
        t, uix = _pair(x); print(f"{label}: {len(t):,} spikes, {len(np.unique(uix))} units, {t.min():.1f}-{t.max():.1f} s" if len(t) else f"{label}: empty")
    S = to_session(s); roles = trial_roles(S)
    print("usable trials by block role:", {r: int((roles == r).sum()) for r in ("train", "val", "test")}, "of", len(roles))
    print("\nAdapter OK: this loader works with the pipeline.")


def cmd_run(args):
    global CNN_BACKEND, CNN_GRID, CNN_SETTINGS, REGION_PAIRS
    CNN_BACKEND = args.cnn_backend
    REGION_PAIRS = bool(getattr(args, "region_pairs", False))
    global SAVE_PREDICTIONS
    SAVE_PREDICTIONS = bool(getattr(args, "save_predictions", False))
    CNN_GRID = getattr(args, "cnn_grid", "full")
    CNN_SETTINGS = json.loads(Path(CNN_GRID).read_text()) if CNN_GRID.endswith(".json") else CNN_GRIDS[CNN_GRID]
    if getattr(args, "features", None):
        fp = args.features
        if fp == "auto":
            from direct_loader import find_root, _s3_get
            fp = find_root(args.root) / "features" / "unit_features.parquet"
            if not fp.exists():
                print("downloading features/unit_features.parquet from S3 ..."); _s3_get("features/unit_features.parquet", fp)
        load_features(fp, args.feature_timing_regex)
    if args.cnn:
        print(f"CNN: {len(CNN_SETTINGS)} setting(s) per session, chosen on validation trials ({CNN_GRID})")
    out = Path(args.out); parts = out / "parts"; parts.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({k: v for k, v in vars(args).items() if k != "func"}, indent=1))
    split = get_split(args)
    k, n = (int(x) for x in args.shard.split("/"))
    done = 0; t_start = time.time()
    only = None
    if getattr(args, "only", None):
        only = {ln.strip().replace(".h5", "") for ln in Path(args.only).read_text().splitlines() if ln.strip() and not ln.startswith("#")}
        print(f"--only: running the {len(only)} sessions listed in {args.only}")
    skip = set()
    if getattr(args, "skip", None):
        skip = {ln.split("#")[0].strip().replace(".h5", "") for ln in Path(args.skip).read_text().splitlines()} - {""}
        print(f"--skip: leaving out the {len(skip)} sessions listed in {args.skip}")
    for i, s in enumerate(split):
        if i % n != k:
            continue
        if only is not None and _session_id(s, i) not in only:
            continue
        if _session_id(s, i) in skip:
            continue
        if getattr(args, "only_with_test", False):
            try:
                if len(s.unit_ids("test")) == 0:
                    continue                                        # nothing held out in this session for this split
            except Exception:
                pass
        if args.max_sessions and done >= args.max_sessions:
            break
        eid = _session_id(s, i); fref = parts / f"{eid}.ref.json"
        if fref.exists() and not json.loads(fref.read_text()).get("status", "").startswith("error"):
            done += 1; continue                                     # finished earlier; sessions that failed are tried again
        t0 = time.time()
        h5 = getattr(s, "_root", None) and s._root / "sessions" / f"{eid}.h5"
        had_file = bool(h5) and h5.exists()
        try:
            S = to_session(s, i)
            ref, rows = run_session(S, cnn=done < args.cnn, seed=args.seed, unseen=not getattr(args, "ref_only", False))
        except Exception as e:                                      # keep going; record why
            ref, rows = dict(eid=eid, status=f"error: {type(e).__name__}: {e}"), []
            (parts / f"{eid}.error.txt").write_text(traceback.format_exc())
        ref["seconds"] = round(time.time() - t0, 1)
        if rows:
            pd.DataFrame(rows).to_csv(parts / f"{eid}.unseen.csv", index=False)
        if ref.get("_predictions") is not None:
            ref.pop("_predictions").round(5).to_csv(parts / f"{eid}.pred.csv.gz", index=False)
        for key in ("region_alone", "region_pairs"):
            if ref.get(key) is not None:
                if ref[key]:
                    pd.DataFrame(ref[key]).to_csv(parts / f"{eid}.{key}.csv", index=False)
                del ref[key]
        fref.write_text(json.dumps(ref, default=float))
        done += 1
        S = None
        if hasattr(s, "_d"):
            s._d = None                                             # free this session's data from memory
        if getattr(args, "delete_after", False) and h5 and h5.exists() and not had_file and not str(ref.get("status", "")).startswith("error"):
            h5.unlink()                                             # only files this run downloaded itself; results are already saved
        msg = f"ridge vel R2={ref.get('ridge_r2_velocity', float('nan')):.3f}" if ref.get("status") == "ok" else ref["status"]
        print(f"[{done}] {eid}  {msg}  hidden groups={len(set(r['group'] for r in rows))}  {ref['seconds']}s  "
              f"(total {(time.time() - t_start) / 60:.1f} min)", flush=True)
    print("finished. Now run: python unseen_baseline.py summarize --out", out)


def cmd_summarize(args):
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        class _NA:
            pvalue = float("nan")
        wilcoxon = lambda d: _NA()
    out = Path(args.out); parts = out / "parts"
    ref = pd.DataFrame([json.loads(p.read_text()) for p in sorted(parts.glob("*.ref.json"))])
    ref.to_csv(out / "reference_scores.csv", index=False)
    ok = ref[ref.status == "ok"]
    L = [f"# Baseline results: {json.loads((out / 'config.json').read_text()).get('split', '')}", "",
         f"Sessions processed: {len(ref)} ({len(ok)} scored, {len(ref) - len(ok)} skipped or failed).", "",
         "## Reference: decoding the wheel from known (train) units, test-block trials", "",
         "| Model | Target | Sessions | Median R² | Mean R² | 25th–75th pct |", "|---|---|---|---|---|---|"]
    for col, name, tgt in [("ridge_r2_velocity", "Ridge", "velocity"), ("ridge_r2_speed", "Ridge", "speed"), ("cnn_r2_velocity", "CNN", "velocity"),
                           ("mean_r2_velocity", "Always guess average", "velocity")]:
        if col in ok and ok[col].notna().any():
            x = ok[col].dropna(); L.append(f"| {name} | {tgt} | {len(x)} | {x.median():.3f} | {x.mean():.3f} | {x.quantile(.25):.3f} – {x.quantile(.75):.3f} |")
    if "cnn_r2_velocity" in ok and ok.cnn_r2_velocity.notna().sum() >= 5:
        both = ok.dropna(subset=["cnn_r2_velocity"]); d = both.cnn_r2_velocity - both.ridge_r2_velocity
        L += ["", f"CNN minus ridge on the {len(both)} sessions with both: median {d.median():+.3f}, CNN higher in {(d > 0).sum()}/{len(d)} "
              f"(paired Wilcoxon p = {wilcoxon(d).pvalue:.3g})."]
    if "pop_rate_biggest_rise_s" in ok:
        late = ok[(ok.pop_rate_biggest_rise_s > 0.35) & (ok.ridge_r2_speed < 0.05)]
        L += ["", f"Timing check: population firing changes most at a median of {ok.pop_rate_biggest_rise_s.median():+.2f} s from first movement. "
              f"{len(late)} of {len(ok)} sessions look like a clock problem (change later than +0.35 s and speed R² under 0.05)"
              + (": " + ", ".join(late.eid.str[:8]) if len(late) else "") + "."]
    files = sorted(parts.glob("*.unseen.csv"))
    if files:
        un = pd.concat([pd.read_csv(f) for f in files], ignore_index=True); un.to_csv(out / "unseen_scores.csv", index=False)
        reg = un[un.group != "ALL"]; n_groups = reg[["eid", "group"]].drop_duplicates().shape[0]
        L += ["", "## Unseen units: decoding the wheel from held-out (test) units with copied weights", "",
              f"{n_groups} held-out groups (session × region, ≥ {MIN_GROUP} units) from {reg.eid.nunique()} sessions. Medians across groups.", "",
              "| Target | Weights copied by | R² (no wheel data from hidden units) | Pearson r | R² calibrated* |", "|---|---|---|---|---|"]
        for t in TARGETS:
            for m in ("none", "position", "cofire", "cofire_pos", "profile", "profile_notiming", "upper",
                      "cnn_none", "cnn_position", "cnn_cofire", "cnn_cofire_pos", "cnn_profile", "cnn_profile_notiming", "cnn_upper"):
                x = reg[(reg.target == t) & (reg.method == m)]
                if len(x):
                    L.append(f"| {t} | {m} | {x.r2.median():.3f} | {x['corr'].median():.3f} | {x.r2_cal.median():.3f} |")
        L += ["", "*calibrated = gain and offset fitted on the other half of the test trials (uses test wheel data; comparison with the pilot only).",
              "", "### Co-firing vs brain position (paired, same held-out groups)", ""]
        tests = []
        for t in TARGETS:
            for metric in ("corr", "r2", "r2_cal"):
                p = reg[reg.target == t].pivot_table(index=["eid", "group"], columns="method", values=metric)
                for a, b in (("cofire", "position"), ("cofire", "none"), ("position", "none"), ("cofire_pos", "cofire"),
                             ("cnn_cofire", "cnn_position"), ("cnn_cofire", "cnn_none"), ("cnn_cofire_pos", "cnn_cofire"), ("cnn_cofire", "cofire"),
                             ("profile", "none"), ("profile", "position"), ("cofire", "profile"), ("profile_notiming", "profile"), ("cofire", "profile_notiming"),
                             ("cnn_profile", "cnn_none"), ("cnn_cofire", "cnn_profile")):
                    if a in p and b in p:
                        d = (p[a] - p[b]).dropna(); ses = d.groupby(level=0).mean()
                        if len(d) >= 5 and (d != 0).any():
                            tests.append(dict(target=t, metric=metric, compare=f"{a} - {b}", median_diff=d.median(), better=int((d > 0).sum()), n=len(d),
                                              p_groups=wilcoxon(d).pvalue, sessions_better=int((ses > 0).sum()), n_sessions=len(ses),
                                              p_sessions=wilcoxon(ses).pvalue if len(ses) >= 5 and (ses != 0).any() else np.nan))
        if tests:
            T = pd.DataFrame(tests); T.to_csv(out / "unseen_tests.csv", index=False)
            for r in T[T.metric.isin(["corr", "r2_cal"])].itertuples():
                L.append(f"- {r.target}, {r.metric}, {r.compare}: median {r.median_diff:+.3f}; better in {r.better}/{r.n} groups (p = {r.p_groups:.2g}); "
                         f"in {r.sessions_better}/{r.n_sessions} sessions (p = {r.p_sessions:.2g})")
        dcol = next((c for c in ("median_nn_train_um", "median_dist_to_known_um") if c in reg.columns and reg[c].notna().any()), None)
        if dcol:
            x = reg[(reg.target == "speed") & (reg.method == "cofire")].copy()
            x["distance"] = pd.cut(x[dcol], [-1, 250, 500, 1000, 2000, 1e9], labels=["<250 µm", "250–500", "500–1000", "1000–2000", ">2000"])
            g = x.groupby("distance", observed=True).agg(groups=("r2_cal", "size"), corr=("corr", "median"), r2_cal=("r2_cal", "median"))
            L += ["", f"### Co-firing score (speed) by distance from the nearest training units ({dcol})", "", "| Distance | Groups | Pearson r | R² calibrated |", "|---|---|---|---|"]
            L += [f"| {i} | {r.groups} | {r['corr']:.3f} | {r.r2_cal:.3f} |" for i, r in g.iterrows()]
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)
            for ax, t in zip(axes, ("speed", "velocity")):
                order = [m for m in ("none", "position", "cofire", "cofire_pos", "profile", "profile_notiming", "upper") if m in set(reg.method)]
                data = [reg[(reg.target == t) & (reg.method == m)]["corr"].dropna() for m in order]
                ax.boxplot(data, showfliers=False); ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels(order)
                ax.axhline(0, color="0.7", lw=.8); ax.set_title(f"Held-out units → wheel {t}"); ax.set_ylabel("Pearson r on test trials")
            fig.tight_layout(); fig.savefig(out / "unseen_methods.png", dpi=150); plt.close(fig)
        except Exception as e:
            print("(figure skipped:", e, ")")
    (out / "summary.md").write_text("\n".join(L)); print("\n".join(L)); print(f"\nSaved: {out}/summary.md, reference_scores.csv, unseen_scores.csv")


def _ladder_name(name):
    """Best guess at (anchor group, radius in um, is_control) from a distance_ladder manifest name."""
    low = name.lower()
    m = re.findall(r"(?:^|[_\-r])(\d{3,4})(?:um|_|$|\b)", low) or re.findall(r"(\d{3,4})", low)
    radius = int(m[-1]) if m else None
    control = bool(re.search(r"control|ctrl|rand|matched", low))
    group = re.sub(r"[_\-]?(r?\d{3,4}(um)?|control|ctrl|random|rand|matched)", "", low).strip("_-") or low
    return group, radius, control


def cmd_ladder(args):
    """Summarize every distance_ladder run under --root: held-out group scores by copy rule, radius and control."""
    root = Path(args.root); rows = []
    for d in sorted(p for p in root.iterdir() if (p / "unseen_scores.csv").exists()):
        cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
        name = str(cfg.get("split", d.name)).split("/")[-1]
        un = pd.read_csv(d / "unseen_scores.csv"); reg = un[un.group != "ALL"]
        if reg.empty:
            continue
        group, radius, control = _ladder_name(name)
        dcol = next((c for c in ("median_nn_train_um", "median_dist_to_known_um") if c in reg.columns), None)
        for (t, m), x in reg.groupby(["target", "method"]):
            rows.append(dict(manifest=name, anchor_group=group, radius_um=radius, control=control, target=t, method=m,
                             held_out_groups=x[["eid", "group"]].drop_duplicates().shape[0], sessions=x.eid.nunique(),
                             median_r=x["corr"].median(), median_r2_cal=x.r2_cal.median(),
                             median_dist_to_train_um=(x[dcol].median() if dcol else np.nan)))
    if not rows:
        sys.exit(f"no finished runs under {root}")
    T = pd.DataFrame(rows).sort_values(["anchor_group", "control", "radius_um", "target", "method"])
    T.to_csv(root / "ladder_summary.csv", index=False)
    L = [f"# Distance ladder: {T.manifest.nunique()} runs", "", "Median Pearson r of held-out groups (test-block trials). Control = same number of units removed at random.", ""]
    for t in ("speed", "velocity"):
        X = T[(T.target == t) & T.method.isin(["none", "position", "cofire", "upper"])].assign(radius_um=lambda d: d.radius_um.fillna(-1))
        P = X.pivot_table(index=["anchor_group", "radius_um", "control", "manifest"], columns="method", values="median_r")
        if P.empty:
            continue
        L += [f"## Wheel {t}", "", "| Anchor group | Radius (µm) | Control | Run | none | position | cofire | upper |", "|---|---|---|---|---|---|---|---|"]
        for (g, r, c, mname), v in P.iterrows():
            L.append(f"| {g} | {'' if r < 0 else int(r)} | {'yes' if c else ''} | {mname} | " + " | ".join(f"{v.get(k, np.nan):.3f}" for k in ("none", "position", "cofire", "upper")) + " |")
        L.append("")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        X = T[(T.target == "speed") & T.method.isin(["cofire", "position", "upper"]) & T.radius_um.notna()]
        if not X.empty:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for m, col in (("cofire", "#257de0"), ("position", "#f47230"), ("upper", "#5b6678")):
                for ctl, ls in ((False, "-"), (True, ":")):
                    y = X[(X.method == m) & (X.control == ctl)].groupby("radius_um").median_r.median()
                    if len(y):
                        ax.plot(y.index, y.values, ls, marker="o", color=col, lw=2, label=f"{m}{' (control)' if ctl else ''}")
            ax.set_xscale("log"); ax.set_xlabel("Radius removed around the anchor (µm)"); ax.set_ylabel("Median r, wheel speed")
            ax.set_title("Score vs distance from the training neurons"); ax.legend(fontsize=9, frameon=False); ax.grid(alpha=.3)
            fig.tight_layout(); fig.savefig(root / "ladder_speed.png", dpi=200); plt.close(fig)
    except Exception as e:
        print("(figure skipped:", e, ")")
    (root / "ladder.md").write_text("\n".join(L)); print("\n".join(L)); print(f"\nSaved: {root}/ladder_summary.csv, ladder.md, ladder_speed.png")


def cmd_predictions(args):
    """Join the per-session prediction files into one table (parquet if pyarrow is installed, and csv.gz)."""
    out = Path(args.out); files = sorted((out / "parts").glob("*.pred.csv.gz"))
    if not files:
        sys.exit(f"no prediction files in {out}/parts (run with --save-predictions)")
    D = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    D.to_csv(out / "predictions_test_trials.csv.gz", index=False)
    try:
        D.to_parquet(out / "predictions_test_trials.parquet", index=False); extra = " and .parquet"
    except Exception:
        extra = ""
    print(f"{D.eid.nunique()} sessions, {D.groupby('eid').trial_id.nunique().sum():,} test trials, {len(D):,} rows -> {out}/predictions_test_trials.csv.gz{extra}")


def cmd_regions(args):
    """Which training regions and which held-out regions carry the most wheel-velocity information, and which pairs transfer best."""
    out = Path(args.out); parts = out / "parts"
    al = [pd.read_csv(f) for f in sorted(parts.glob("*.region_alone.csv"))]; pr = [pd.read_csv(f) for f in sorted(parts.glob("*.region_pairs.csv"))]
    if not al:
        sys.exit(f"no region results in {parts} (run with --region-pairs)")
    A = pd.concat(al, ignore_index=True); A.to_csv(out / "region_alone.csv", index=False)
    L = [f"# Wheel velocity by brain region: {out}", "", "Pearson r on test-block trials (velocity). Medians across sessions; regions in at least "
         f"{args.min_sessions} sessions.", "", "## Training side: each training region decoding the wheel on its own (ridge on that region's units)", ""]
    def table(df, by, col, n_col="eid"):
        g = df.groupby(by).agg(sessions=(n_col, "nunique"), units=("n_train" if "n_train" in df else "n_test", "median"), value=(col, "median"))
        return g[g.sessions >= args.min_sessions].sort_values("value", ascending=False)
    for lvl in ("train_cosmos", "train_region"):
        g = table(A, lvl, "alone_corr"); L += [f"### By {'division (Cosmos)' if 'cosmos' in lvl else 'region (Beryl)'}", "", "| Region | Sessions | Median units | Median r |", "|---|---|---|---|"]
        L += [f"| {i} | {int(r.sessions)} | {r.units:.0f} | {r.value:.3f} |" for i, r in g.head(args.top).iterrows()] + [""]
    if pr:
        P = pd.concat(pr, ignore_index=True); P.to_csv(out / "region_pairs.csv", index=False)
        H = P.drop_duplicates(["eid", "test_region"])
        L += ["## Held-out side: how much the held-out region itself carries (upper bound: ridge on its own units with their wheel data)", ""]
        for lvl in ("test_cosmos", "test_region"):
            g = H.groupby(lvl).agg(sessions=("eid", "nunique"), units=("n_test", "median"), value=("test_upper_corr", "median"))
            g = g[g.sessions >= args.min_sessions].sort_values("value", ascending=False)
            L += [f"### By {'division (Cosmos)' if 'cosmos' in lvl else 'region (Beryl)'}", "", "| Held-out region | Sessions | Median units | Median r (upper bound) |", "|---|---|---|---|"]
            L += [f"| {i} | {int(r.sessions)} | {r.units:.0f} | {r.value:.3f} |" for i, r in g.head(args.top).iterrows()] + [""]
        L += ["## Pairs: co-firing copy from ONE training region into ONE held-out region (no wheel data from the held-out units)", ""]
        M = P.groupby(["train_cosmos", "test_cosmos"]).agg(pairs=("copy_corr", "size"), sessions=("eid", "nunique"), r=("copy_corr", "median"))
        M.to_csv(out / "region_pairs_cosmos.csv")
        g = M[M.sessions >= args.min_sessions].sort_values("r", ascending=False)
        L += ["### Divisions (Cosmos): training division → held-out division", "", "| Training | Held-out | Sessions | Pairs | Median r |", "|---|---|---|---|---|"]
        L += [f"| {a} | {b} | {int(r.sessions)} | {int(r.pairs)} | {r.r:.3f} |" for (a, b), r in g.head(args.top).iterrows()] + [""]
        B = P.groupby(["train_region", "test_region"]).agg(sessions=("eid", "nunique"), r=("copy_corr", "median"), upper=("test_upper_corr", "median"))
        g = B[B.sessions >= args.min_sessions].sort_values("r", ascending=False)
        L += ["### Regions (Beryl): training region → held-out region", "", "| Training | Held-out | Sessions | Median r | Held-out upper bound |", "|---|---|---|---|---|"]
        L += [f"| {a} | {b} | {int(r.sessions)} | {r.r:.3f} | {r.upper:.3f} |" for (a, b), r in g.head(args.top).iterrows()] + [""]
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            Mr = M.r.unstack(); Ms = M.sessions.unstack(); Mr = Mr.where(Ms >= args.min_sessions)
            fig, ax = plt.subplots(figsize=(1 + 0.75 * Mr.shape[1], 1 + 0.55 * Mr.shape[0]))
            im = ax.imshow(Mr.to_numpy(float), cmap="viridis", vmin=0, vmax=max(0.05, float(np.nanmax(Mr.to_numpy(float)))))
            ax.set_xticks(range(Mr.shape[1])); ax.set_xticklabels(Mr.columns, rotation=45, ha="right"); ax.set_yticks(range(Mr.shape[0])); ax.set_yticklabels(Mr.index)
            for i in range(Mr.shape[0]):
                for j in range(Mr.shape[1]):
                    v = Mr.iat[i, j]
                    if np.isfinite(v):
                        ax.text(j, i, f"{v:.2f}\n({int(Ms.iat[i, j])})", ha="center", va="center", fontsize=7, color="w" if v < 0.6 * np.nanmax(Mr.to_numpy(float)) else "k")
            ax.set_xlabel("Held-out division"); ax.set_ylabel("Training division (weights copied from)")
            ax.set_title("Wheel velocity, co-firing copy: median r (sessions)"); fig.colorbar(im, ax=ax, shrink=0.7)
            fig.tight_layout(); fig.savefig(out / "region_pairs_cosmos.png", dpi=150); plt.close(fig)
        except Exception as e:
            print("(figure skipped:", e, ")")
    (out / "regions.md").write_text("\n".join(L)); print("\n".join(L)); print(f"\nSaved: {out}/regions.md, region_alone.csv, region_pairs.csv, region_pairs_cosmos.csv/.png")


def cmd_pick_cnn(args):
    """From a search run (--cnn-grid wide --ref-only), keep the settings that win most often on validation trials."""
    out = Path(args.out); rows = []
    for p in sorted((out / "parts").glob("*.ref.json")):
        v = json.loads(p.read_text()).get("cnn_val_by_setting")
        if v:
            r = pd.Series(v).rank(); rows.append(pd.DataFrame(dict(setting=r.index, rank=r.values, win=(r == r.min()).values)))
    if not rows:
        sys.exit(f"no CNN search results in {out}/parts")
    T = pd.concat(rows).groupby("setting").agg(wins=("win", "sum"), mean_rank=("rank", "mean")).sort_values(["wins", "mean_rank"], ascending=[False, True])
    print(f"{len(rows)} sessions searched. Settings by wins (lowest validation error), then average rank:"); print(T.to_string())
    keep = list(T.index[:args.n]); allc = {_cfg_name(c): c for c in CNN_GRIDS["wide"] + CNN_GRIDS["full"]}
    Path(args.save).write_text(json.dumps([allc[k] for k in keep], indent=1)); T.to_csv(out / "cnn_search_table.csv")
    print(f"\nKept the top {args.n}: {keep}\nSaved to {args.save}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("inspect", cmd_inspect), ("run", cmd_run), ("summarize", cmd_summarize)):
        p = sub.add_parser(name); p.set_defaults(func=fn)
        p.add_argument("--split", default="region_kfold/fold0")
        p.add_argument("--train-qc", default="ibl_good", help="which train units to keep: all | ks2_good | ibl_good | target")
        p.add_argument("--out", default="results/fold0")
        p.add_argument("--mock", action="store_true", help="use the local mock loader (testing without EC2)")
        p.add_argument("--loader", default="direct", choices=["direct", "bwm", "mock"],
                       help="direct = read the team files ourselves (default); bwm = Rohit's /data/tools/bwm.py")
        p.add_argument("--root", default=None, help="data folder for the direct loader (default: $BWM_ROOT, /data/cache/ibl-bwm/v1, ./real_sample)")
        if name == "run":
            p.add_argument("--max-sessions", type=int, default=0, help="stop after this many sessions (0 = all)")
            p.add_argument("--delete-after", action="store_true", help="delete each session file this run downloaded once it is scored (saves disk; results are kept)")
            p.add_argument("--skip", default=None, help="text file listing sessions to leave out (one <eid> per line; text after # is ignored)")
            p.add_argument("--only", default=None, help="text file listing the sessions to run (one <eid> or <eid>.h5 per line; lines starting with # are ignored)")
            p.add_argument("--cnn", type=int, default=0, help="also train the CNN on the first N sessions")
            p.add_argument("--cnn-grid", default="full", help="CNN settings tried per session, chosen on validation trials: wide (24) | full (the pilot's 8) | small | fixed | a .json file from pick-cnn")
            p.add_argument("--features", default=None, help="per-unit firing-profile table (parquet/csv), or 'auto' = <root>/features/unit_features.parquet; adds the profile copy rules")
            p.add_argument("--feature-timing-regex", default=TIMING_REGEX, help="feature columns matching this are left out of profile_notiming")
            p.add_argument("--save-predictions", action="store_true", help="write per-bin test-trial velocity predictions (ridge, and CNN with --cnn) to parts/<eid>.pred.csv.gz")
            p.add_argument("--only-with-test", action="store_true", help="skip sessions where this split holds out no units (saves time on distance_ladder)")
            p.add_argument("--region-pairs", action="store_true", help="also decode from each training region alone, and copy from each training region to each held-out region (velocity)")
            p.add_argument("--ref-only", action="store_true", help="reference scores only (ridge, and CNN with --cnn); skip the unseen-unit part")
            p.add_argument("--cnn-backend", default="numpy", choices=["numpy", "torch"], help="torch uses a GPU if present")
            p.add_argument("--shard", default="0/1", help="k/n: process every n-th session starting at k")
            p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("ladder"); p.set_defaults(func=cmd_ladder)
    p.add_argument("--root", required=True, help="folder holding one result folder per distance_ladder run")
    p = sub.add_parser("predictions"); p.set_defaults(func=cmd_predictions)
    p.add_argument("--out", required=True)
    p = sub.add_parser("regions"); p.set_defaults(func=cmd_regions)
    p.add_argument("--out", required=True); p.add_argument("--min-sessions", type=int, default=3); p.add_argument("--top", type=int, default=15)
    p = sub.add_parser("pick-cnn"); p.set_defaults(func=cmd_pick_cnn)
    p.add_argument("--out", required=True, help="folder of the search run"); p.add_argument("--n", type=int, default=4)
    p.add_argument("--save", default="cnn_settings.json")
    args = ap.parse_args(); args.func(args)


if __name__ == "__main__":
    main()
