"""Unit identity features for POYO's unit encoder, computed for one split.

Every feature uses TRAIN-BLOCK spikes only for every unit, held-out units included. 

Spike-train statistics
    log firing rate      log1p(spikes per second of train-block time)
    ISI CV               std / mean of inter-spike intervals, within blocks only
    refractory fraction  fraction of ISIs shorter than 2 ms
    autocorrelogram      log1p of spike counts at lags (0, 1], (1, 2], ..., (49, 50] ms,
                         divided by the Poisson expectation for the unit's rate (after NeuroLens 2026)

Waveform (peak channel of units.waveform, 40 channels x 128 samples at 30 kHz, in volts)
    log amplitude        log1p(peak-to-peak in microvolts), primarily encoding distance to the probe
    trough-to-peak       ms from the trough to the following peak, encoding spike width
    peak fraction        peak / (peak + |trough|), clipped to [0, 1]
    spatial spread       number of channels with at least half the max peak-to-peak
    shape                peak-channel trace / max |value|, averaged over sample pairs (128 -> 64)

Population cross-correlogram (train blocks)
    Spike-triggered population rate (Okun et al. 2015, extended to a full correlogram):
    for each spike of unit n, count spikes of the session's TRAIN units (n excluded) at lags in
    log-spaced bins over -128 .. +128 ms, divide by the count expected if they were independent,
    then log1p. Positive lags: the population fires after unit n.
    Bins (ms): (-128,-64], (-64,-32], ..., (-2,-1], (-1,0], (0,1], (1,2], ..., (64,128]  -> 16 values.
    Fine bins near 0 capture synchrony; wide bins capture slow co-modulation.
    The population never contains held-out units.

Anatomy (optional, default = False)
    x, y, z as stored in units (check their units and mirroring before using).

Normalization: every column except anatomy is z-scored with the mean and SD of the TRAIN units
(role 1 in data.units.role__<split>), then applied to all units. Row 0 (padding) stays zero.
"""

import sys
from pathlib import Path

import numpy as np

ACG_BIN = 0.001  # s
ACG_BINS = 50
REFRACTORY = 0.002  # s
NUM_SPIKE_FEATURES = 3 + ACG_BINS

WAVEFORM_RATE = 30000  # Hz
NUM_WAVEFORM_FEATURES = 4 + 64

_POS_EDGES_MS = (1, 2, 4, 8, 16, 32, 64, 128)
CCG_EDGES = np.array([-e for e in _POS_EDGES_MS[::-1]] + [0] + list(_POS_EDGES_MS)) / 1e3  # s
NUM_COUPLING_FEATURES = len(CCG_EDGES) - 1  # 16

NUM_ANATOMY_FEATURES = 3

ROLE_TRAIN, ROLE_VAL, ROLE_TEST = 1, 2, 3


def _ibl_splits(splits_dir):
    """Import and return ibl_splits from splits_dir."""
    sys.path.insert(0, str(splits_dir))
    import ibl_splits
    return ibl_splits


def num_features(waveforms=True, coupling=True, anatomy=False):
    n = NUM_SPIKE_FEATURES
    n += NUM_WAVEFORM_FEATURES if waveforms else 0
    n += NUM_COUPLING_FEATURES if coupling else 0
    n += (NUM_ANATOMY_FEATURES if anatomy else 0)
    return n


def train_blocks(S, t0, t1):
    """(start, end) arrays of the session's train blocks, from ibl_splits.time_blocks."""
    b = S.time_blocks(t0, t1)
    b = b[b["role"] == "train"]
    return b["start"].to_numpy(np.float64), b["end"].to_numpy(np.float64)


def block_index(times, start, end):
    """Return a train block containing each time, or -1."""
    i = np.searchsorted(start, times, side="right") - 1
    ok = i >= 0
    ok[ok] = times[ok] < end[i[ok]]
    return np.where(ok, i, -1)


def _isi_stats(times, block):
    """ISI LV and refractory fraction, from ISIs inside a single time block."""
    isi = np.diff(times)
    same = block[1:] == block[:-1]            # ISI lies inside one block
    a, b = isi[:-1], isi[1:]                  # adjacent ISI pairs
    pair = same[:-1] & same[1:]               # both ISIs of the pair inside one block
    a, b = a[pair], b[pair]
        
    inside = isi[same]
    refractory = float((inside < REFRACTORY).mean()) if len(inside) else 0.0
    ok = (a + b) > 0                      # drop pairs of zero ISIs (duplicate spike times)
    a, b = a[ok], b[ok]
    if len(a) < 2:
        return 1.0, refractory                # LV 1 = Poisson, the neutral value
    lv = np.mean(3 * (a - b) ** 2 / (a + b) ** 2)
    return float(lv), refractory


def _autocorrelogram(times, rate):
    """Spike counts at lags (0, 1], ..., (49, 50] ms, divided by the Poisson expectation.
    """
    if len(times) < 2 or rate == 0:
        return np.zeros(ACG_BINS)
    edges = np.arange(ACG_BINS + 1) * ACG_BIN
    cumulative = np.array(
        [np.searchsorted(times, times + e, side="right").sum() for e in edges],
        dtype=np.float64,
    )
    counts = np.diff(cumulative)  # pairs (i, j), j after i, t_j - t_i in each bin
    expected = len(times) * rate * ACG_BIN
    return counts / expected


def spike_features(times, block, duration):
    """(NUM_SPIKE_FEATURES,) from one unit's sorted train-block spike times."""
    rate = len(times) / duration
    cv, refractory = _isi_stats(times, block)
    acg = _autocorrelogram(times, rate)
    return np.concatenate([[np.log1p(rate), cv, refractory], np.log1p(acg)])


def waveform_features(waveform):
    """(NUM_WAVEFORM_FEATURES,) from one mean waveform (channels, samples), in volts."""
    w = np.nan_to_num(waveform)  # channels past the probe edge are NaN
    ptp = w.max(1) - w.min(1)
    amplitude = ptp.max()
    if amplitude == 0:
        return np.zeros(NUM_WAVEFORM_FEATURES)

    trace = w[ptp.argmax()]
    trough = trace.argmin()
    peak = trough + trace[trough:].argmax()
    trough_to_peak = (peak - trough) / WAVEFORM_RATE * 1e3
    peak_fraction = np.clip(trace[peak] / (trace[peak] + abs(trace[trough]) + 1e-12), 0.0, 1.0)
    spread = (ptp >= 0.5 * amplitude).sum()
    shape = (trace / np.abs(trace).max()).reshape(-1, 2).mean(1)
    scalars = [np.log1p(amplitude * 1e6), trough_to_peak, peak_fraction, spread]
    return np.concatenate([scalars, shape])


def _pair_counts(trigger, target):
    """Counts of target spikes at lag bins CCG_EDGES after each trigger spike (both sorted).
    Bins are (e_k, e_k+1]. Pairs across a block gap need lags of 20 s or more, so none occur.
    """
    cumulative = np.array([np.searchsorted(target, trigger + e, side="right").sum() for e in CCG_EDGES], dtype=np.float64)
    return np.diff(cumulative)


def coupling_features(times, unit_index, n_units, is_train, duration):
    """Population crosscorrelogram (n_units, NUM_COUPLING_FEATURES)
    Compute a crosscorrelogram between each unit and the other training units in the session, pooled.
    
    times, unit_index: train-block spikes of the session (all units)
    is_train: bool (n_units,), the population P, which does not contain held-out units
    duration: total train-block time (s) for the expected counts
    """
    out = np.zeros((n_units, NUM_COUPLING_FEATURES))
    pop = np.sort(times[is_train[unit_index]])
    if len(pop) == 0:
        return out
    widths = np.diff(CCG_EDGES)
    for n in range(n_units):
        own = np.sort(times[unit_index == n])
        if len(own) == 0:
            continue
        counts = _pair_counts(own, pop)
        n_pop = len(pop)
        if is_train[n]:  # remove the unit's own spikes from its population
            counts -= _pair_counts(own, own)
            n_pop -= len(own)
        if n_pop <= 0:
            continue
        expected = len(own) * (n_pop / duration) * widths
        out[n] = np.log1p(np.maximum(counts, 0) / expected)
    return out


def session_features(data, split_id, t0, t1, S, waveforms=True, coupling=True, anatomy=False):
    """(features (n_units, F), roles (n_units,)) for one recording and one split."""
    attr = "role__" + split_id.replace("/", "__")
    if not hasattr(data.units, attr):
        raise ValueError(f"{data.session.id}: no units.{attr}; run add_splits --manifest {split_id}")
    roles = np.asarray(getattr(data.units, attr)[:], dtype=np.int8)
    n_units = len(roles)

    start, end = train_blocks(S, t0, t1)
    duration = float((end - start).sum())
    times = np.asarray(data.spikes.timestamps[:], dtype=np.float64)
    unit_index = np.asarray(data.spikes.unit_index[:], dtype=np.int64)
    block = block_index(times, start, end)
    keep = block >= 0  # train blocks only, for every unit
    times, unit_index, block = times[keep], unit_index[keep], block[keep]

    parts = []
    order = np.lexsort((times, unit_index))  # by unit, then time
    bounds = np.searchsorted(unit_index[order], np.arange(n_units + 1))
    spk = np.zeros((n_units, NUM_SPIKE_FEATURES))
    for i in range(n_units):
        sel = order[bounds[i] : bounds[i + 1]]
        spk[i] = spike_features(times[sel], block[sel], duration)
    parts.append(spk)

    if waveforms:
        if not hasattr(data.units, "waveform"):
            raise ValueError(f"{data.session.id} has no units.waveform; reconvert with --aws-root")
        wf = np.asarray(data.units.waveform[:])
        parts.append(np.stack([waveform_features(w) for w in wf]))

    if coupling:
        parts.append(coupling_features(times, unit_index, n_units, roles == ROLE_TRAIN, duration))

    if anatomy:
        parts.append(np.stack([np.asarray(getattr(data.units, k)[:], dtype=np.float64)
                               for k in "xyz"], 1))

    return np.concatenate(parts, 1).astype(np.float32), roles


def build_feature_table(dataset, vocab, split_id, session_times, splits_dir="splits/v1",
                        coupling=True, waveforms=True, anatomy=False):
    """Build feature table for the unit encoder.
    row vocab[unit_id] holds the unit's features.

    Input:
        dataset: a torch_brain Dataset of spiking data
        vocab: dict unit_id -> row (POYO's model.unit_emb.vocab). It must contain the held-out
            (val/test) units, or they cannot be embedded at evaluation.
        split_id: manifest id, e.g. "region_kfold/fold0" (needs units.role__<split> in the h5).
        session_times: dict eid -> (t0, t1), first and last spike time of the RAW session
        splits_dir: the folder holding ibl_splits.py.

    Output: (len(vocab), num_features) float32.
    All columns are z-scored, except anatomical coordinates if present.
    """
    S = _ibl_splits(splits_dir)
    F = num_features(waveforms, coupling, anatomy)
    n_z = F - (NUM_ANATOMY_FEATURES if anatomy else 0)
    table = np.zeros((len(vocab), F), dtype=np.float32)
    filled = np.zeros(len(vocab), dtype=bool)
    train_row = np.zeros(len(vocab), dtype=bool)
    missing_heldout = 0

    for rid in dataset.recording_ids:
        data = dataset.get_recording(rid)
        eid = str(data.session.id)
        if eid not in session_times:
            raise KeyError(f"{eid} not in session_times")
        feats, roles = session_features(data, split_id, *session_times[eid], S,
                                        waveforms, coupling, anatomy)
        for i, uid in enumerate(data.units.id.tolist()):
            if uid not in vocab:
                missing_heldout += int(roles[i] in (ROLE_VAL, ROLE_TEST))
                continue
            row = vocab[uid]
            table[row] = feats[i]
            filled[row] = True
            train_row[row] = roles[i] == ROLE_TRAIN

    if missing_heldout:
        print(f"warning: {missing_heldout} val/test units are not in the vocab and get no features; "
              f"build the vocab from every non-drop unit")
    if not train_row.any():
        raise ValueError(f"no train units of {split_id} in the vocab")

    # z-score with TRAIN-unit statistics only, then apply to every filled row
    mu = table[train_row, :n_z].mean(0)
    sd = table[train_row, :n_z].std(0) + 1e-6
    table[filled, :n_z] = (table[filled, :n_z] - mu) / sd
    return table
