# Wheel-decoding baselines on region_kfold/fold0: methods, for comparing POYO

Written for Marilyn, so POYO can be run and scored on exactly the same data as the ridge and CNN baselines.
Code: `Nov_14_baseline/unseen_baseline.py` (with `direct_loader.py`, `cnn_numpy.py`); results in
`results/region_kfold_fold0_v2/` (scores) and `results/region_kfold_fold0_predictions/` (per-bin predictions).

**The easiest way to match: use the test trials in `predictions_test_trials.csv.gz`.** It lists every scored
(session, trial) with its first-movement time, the 60 target bins, the true wheel velocity and both baselines'
predictions. Scoring POYO on those rows with the metric in section 7 gives a like-for-like comparison.

---

## 1. Data

- Team session files: `s3://foundation-modeling-spiking/ibl-bwm/v1/sessions/<eid>.h5` (on EC2: `/data/cache/ibl-bwm/v1/sessions/`).
  Used: `spikes/times`, `spikes/unit_index`, `trials/*` (incl. `firstMovement_times`, `stimOn_times`, `bwm_mask`), `wheel/timestamps`, `wheel/position`.
- Split: `splits/v1/region_kfold/fold0.parquet` + `splits/v1/units_index.parquet` (same row order, checked on load).
- No spike sorting or other preprocessing was redone; spikes are used as stored.

## 2. Sessions

- Every session in fold0 that has `train` units: 458.
- **Left out (2): spike and wheel clocks out of step** (`skip_sessions.txt`):
  `a7eba2cf-427f-4df9-879b-e53e962eae18`, `5ae68c54-2897-4d3a-8120-426150704385`.
  Signs: population firing changes most +0.40 s and +0.64 s after first movement (healthy sessions: median −0.04 s), and wheel velocity cannot be decoded (R² ≈ 0).
  **We recommend POYO leaves these out too.**
- **Run but not scored (5):** fewer than 5 known units, or fewer than 30 train / 10 test trials.
- **Scored: 451 sessions.**
- 15 more sessions show the same late-firing + R² ≈ 0 pattern but are **unconfirmed and kept in** (list: deck appendix / `suspects.json`).

## 3. Units (QC)

| Role | Rule | Used for |
|---|---|---|
| **Training ("known") units** | manifest `role == "train"` **and** IBL good (`is_good`, IBL label 1). Not required to be "target" (so > 1 Hz, CCF position and region are not required for training units). | Decoder input |
| **Test ("held-out") units** | manifest `role == "test"`, unchanged. By the split's definition these are **target** units: IBL good, > 1 Hz, CCF position, Beryl region not root/void. Non-target units in a held-out region are `drop`. | Held-out region test (section 8) |
| `val` units | manifest `role == "val"` | **Not used** by the baselines (neither as input nor scored). Settings were chosen on validation-block *trials* of the training units instead. |
| `drop` | — | Never used |

Held-out units are grouped by the manifest's `test_group` (held-out region) within each session; groups with **≥ 5 units** are scored: **383 groups in 251 sessions**.

## 4. Time split (blocks)

Identical to Rohit's `ibl_splits.time_blocks` (same code):

- From the session's first spike (in the session file), 300 s blocks cycling **train, test, train, val, test**.
- **10 s trimmed** from both edges of every block; the last block ends at the last spike.

## 5. Trials

A trial is used only if **all** of these hold:

1. It has a finite `firstMovement_times` and passes IBL's Brain-Wide Map trial selection (`trials/bwm_mask`).
2. Reaction time (first movement − stimulus on) is **0.08–2.0 s**.
3. Its **whole window, first movement −0.4 s to +1.0 s**, lies inside the usable part of **one** block. The trial takes that block's role (train / val / test). Trials crossing a block edge or in a trimmed gap are not used.
4. Its wheel trace covers the full target window.

Fallback (never triggered in this run): if a session has < 5 validation trials, 20% of its training trials become validation trials.

Totals over the 456 run sessions: 77,303 train, 33,131 validation, 69,970 test trials (69,444 in the 451 scored sessions). Per-session counts: `fold0_train_val_test_split.xlsx`.

## 6. Inputs and targets

- **Time grid:** 20 ms bins. **Target window:** −0.20 to +1.00 s around first movement = **60 bins** per trial (bin *b* starts at −0.20 + 0.02·*b* s).
- **Spike input:** for each target bin, spike counts of the training units in that bin **plus the 10 bins before it** (220 ms of history), so each trial uses spikes from −0.40 to +1.00 s.
- **Normalisation:** each unit's counts are z-scored with the mean and SD of its 20 ms counts over **all train-block time** (not just trials).
- **Which spikes:** training: train units in train blocks; model selection: train units in val blocks; scoring: train units in test blocks.
- **Wheel velocity (target):** `wheel/position` linearly resampled to 1 kHz, 8th-order Butterworth low-pass at 20 Hz applied forward-backward, differentiated (rad/s), then averaged within each 20 ms bin. Signed. **Speed** = |velocity| (ridge only).

## 7. Models and scoring

**One model per session** (no sharing across sessions).

- **Ridge:** linear on the 11 × N z-scored inputs plus intercept. Penalty chosen from 10⁰ … 10⁷ by R² on validation trials, separately for velocity and speed.
- **CNN (velocity only):** Conv1d(N → W, kernel 3) → ReLU → Conv1d(W → W, kernel 3) → ReLU → flatten → linear. Target standardised with training mean/SD. AdamW, batch 256, up to 40 epochs, early stopping on validation MSE (patience 7), best epoch kept, seed 0.
  Settings: a 24-setting search (width 16/32/64/128 × learning rate 1e-3/3e-4 × weight decay 1e-2/1e-3/1e-4) on 28 random sessions; the 4 that won most often were kept — (32, 1e-3, 1e-2), (128, 1e-3, 1e-3), (128, 1e-3, 1e-4), (64, 1e-3, 1e-2) — and each session picks the best of those 4 by validation MSE.
- **Score:** R² on **test-block trials**, pooled over all bins and trials of a session: 1 − Σ(y − ŷ)² / Σ(y − ȳ)², ȳ = mean over those test bins. Reported as the **median across sessions**. Pearson r is also reported.

| Reference (all training units known), velocity R² | Median | Mean |
|---|---|---|
| CNN | 0.322 | 0.276 |
| Ridge | 0.268 | 0.246 |
| Always guess the training mean | −0.005 | −0.013 |

CNN better than ridge in 301 / 451 sessions (paired Wilcoxon p ≈ 2 × 10⁻¹⁷).

## 8. Held-out regions: copy rules

**Goal:** decode the wheel from a held-out region's units, which the decoder never trained on, **without using their wheel data**. Each held-out unit gets decoder weights *borrowed* from the training units; the held-out units then decode the wheel on their own, on test-block trials.

**Steps for every held-out group:**

1. Fit the decoder (ridge, or the CNN for the CNN version) on the training units as in section 7.
2. For each held-out unit *i*, build a borrowing table A[i, j] over training units *j* (rows sum to 1 in absolute value) using one of the rules below.
   - **Ridge:** unit *i*'s weights = Σⱼ A[i, j] × (training unit *j*'s 11 weights).
   - **CNN:** equivalently, a stand-in input for each training unit *j* is built from the held-out units (Σᵢ A[i, j] × held-out unit *i*), each stand-in is put on the scale the CNN was trained on (mean 0, SD 1 over train-block time), and the trained CNN is run unchanged.
3. Held-out units' inputs are z-scored with their **own** train-block statistics.
4. **Size fix (no wheel data):** the raw prediction is standardised using the held-out units' predictions on *training-block* trials, then rescaled to the mean and SD of the training units' own predictions on validation trials.
5. Score on test-block trials (R², Pearson r).

**The rules:**

| Rule | Borrowing table A[i, j] |
|---|---|
| **None** (baseline) | 1/N for every training unit: all held-out units get the average weights; nothing about the unit is used |
| **Brain position** | 1/10 for the **10 training units nearest** to unit *i* in the brain (straight-line distance between CCF x, y, z in µm, as given in `units_index`, which mirrors positions to one hemisphere); 0 otherwise |
| **Co-firing** | Cᵢⱼ / Σⱼ|Cᵢⱼ|, over **all** training units, where Cᵢⱼ = correlation between unit *i*'s and unit *j*'s 20 ms spike counts over **all train-block time**. The sign is kept: units that fire in opposition contribute with flipped sign |
| **Co-firing + position** | Cᵢⱼ × 2^(−dᵢⱼ / median_j dᵢⱼ), normalised the same way (a training unit at unit *i*'s median distance counts half as much as one right next to it) |
| **Upper bound** (not a copy rule) | Ridge trained directly on the held-out units **with their wheel data** (training trials; penalty chosen on a random 20% of training trials). It shows how much those units carry, not what a new region allows |

**What the held-out units' data is used for:** their **spikes in train blocks** (co-firing, normalisation, size fix) and their **spikes in test blocks** (the input being scored). Their **wheel data is never used**, except by the labelled upper bound. Spikes from val or test blocks are never used to build the borrowing table.

### How the co-firing rule was chosen (10-session pilot)

The rule was settled on a pilot (10 public IBL sessions, one per mouse; 39 regions in 8 sessions, each hidden in turn; wheel speed, R² after a 2-number scale fix):

| Similarity used to pick the units to borrow from | Score |
|---|---|
| Brain position (10 nearest) | 0.02 |
| Firing summaries with no movement timing (rate, variability, burstiness, persistence, population coupling) | 0.05 |
| Firing profile around movement start | 0.13 (**rejected**: the profile itself encodes when the movement happens, which leaks the answer) |
| Co-firing, 10 most correlated units | 0.154 |
| Co-firing, 10 most correlated by size of correlation, opposite ones sign-flipped | 0.172 |
| **Co-firing, all units weighted by correlation, sign kept (chosen)** | 0.171 |
| Upper bound | 0.25 |

We chose **all units weighted by co-firing, sign kept**: it scored as well as the best top-10 version without an arbitrary cut-off (no "10"), uses every training unit, needs only spikes recorded at the same time, and uses no movement timing. Brain position kept the pilot's 10-nearest rule, the same number of units every top-10 rule in the pilot used. In the pilot, removing the training units nearest the held-out region (cut-offs of 0.25, 0.5 and 1 mm) changed scores very little compared with removing the same number at random, a first hint that nearness in the brain carries little of this information.

### Fold0 results (median over 383 held-out groups, Pearson r)

| Rule | Speed, ridge | Velocity, ridge | Velocity, CNN |
|---|---|---|---|
| None | 0.10 | 0.01 | 0.01 |
| Brain position | 0.07 | 0.01 | 0.01 |
| **Co-firing** | **0.32** | **0.10** | **0.08** |
| Co-firing + position | 0.32 | 0.10 | 0.09 |
| Upper bound | 0.44 | 0.21 | 0.22 |

Co-firing beats brain position in 364 / 383 groups for speed and 307 / 383 for velocity. Adding position to co-firing does not help.

## 9. Checklist for a like-for-like POYO comparison

- [ ] Same 451 sessions (drop the 2 clock-problem sessions; the 5 thin sessions are not scored).
- [ ] Training units = `role == "train"` and IBL good; held-out units = `role == "test"`; `val` units unused (or report whether POYO uses them).
- [ ] Same time blocks and trial rule (section 5): easiest is to score only the (eid, trial_id) rows in `predictions_test_trials.csv.gz`.
- [ ] Same 60 bins (−0.20 to +1.00 s around first movement) and the same wheel velocity (column `true_velocity_rad_s`).
- [ ] Same metric: R² pooled over a session's test bins, median across sessions; Pearson r for held-out regions.
- [ ] Held-out regions: the held-out units' wheel data must not be used; their train-block spikes may be (as the baselines do).
- [ ] If POYO is scored over all test-block time instead of movement windows, tell me and I will rescore the baselines the same way.
