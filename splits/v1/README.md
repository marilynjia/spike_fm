# IBL BWM split manifests (v1)

`s3://foundation-modeling-spiking/ibl-bwm/v1/splits/v1/`

The data is stored once under `ibl-bwm/v1/sessions/`. A split is a small file saying, for every unit, what that unit does in one training run. To use a split, load its manifest, pull only the sessions it needs, and keep or mask units by role. Design rationale: the *IBL BWM Split Design* doc. The `spike_fm` GitHub repo keeps only the scripts (`splits/`); the manifests and tables live on S3 at the path above.

## Files

| Path | What it is |
| --- | --- |
| `SPLITS.json` | Index of every manifest: id, description, parameters, unit counts per role, checks, provenance |
| `units_index.parquet` | One row per unit (621,733): ids, Beryl/Cosmos region, mirrored CCF position (µm), QC flags, `is_target`, functional type |
| `regions.csv` | One row per Beryl region: counts, test eligibility, k-fold role and fold, distance-ladder group |
| `time_blocks.json` | The time-block rule shared by every split |
| `<regime>/<name>.parquet` | One manifest per training run (77 in total) |
| `ibl_splits.py` | Loader: `list_splits`, `load_split`, `session_roles`, `time_blocks`, `in_blocks` |
| `make_splits.py` | Generator that wrote everything here except `random/` and `functional/` |
| `make_splits_regionfix.py` | Generator for the region-level `random/` and `functional/` manifests (2026-12-02) |
| `functional_regions.csv` | One row per eligible test region: profile cluster, OOD fold, ID-control folds |
| `region_profiles.parquet` | Mean functional-feature vector (19 PCs) per Beryl region with ≥ 20 featurized targets |
| `verify_splits.py` | Re-checks every rule below from the files alone |
| `check_sessions.py` | Confirms every manifest key matches the session files on S3; writes `session_times.csv` (first and last spike per session) |

Each manifest has exactly one row per unit, in the same order as `units_index.parquet`:

| Column | Meaning |
| --- | --- |
| `eid`, `unit_index` | Session and row in that session's `units/` group: the key into `sessions/<eid>.h5` |
| `role` | `train`, `val`, `test` or `drop` |
| `test_group` | For val/test units: the held-out region, anchor, division, or `ood`/`id` (functional) |
| `nn_train_um` | For val/test units: distance to the nearest training target unit, CCF µm, mirrored |
| `nn_train_feat` | Functional splits only: the same distance in functional-feature PCA space, per neuron |
| `nn_train_profile` | Functional splits only: distance from the unit's region profile to the nearest training-region profile |

## Roles and time blocks

| Role | Meaning |
| --- | --- |
| `train` | Model input and training target |
| `val` | Held out. Scored for early stopping and hyperparameters only |
| `test` | Held out. Scored once at evaluation |
| `drop` | Absent from this run entirely: never an input, never a target, at training or evaluation |

Only target units can be `val` or `test`. A target is an IBL good unit (label 1) with firing rate > 1 Hz, a CCF position, and a Beryl region that is not root/void (59,846 units). Non-target units in a held-out region are `drop`, so a held-out region is unseen in every sense.

Each session is also cut in time into 5-minute blocks cycling `train, test, train, val, test`. The blocks start at the session's first spike, and 10 s is trimmed from each block edge. `ibl_splits.time_blocks` builds them; the unit features were computed the same way.

| | Train blocks | Val blocks | Test blocks |
| --- | --- | --- | --- |
| `train` units | Input and training loss | Input (context for val scoring) | Input (context for test scoring) |
| `val` units | Descriptors only (Aim 1) | Scored | Not used |
| `test` units | Descriptors only (Aim 1) | Not used | Scored |

## Quick start

```python
import h5py, numpy as np, ibl_splits as S

m = S.load_split("region_kfold/fold0")
for eid in S.sessions(m):
    roles = S.session_roles(m, eid)          # unit_index arrays per role
    with h5py.File(f"{eid}.h5") as f:        # downloaded from ibl-bwm/v1/sessions/
        t = f["spikes/times"][:]
        u = f["spikes/unit_index"][:]
    blocks = S.time_blocks(t.min(), t.max())
    train_spikes = np.isin(u, roles["train"]) & S.in_blocks(t, blocks, "train")
```

Fit normalization statistics on `train` units in train blocks only.

## Regimes

| Regime | Manifests | Held out | Answers |
| --- | --- | --- | --- |
| `random` | `seed0`–`seed4` | Whole regions drawn at random from the 116 test regions until test targets are 15% ± 0.5% of all targets; 12 val regions | Region transfer when the held-out regions are picked by chance |
| `region_kfold` | `fold0`–`fold4` | 20–26 whole Beryl regions per fold (116 test regions, each tested once); 12 val regions in every fold | Main region-transfer number with error bars |
| `region_kfold_breadth` | `fold{0-4}_keep{25,50,75}` | Same test/val as `region_kfold`, training limited to a nested, Cosmos-stratified subset of training regions | Does more region diversity help? |
| `leave_cosmos_out` | 10, one per division | A whole Cosmos division | Far extreme of region transfer (stress test) |
| `distance_ladder` | 39 | Anchor regions plus every unit within 250 / 500 / 1,000 / 2,000 µm; matched random-removal controls; `L0_intra` | Performance vs distance from training data |
| `functional` | `foldA`–`foldC` | A cluster of functionally similar regions (OOD) plus target-matched random regions (ID control); 12 val regions | Transfer to regions whose activity is unlike anything in training |

A region can be a test or val region only if it meets IBL's Brain-Wide Map rule (≥ 5 target units in each of ≥ 2 sessions), has target units from ≥ 2 mice, and has ≥ 100 target units in total: 128 of 209 IBL-eligible regions, covering all 10 Cosmos divisions. Every other region stays in training in every fold. `regions.csv` lists each region's status.

Distance-ladder groups (anchors in each group are > 2 mm apart; no run removes more than 25% of target units, see `params.pct_targets_removed_census_def`):

| Group | Anchors | Radii (µm) |
| --- | --- | --- |
| `core_PO`, `core_CA1`, `core_SCm`, `core_CP` | one each | 250, 500, 1,000 + control |
| `periph_A` | MV, MOs, PIR | 250, 500, 1,000 + control |
| `periph_B` | IP, MOp, LHA | 250, 500, 1,000 + control |
| `periph_C` | SIM, LSr, VISa | 250, 500, 1,000 + control |
| `periph_D` | IRN, EPd | 250, 500, 1,000 + control |
| `far_IRN`, `far_PIR`, `far_VISa` | one each | 2,000 + control |
| `L0_intra` | all 15 anchors, each in half its sessions | — |

A plain region holdout (radius 0) is already covered by `region_kfold`.

Random and functional splits hold out whole regions (rebuilt 2026-12-02; the earlier unit-level versions are in `splits/_archive/v1_unit_level_2026-12-02/`).

**Random:** per seed, eligible test regions are added in random order until test targets are 15% ± 0.5% of all targets (14.7–15.2% realized), the same test share as the unit-level version, so only *what* is held out changed. 17–26 regions per seed.

**Functional:** each region's profile is the mean of its featurized targets' 19-PC functional coordinates (the space behind `func_type`). The 116 test-region profiles are Ward-clustered; the cut (7 clusters) is the largest merge-height gap among 6–12 clusters. A cluster becomes an OOD fold if its quiz neurons' regions are ≥ 1.2× farther from the nearest training-region profile than a target-matched random ID control drawn from regions outside every passing OOD cluster (medians weighted by targets), and it holds between 1,000 targets and 15% of targets. OOD and ID are scored by the same model, so OOD − ID isolates functional novelty.

| Fold | OOD regions (cluster) | OOD vs ID profile distance | OOD vs ID anatomical `nn_train_um` |
| --- | --- | --- | --- |
| A | 15, mostly hindbrain (1) | 1.63 vs 1.01 | 288 vs 259 µm |
| B | 8, medullary hindbrain (3) | 2.08 vs 1.01 | 341 vs 218 µm |
| C | 9, cerebellum and midbrain (4) | 1.78 vs 0.92 | 585 vs 281 µm |

Caveats: the passing clusters are all hindbrain, cerebellum and midbrain; the cortical and thalamic clusters exceed the 15% cap. Functional and anatomical distance are correlated, so analyse `nn_train_profile` and `nn_train_um` together. At the single-neuron level (`nn_train_feat`) OOD and ID differ little: functional novelty is a property of a region's mix of neurons, not of individual neurons.

`func_type` (k-means, k = 8, on 77 calibration-block features) is still recorded in `units_index.parquet` for analysis.

To build the region-seen/unseen × function-seen/unseen 2 × 2, score a model trained on `region_kfold/foldN` and split its test units by `func_type`, or the reverse.

## Rules every loader must follow

- A unit that is not `train` must not appear in the training batch, as context or as target.
- Model selection uses `val` only. Test units are scored once.
- Mice are not held out: a test region's mouse may contribute other regions to training.
- Every regime holds out whole regions except `distance_ladder/L0_intra`, which holds out each anchor in only half its sessions as the within-region reference point.
- 14 sessions with a ~0.45 s spike/behavior clock offset are listed in `ibl-bwm/v1/tables/session_exclusions.csv`. Manifests still include them; `bwm.load_split` skips them by default.
- Probe alignment QC is applied upstream: the dataset was built from IBL's `bwm_query` (2023_12 release), which only includes insertions with resolved alignments.

## Provenance, checks and changes

`SPLITS.json → provenance` records SHA-256 hashes of the generator, `features/unit_features.parquet` and the frozen fold assignment (`census_out_v2/folds_preview.csv`, from `split_census.py`), plus the seed and library versions. These manifests are frozen, with one recorded exception: on 2026-12-02 the random and functional regimes were rebuilt to hold out whole regions (see `SPLITS.json → changes`). Every other manifest, `units_index.parquet`, `regions.csv` and `time_blocks.json` are byte-identical to the original v1; `verify_splits.py` gained checks for the new random and functional rules.

```bash
python verify_splits.py s3://foundation-modeling-spiking/ibl-bwm/v1/splits/v1 --profile bwm   # re-run all checks
python make_splits.py --features features/unit_features.parquet \
    --folds census_out_v2/folds_preview.csv --out splits/v2                     # regenerate all regimes (random/functional in the old unit-level form)
python make_splits_regionfix.py --features features/unit_features.parquet \
    --folds census_out_v2/folds_preview.csv --v1 splits/v1 --out splits/regionfix   # regenerate the region-level random/functional manifests
```

Regenerating on another machine can change the functional clusters slightly (floating point). The manifests here are the reference.
