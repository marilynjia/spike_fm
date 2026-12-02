# Held-out-region splits

Code for loading the IBL Brain-Wide Map with a train/val/test split applied. Every split answers one question: **can the model handle a brain region it never trained on?** So every split hides whole regions (one exception, `L0_intra`, is noted below).

The data and split files live on S3, not in this repo:

```
s3://foundation-modeling-spiking/ibl-bwm/v1/
├── sessions/<eid>.h5      spikes, trials, behavior (459 sessions, ~320 GB)
├── tables/                units, probes, sessions, session_exclusions.csv
└── splits/v1/             SPLITS.json, units_index.parquet, <regime>/<name>.parquet (77 splits)
```

## Files in this folder

| File | Purpose |
| --- | --- |
| `bwm.py` | The loader. `load_split(...)`, `python -m bwm list`, `python -m bwm fetch` |
| `ibl_splits.py` | Reads split files and builds time blocks; `bwm.py` imports the copy in the S3 cache |
| `make_splits.py` | Generated the original v1 splits |
| `make_splits_regionfix.py` | Regenerates the region-level `random` and `functional` splits |
| `verify_splits.py` | Re-checks every split's rules from the files alone |
| `session_exclusions.csv` | 14 sessions skipped by default (spike times ~0.45 s off from behavior) |

## Quick start (EC2)

```bash
source /data/users/<you>/.venv/bin/activate        # sets PYTHONPATH=/data/tools
python -m bwm list                                  # every split
python -m bwm fetch region_kfold/fold0 --dry-run    # how much would download
```

```python
from bwm import load_split

split = load_split("region_kfold/fold0")    # train_qc="all" by default
for s in split:                             # one session at a time
    times, units = s.train()                # train units, train blocks
    times, units = s.context("test")        # model input when scoring test
    times, units = s.targets("test")        # what gets scored
```

Each file is **one training run**. Never combine files: they give the same units different roles.

## How a split works

```mermaid
flowchart LR
    A[(S3)] -->|downloaded on first use| B[(EC2 cache<br/>/data/cache/ibl-bwm/v1)]
    B --> C["load_split(id)"]
    C --> D["remove drop units<br/>and excluded sessions;<br/>train_qc on train units only"]
    D --> E["for s in split:<br/>one session"]
    E --> F["s.train()<br/>s.context(role)<br/>s.targets(role)"]
```

**Units.** A split file lists all 621,733 units, each with a role: `train`, `val`, `test` or `drop`. Only *targets* can be val or test: IBL-good units (label 1) firing > 1 Hz with a known region (59,846 units). Other units in a hidden region are `drop`, so the region is unseen in every sense.

**Time.** Each session is also cut into 5-minute blocks, with 10 s trimmed from each edge:

```
time ──▶ | train | test | train | val | test | train | test | train | val | test | ...
```

Units and blocks combine like this:

| | Train blocks | Val blocks | Test blocks |
| --- | --- | --- | --- |
| `train` units | `s.train()`: training | `s.context("val")`: input | `s.context("test")`: input |
| `val` units | `s.descriptor_spikes("val")`: descriptors only | `s.targets("val")`: scored | not used |
| `test` units | `s.descriptor_spikes("test")`: descriptors only | not used | `s.targets("test")`: scored |

`train_qc` (`"all"`, `"ibl_good"`, `"ks2_good"`, `"target"`) filters train units only. Val and test units are fixed by the split.

## The splits

128 regions qualify to be quizzed (≥ 100 target units, ≥ 2 mice, ≥ 5 targets in each of ≥ 2 sessions): 116 test regions and 12 validation regions, the same 12 in every split. All other regions always train.

| Regime | Files | What training never sees | Question |
| --- | --- | --- | --- |
| `random` | `seed0`–`seed4` | Whole regions picked at random, until 15% (±0.5%) of targets are test; 17–26 regions | Baseline region transfer |
| `region_kfold` | `fold0`–`fold4` | 20–26 regions per fold; every test region is tested once | **Main result** |
| `region_kfold_breadth` | `fold{0-4}_keep{25,50,75}` | Same test set as the k-fold, trained on 25/50/75% of the other regions | Does region diversity help? |
| `leave_cosmos_out` | one per division (10) | A whole brain division, e.g. all of thalamus | Hardest transfer |
| `distance_ladder` | 39 | An anchor region plus every unit within 250–2,000 µm, with matched random-removal controls | Does performance fall with distance? |
| `functional` | `foldA`–`foldC` | A cluster of regions with unusual activity (OOD) plus matched ordinary regions (ID) | Transfer to new kinds of activity |

Notes:
- **Exception:** `distance_ladder/L0_intra` hides each anchor region in only half its sessions. It's the within-region reference point.
- **Distances stored per held-out unit:** `nn_train_um` is the distance to the nearest training unit in µm. Functional splits also store `nn_train_profile`, the distance from the unit's region activity profile to the nearest training region's profile.
- **Functional caveat:** all three OOD folds are hindbrain, cerebellum and midbrain regions, so functional and anatomical distance overlap. Analyze both together.
- **Excluded sessions:** split files still include the 14 sessions in `session_exclusions.csv`; `load_split` skips them unless `include_excluded=True`.

## Checking and regenerating

```bash
python verify_splits.py /data/cache/ibl-bwm/v1/splits/v1
```
This should print `77 manifests … all checks passed`.

Splits are frozen. The one change so far: on 2026-12-02 the `random` and `functional` splits were rebuilt to hide whole regions. The old neuron-level versions are archived under `splits/_archive/` on S3. To regenerate them, run from the project data folder:

```bash
python make_splits.py --features features/unit_features.parquet \
    --folds census_out_v2/folds_preview.csv --out splits/v2
python make_splits_regionfix.py --features features/unit_features.parquet \
    --folds census_out_v2/folds_preview.csv --v1 splits/v1 --out splits/regionfix
```

The first command rebuilds every regime, but `random` and `functional` in their old neuron-level form. The second rebuilds the current region-level versions of those two.

After changing splits on S3, refresh the EC2 cache by hand. `bwm.py` only downloads split files when the cache has none.

```bash
aws s3 sync s3://foundation-modeling-spiking/ibl-bwm/v1/splits/v1 /data/cache/ibl-bwm/v1/splits/v1 --delete
```
