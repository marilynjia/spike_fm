# Wheel-decoding baselines (ridge and CNN) on the IBL Brain-Wide Map team splits

Per-session ridge and CNN decoders of wheel velocity, scored on the team's `region_kfold/fold0` split, plus the
held-out-region test (copying decoder weights to never-seen neurons by co-firing or brain position).
Full methods: [BASELINE_METHODS_for_POYO.md](BASELINE_METHODS_for_POYO.md).

## Files

| File | What it does |
|---|---|
| `unseen_baseline.py` | The pipeline: data shaping, ridge, CNN, copy rules, scoring (`run`), summaries (`summarize`, `pick-cnn`, `predictions`) |
| `direct_loader.py` | Reads the team session files (`sessions/<eid>.h5`) and split manifests; time blocks identical to `ibl_splits.time_blocks` |
| `cnn_numpy.py` | The CNN used for all results (numpy) |
| `cnn_torch.py` | Same CNN in PyTorch (`--cnn-backend torch`; not used for the reported results) |
| `run_full.sh` | Ridge on every session: reference score + held-out regions |
| `run_cnn.sh` | CNN: 24-setting search on 28 sessions, keep the top 4, then every session (ridge + CNN, reference + held-out regions) |
| `run_predictions.sh` | Per-bin test-trial predictions (ridge and CNN) for every session |
| `skip_sessions.txt` | 2 sessions left out (spike/wheel clock offset) |
| `subset30_sessions.txt` | The 30 randomly drawn sessions used for the CNN settings search |
| `cnn_settings.json` | The 4 CNN settings kept by the search (used by `run_predictions.sh`) |

## Setup (EC2)

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install numpy pandas pyarrow h5py boto3 scipy matplotlib
```
Data: `/data/cache/ibl-bwm/v1/` (`sessions/`, `splits/v1/`), or set `BWM_ROOT`. Missing files are downloaded from
`s3://foundation-modeling-spiking/ibl-bwm/v1/` (needs AWS access).

## Rerun on all sessions

Run inside `tmux` (each is resumable: run it again and finished sessions are skipped). None of the scripts stop the machine.

```bash
SHARDS=8 bash run_full.sh          # ridge             -> results/region_kfold_fold0/          (~35 min, 8 CPUs)
bash run_cnn.sh                    # CNN search + full -> results/cnn_search/, results/region_kfold_fold0_v2/  (~4-5 h)
bash run_predictions.sh            # per-bin predictions -> results/region_kfold_fold0_predictions/  (~1-1.5 h)
```

To rerun the full CNN with the saved settings instead of searching again:
```bash
for k in 0 1 2 3 4 5 6 7; do
  python unseen_baseline.py run --split region_kfold/fold0 --skip skip_sessions.txt --cnn 100000 \
      --cnn-grid cnn_settings.json --shard $k/8 --out results/region_kfold_fold0_v2 > log_$k.txt 2>&1 &
done; wait
python unseen_baseline.py summarize --out results/region_kfold_fold0_v2
```
Another split: `SPLIT=<regime>/<name> bash run_full.sh`. Training-neuron standard: `QC=ibl_good|target|all`.

## Expected results (region_kfold/fold0, 451 scored sessions)

- Velocity R², all training neurons known: CNN median 0.322, ridge 0.268.
- Held-out regions (383 groups), Pearson r: co-firing 0.32 (speed) / 0.10 (velocity) vs brain position 0.07 / 0.01.
