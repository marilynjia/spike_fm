#!/bin/bash
# Per-bin test-trial predictions for every session (region_kfold/fold0): ridge and CNN, wheel velocity.
# Same split, trials, sessions and CNN settings (cnn_settings.json) as the full run; reference scores only (no held-out part).
# Output: results/region_kfold_fold0_predictions/predictions_test_trials.csv.gz (+ .parquet), one row per session x test trial x 20 ms bin:
#   eid, trial_id (row in the session's trials table), first_movement_time_s, bin, bin_start_rel_move_s,
#   true_velocity_rad_s, ridge_pred_velocity, cnn_pred_velocity
# Start inside tmux:  tmux new -s preds  ->  source /data/users/sophie/.venv/bin/activate  ->  cd /data/users/sophie/Nov_14_baseline  ->  bash run_predictions.sh
# This script does NOT stop the machine.

SPLIT="${SPLIT:-region_kfold/fold0}"
SKIP="${SKIP:-skip_sessions.txt}"
SHARDS="${SHARDS:-8}"
OUT="${OUT:-results/$(echo "$SPLIT" | tr '/' '_')_predictions}"
S3_DEST="${S3_DEST:-s3://foundation-modeling-spiking/users/sophie/nov14_baseline}"

cd "$(dirname "$0")"
[ -s cnn_settings.json ] || { echo "cnn_settings.json is missing (it comes from run_cnn.sh)"; exit 1; }
export OMP_NUM_THREADS=$(( $(nproc) / SHARDS > 0 ? $(nproc) / SHARDS : 1 ))
echo "$(date)  predictions run -> $OUT"
for k in $(seq 0 $((SHARDS - 1))); do
  python unseen_baseline.py run --split "$SPLIT" --train-qc ibl_good ${SKIP:+--skip "$SKIP"} --cnn 100000 --cnn-grid cnn_settings.json \
      --ref-only --save-predictions --shard "$k/$SHARDS" --out "$OUT" > "preds_shard$k.txt" 2>&1 &
done
wait
cat preds_shard*.txt >> preds_log.txt
python unseen_baseline.py summarize --out "$OUT" 2>&1 | tee -a preds_log.txt
python unseen_baseline.py predictions --out "$OUT" 2>&1 | tee -a preds_log.txt
aws s3 sync "$OUT" "$S3_DEST/$OUT" --exclude "parts/*" 2>&1 | tail -3
echo "$(date)  Predictions run finished. Remember to stop the instance."
