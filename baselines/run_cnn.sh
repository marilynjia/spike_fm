#!/bin/bash
# CNN baseline, all in one go (resumable: run it again and finished sessions are skipped):
#   1. Search: 24 CNN settings on the 28 sessions of subset30_sessions.txt (reference scores only), chosen on validation trials.
#   2. Pick:   keep the 4 settings that win most often  -> cnn_settings.json
#   3. Full:   every session (minus skip_sessions.txt): ridge and CNN reference scores, and the held-out region test for both
#              (copy rules: none, position, cofire, cofire_pos; plus upper bounds). Ridge does velocity and speed, the CNN velocity.
# Start inside tmux:  tmux new -s cnn   ->  source /data/users/sophie/.venv/bin/activate  ->  cd /data/users/sophie/Nov_14_baseline  ->  bash run_cnn.sh
# Detach with Ctrl+b then d. This script does NOT stop the machine: stop the instance yourself when it says "finished".

SPLIT="${SPLIT:-region_kfold/fold0}"
QC="${QC:-ibl_good}"
SHARDS="${SHARDS:-8}"                        # copies side by side (one per processor)
SKIP="${SKIP:-skip_sessions.txt}"            # sessions left out (confirmed clock problems)
SEARCH_SESSIONS="${SEARCH_SESSIONS:-subset30_sessions.txt}"
SEARCH_OUT="${SEARCH_OUT:-results/cnn_search}"
KEEP="${KEEP:-4}"                            # how many settings to keep from the search
OUT="${OUT:-results/$(echo "$SPLIT" | tr '/' '_')_v2}"
S3_DEST="${S3_DEST:-s3://foundation-modeling-spiking/users/sophie/nov14_baseline}"

cd "$(dirname "$0")"
export OMP_NUM_THREADS=$(( $(nproc) / SHARDS > 0 ? $(nproc) / SHARDS : 1 ))

shards () {   # run unseen_baseline.py on all shards in parallel; $1 = log name, rest = arguments
  local log=$1; shift
  for k in $(seq 0 $((SHARDS - 1))); do
    python unseen_baseline.py run --split "$SPLIT" --train-qc "$QC" ${SKIP:+--skip "$SKIP"} --shard "$k/$SHARDS" "$@" > "${log}_shard$k.txt" 2>&1 &
  done
  wait
  cat ${log}_shard*.txt >> "${log}.txt"
}

echo "$(date)  1/3 CNN setting search on $SEARCH_SESSIONS"
shards cnn_search --only "$SEARCH_SESSIONS" --cnn 100000 --cnn-grid wide --ref-only --out "$SEARCH_OUT"
python unseen_baseline.py pick-cnn --out "$SEARCH_OUT" --n "$KEEP" --save cnn_settings.json 2>&1 | tee -a cnn_search.txt
[ -s cnn_settings.json ] || { echo "No cnn_settings.json: the search failed. See cnn_search_shard*.txt"; exit 1; }

echo "$(date)  2/3 full run with the chosen settings"
shards cnn_full --cnn 100000 --cnn-grid cnn_settings.json --out "$OUT"

echo "$(date)  3/3 summary and upload"
python unseen_baseline.py summarize --out "$OUT" 2>&1 | tee -a cnn_full.txt
aws s3 sync . "$S3_DEST" --exclude ".venv/*" --exclude "__pycache__/*" --exclude "real_sample/*" --exclude "_stage*" --exclude "mac_root/*" --exclude "local_test/*" 2>&1 | tail -3
echo "$(date)  CNN run finished. Remember to stop the instance."
