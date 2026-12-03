#!/bin/bash
# Full run on EC2: baselines on one split file, summary, upload to S3. The machine stays on: stop it yourself afterwards.
# Start it inside tmux:   tmux new -s baseline     then     bash run_full.sh
# Detach with Ctrl+b then d. Reattach later with: tmux attach -t baseline
#
# This script does NOT shut the machine down (removed Nov 18 so it can never terminate the instance).

SPLIT="${SPLIT:-region_kfold/fold0}"        # which split file
QC="${QC:-ibl_good}"                        # which training units: all | ks2_good | ibl_good | target
OUT="${OUT:-results/$(echo "$SPLIT" | tr '/' '_')}"
CNN="${CNN:-0}"                             # CNN on the first N sessions (0 = none)
CNN_BACKEND="${CNN_BACKEND:-numpy}"         # numpy (no GPU) or torch (GPU)
S3_DEST="${S3_DEST:-s3://foundation-modeling-spiking/users/sophie/nov14_baseline}"   # change if the team uses another place
ONLY="${ONLY:-}"                            # optional file listing the only sessions to run
SKIP="${SKIP:-skip_sessions.txt}"           # sessions to leave out (clock problems)
SHARDS="${SHARDS:-1}"                       # run this many copies side by side (use the number of processors)

cd "$(dirname "$0")"
export OMP_NUM_THREADS=$(( $(nproc) / SHARDS > 0 ? $(nproc) / SHARDS : 1 ))
for k in $(seq 0 $((SHARDS - 1))); do
  python unseen_baseline.py run --split "$SPLIT" --train-qc "$QC" --out "$OUT" --cnn "$CNN" --cnn-backend "$CNN_BACKEND" \
      ${ONLY:+--only "$ONLY"} ${SKIP:+--skip "$SKIP"} --shard "$k/$SHARDS" > "run_log_shard$k.txt" 2>&1 &
done
wait ;
cat run_log_shard*.txt >> run_log.txt ;
python unseen_baseline.py summarize --out "$OUT" 2>&1 | tee -a run_log.txt ;
aws s3 sync . "$S3_DEST" --exclude ".venv/*" --exclude "__pycache__/*" --exclude "real_sample/*" --exclude "_stage*" --exclude "mac_root/*" --exclude "local_test/*" 2>&1 | tail -3 ;
echo "Run finished. Remember to stop the instance."
