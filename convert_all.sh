#!/usr/bin/env bash
# convert_all.sh — convert team IBL sessions (S3, team h5 format) into
# torch_brain Data h5s with wheel velocity and split intervals attached.
#
# Run from the spike_fm/ repo root, inside tmux, on EC2:
#   bash convert_all.sh <eid>         # one session (test this first)
#   bash convert_all.sh --split10     # only the 10 sessions in the split CSV
#   JOBS=3 bash convert_all.sh        # every session in the bucket, 3 in parallel
#
# Steps per session: download -> convert_session -> add_splits --blocks -> add_wheel -> upload.
# Splits: the team's time blocks for every session (shared by all unit-level splits).
# Sessions listed in skip_sessions.txt (one eid per line, optional) are skipped.

set -uo pipefail

export BUCKET=s3://foundation-modeling-spiking
export SESSIONS_S3=$BUCKET/ibl-bwm/v1/sessions
PARQUET_S3=$BUCKET/ibl-bwm/v1/tables/units.parquet  # CHECK: `aws s3 ls $BUCKET/ibl-bwm/v1/tables/`
export OUT_S3=$BUCKET/users/marilyn/torchbrain/v1   # your own prefix; move to a shared one later

export RAW=raw                            # team h5s + units.parquet (= --aws-root)
export OUT=data/ibl_bwm                   # converted torch_brain h5s
export SPLITS=splits/ibl_baseline_trial_splits.csv
JOBS=${JOBS:-3}                           # parallel sessions; ~1 per 3 GB free RAM
mkdir -p "$RAW" "$OUT" logs

[ -f "$RAW/units.parquet" ] || aws s3 cp "$PARQUET_S3" "$RAW/units.parquet" || exit 1
[ -f splits/session_times.csv ] || aws s3 cp "$BUCKET/ibl-bwm/v1/splits/v1/session_times.csv" splits/session_times.csv || exit 1

convert_one() {
  eid=$1
  log=logs/$eid.log
  if [ -f "$OUT/$eid.h5.done" ]; then echo "skip $eid"; return 0; fi

  # team time blocks for every session (same blocks for all unit-level splits)
  split_args="--blocks --session-times splits/session_times.csv"

  {
    echo "=== $eid (split: $split_args) ==="
    aws s3 cp "$SESSIONS_S3/$eid.h5" "$RAW/$eid.h5" &&
    python -m preprocessing.convert_session --eid "$eid" --aws-root "$RAW" --out-dir "$OUT" &&
    python -m preprocessing.add_splits $split_args "$OUT/$eid.h5" &&
    python -m preprocessing.add_wheel "$OUT/$eid.h5" &&
    aws s3 cp "$OUT/$eid.h5" "$OUT_S3/$eid.h5" &&
    aws s3 cp "$OUT/$eid.wheel.json" "$OUT_S3/$eid.wheel.json"
  } > "$log" 2>&1

  if [ $? -eq 0 ]; then
    touch "$OUT/$eid.h5.done"; rm -f "$RAW/$eid.h5"
    echo "ok   $eid"
  else
    rm -f "$RAW/$eid.h5"
    echo "FAIL $eid — see $log"
  fi
}
export -f convert_one

# Session list
if [ $# -gt 0 ] && [ "$1" = "--split10" ]; then
  EIDS=$(tail -n +2 "$SPLITS" | cut -d, -f1 | sort -u)
elif [ $# -gt 0 ]; then
  EIDS="$*"
else
  EIDS=$(aws s3 ls "$SESSIONS_S3/" | awk '{print $4}' | grep '\.h5$' | sed 's/\.h5$//')
fi
if [ -f skip_sessions.txt ]; then
  EIDS=$(echo "$EIDS" | tr ' ' '\n' | grep -v -F -f skip_sessions.txt)
fi
echo "$(echo "$EIDS" | wc -w) sessions, $JOBS in parallel"

echo "$EIDS" | tr ' ' '\n' | grep -v '^$' | xargs -P "$JOBS" -I{} bash -c 'convert_one {}' \
  | tee logs/summary.txt
echo "done: $(grep -c '^ok' logs/summary.txt) ok, $(grep -c '^FAIL' logs/summary.txt) failed"
