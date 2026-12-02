#!/usr/bin/env bash
set -euo pipefail
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project"
mkdir -p logs
exec 9>logs/full-pipeline.lock
flock -n 9
interpreter="${STAR_PYTHON:-python}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
data="data/disc-zenodo"
upstream="vendor/STAR"
results_root="${STAR_RESULTS_ROOT:-runs}"
results="$results_root/full-zenodo"
room="data/cross-room"
room_results="$results_root/cross-room-full"
mkdir -p "$data/raw" "$data/features-64-32"
fetch_pid="${1:-0}"
prep_pid="${2:-0}"
fetch_attempts=0
stage=waiting-for-corpus
status() {
  stage="$1"
  printf '%s %s\n' "$(date -Iseconds)" "$stage" > logs/full-pipeline.status
  printf '[%s] %s\n' "$(date -Iseconds)" "$stage"
}
trap 'code=$?; if [ "$code" -ne 0 ]; then status "failed-$stage-exit-$code"; fi' EXIT
is_running() { [ "$1" -gt 0 ] && kill -0 "$1" 2>/dev/null; }

status waiting-for-corpus
while true; do
  expected="$(awk 'END{ print NR-1 }' "$data/archive-inventory.csv")"
  derived="$(find "$data/features-64-32" \( -name '*.npz' ! -name '*.part.npz' -o -name '*.excluded.json' \) -printf . | wc -c)"
  if [[ "$derived" -eq "$expected" && "$expected" -gt 0 ]]; then break; fi
  if ! is_running "$fetch_pid"; then
    raw_count="$(find "$data/raw" -name '*.mat' -printf . | wc -c)"
    if [[ "$raw_count" -lt "$expected" ]]; then
      fetch_attempts=$((fetch_attempts + 1))
      if [[ "$fetch_attempts" -gt 3 ]]; then exit 32; fi
      "$interpreter" -u src/fetch_full_disc.py "$data" --workers 20 >> logs/disc-fetch.log 2>&1 &
      fetch_pid="$!"
    fi
  fi
  if ! is_running "$prep_pid"; then
    "$interpreter" -u src/prepare_corpus.py "$data" --upstream "$upstream" --workers 3 --watch       >> logs/disc-preprocess.log 2>&1 &
    prep_pid="$!"
  fi
  sleep 25
done

common=(--upstream "$upstream" --corpus "$data" --output "$results" --with-release-cnn)
if "$interpreter" -c 'import torch; raise SystemExit(not torch.cuda.is_available())'; then
  common+=(--cuda-graphs)
fi
status paper-training
"$interpreter" -u src/formal_reproduction.py "${common[@]}" --stage train > logs/paper-training.log 2>&1
status paper-evaluation
"$interpreter" -u src/formal_reproduction.py "${common[@]}" --stage evaluate > logs/paper-evaluation.log 2>&1
if [[ ! -f "$room/data_jstsp_2024.zip" ]]; then
  status cross-room-download
  "$interpreter" -u src/fetch_cross_room.py "$room" > logs/cross-room-download.log 2>&1
fi
status cross-room-evaluation
"$interpreter" -u src/cross_room.py --upstream "$upstream" --corpus "$room"   --weights "$results/STAR_final.pt" --classifier "$results/cnn-registered.pt"   --output "$room_results" > logs/cross-room-evaluation.log 2>&1
status exploration
"$interpreter" -u src/formal_reproduction.py "${common[@]}" --stage evaluate --eval-mode exploration   > logs/exploration.log 2>&1
status results-analysis
"$interpreter" src/analyze_results.py "$results" --published-star references/table-iv-star.csv \
  --cross-room "$room_results" \
  > logs/full-analysis.log 2>&1
status experiments-complete
