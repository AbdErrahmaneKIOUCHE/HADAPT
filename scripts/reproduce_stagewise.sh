#!/usr/bin/env bash
# Streaming experiments of the README section "Stage-wise detection of growing graphs" (~1 hour on 1 core):
#   - ALL, GFC and YDC, 5 random splits (seeds 0-4), streaming evaluation, with
#       * the complete-graph detector (configs/streamspot.yaml),
#       * the complete-graph detector also trained on prefixes of the training graphs (model.train_on_prefixes),
#       * stage-wise detection (configs/streamspot_stagewise.yaml);
#   - sensitivity of stage-wise detection to the threshold (model.num_devs = 1.5, 2, 2.5; ALL, seeds 0-4).
#
# Usage: scripts/reproduce_stagewise.sh [RUNS_DIR] [extra `hadapt run` options...]
# JOBS=4 runs 4 experiments at a time (~3 GB of memory each). The parsed stream is cached in $CACHE (default: cache/).
set -euo pipefail

RUNS=${1:-runs/stagewise}
shift || true
CACHE=${CACHE:-cache}
JOBS=${JOBS:-1}
EXTRA=("$@")

jobs_file=$(mktemp)
trap 'rm -f "$jobs_file"' EXIT
add() { printf '%q ' hadapt run "$@" --cache "$CACHE" --quiet "${EXTRA[@]}" >> "$jobs_file"; echo >> "$jobs_file"; }

for subset in ALL GFC YDC; do
  for seed in 0 1 2 3 4; do
    add configs/streamspot.yaml --subset "$subset" --seed "$seed" --runs-dir "$RUNS/original"
    add configs/streamspot.yaml --subset "$subset" --seed "$seed" --set model.train_on_prefixes=true \
        --runs-dir "$RUNS/prefixes"
    add configs/streamspot_stagewise.yaml --subset "$subset" --seed "$seed" --set stagewise.save=false \
        --runs-dir "$RUNS/stagewise"
  done
done
for nd in 1.5 2.0 2.5; do
  for seed in 0 1 2 3 4; do
    add configs/streamspot_stagewise.yaml --subset ALL --seed "$seed" --set model.num_devs="$nd" \
        --set stagewise.save=false --runs-dir "$RUNS/stagewise_num_devs_$nd"
  done
done

# the first run parses the stream and fills the cache; the others start once it is there
head -n 1 "$jobs_file" | bash
tail -n +2 "$jobs_file" | xargs -P "$JOBS" -I{} bash -c '{}'

for v in original prefixes stagewise; do
  hadapt summarize --stream --aggregate "$RUNS/$v"/* | tee "$RUNS/$v.md"
done
for nd in 1.5 2.0 2.5; do
  hadapt summarize --stream --aggregate "$RUNS/stagewise_num_devs_$nd"/* | tee "$RUNS/stagewise_num_devs_$nd.md"
done
