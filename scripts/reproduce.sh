#!/usr/bin/env bash
# Every experiment reported in the README, on StreamSpot (~15 minutes):
#   - static evaluation on ALL, GFC and YDC, 5 random splits (seeds 0-4), with the
#     HADAPT settings (configs/streamspot.yaml) and those of the original script
#     (configs/streamspot_original.yaml);
#   - streaming evaluation on split 0;
#   - sensitivity to M and k (ALL, split 0).
#
# Usage: scripts/reproduce.sh [RUNS_DIR] [extra `hadapt run` options...]
# The parsed stream is cached in $CACHE (default: cache/, ~2.6 GB).
set -euo pipefail

RUNS=${1:-runs/reproduce}
shift || true
CACHE=${CACHE:-cache}
run() { hadapt run "$@" --cache "$CACHE" --quiet; }

for subset in ALL GFC YDC; do
  for config in configs/streamspot.yaml configs/streamspot_original.yaml; do
    for seed in 0 1 2 3 4; do
      run "$config" --subset "$subset" --seed "$seed" --set stream.enabled=false --runs-dir "$RUNS/static" "$@"
    done
    run "$config" --subset "$subset" --seed 0 --runs-dir "$RUNS/streaming" "$@"
  done
done
for M in 32 128 512 2048; do
  run configs/streamspot.yaml --M "$M" --set stream.enabled=false --runs-dir "$RUNS/parameters" "$@"
done
for k in 4 8 12 40; do
  run configs/streamspot.yaml --k "$k" --set stream.enabled=false --runs-dir "$RUNS/parameters" "$@"
done

hadapt summarize --aggregate "$RUNS"/static/* | tee "$RUNS/static.md"
hadapt summarize "$RUNS"/streaming/* | tee "$RUNS/streaming.md"
hadapt summarize "$RUNS"/parameters/* | tee "$RUNS/parameters.md"
