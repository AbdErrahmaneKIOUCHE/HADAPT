#!/usr/bin/env bash
# Experiments of the paper on StreamSpot (Section 4):
#   - Table 2 / Figure 5 : static and streaming detection on ALL, YDC and GFC
#   - Table 1            : effect of M        (tuning set of 5 % of the graphs)
#   - Figure 4           : effect of k        (tuning set of 5 % of the graphs)
#
# Usage: scripts/reproduce_paper.sh [RUNS_DIR] [extra `hadapt run` options...]
# The parsed stream is cached in $CACHE (default: cache/) to speed up the sweeps.
set -euo pipefail

RUNS=${1:-runs/paper}
shift || true
CONFIG=configs/streamspot.yaml
CACHE=${CACHE:-cache}

for subset in ALL YDC GFC; do
  hadapt run "$CONFIG" --subset "$subset" --runs-dir "$RUNS/main" --cache "$CACHE" --quiet "$@"
done
for M in 10 25 50 100; do
  hadapt run "$CONFIG" --M "$M" --set experiment.tuning_fraction=0.05 --runs-dir "$RUNS/M" --cache "$CACHE" --quiet "$@"
done
for k in 4 8 12 16 20 40 60 80 100; do
  hadapt run "$CONFIG" --k "$k" --set experiment.tuning_fraction=0.05 --runs-dir "$RUNS/k" --cache "$CACHE" --quiet "$@"
done

hadapt summarize "$RUNS"/main/* | tee "$RUNS/table2.md"
hadapt summarize "$RUNS"/M/* | tee "$RUNS/table1.md"
hadapt summarize "$RUNS"/k/* | tee "$RUNS/figure4.md"
