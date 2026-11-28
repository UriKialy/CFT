#!/usr/bin/env bash
# CFT with ViT-B/16 (in21k) on the 19 VTAB-1k tasks: 1000 train images, paper hyperparameters
# (config.CFT_TASK_CONFIGS), 35 epochs, test after every epoch. Results: results/cft_ep35/<task>.json
# Subset: TASKS="dtd eurosat" bash scripts/run_vtab.sh. Extra flags go to run_cft.py.
set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/logs
TASKS=${TASKS:-$(python -c "from config import VTAB_TASKS; print(' '.join(VTAB_TASKS))")}
for t in $TASKS; do
    python run_cft.py --tasks $t --epochs 35 "$@" 2>&1 | tee results/logs/cft_$t.log
done
python scripts/summarize.py results/cft_ep35
