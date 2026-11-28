#!/usr/bin/env bash
# CFT with ViT-B/16 (in21k) on the 5 FGVC datasets (prepare with scripts/prep_fgvc.py). VPT augmentation
# protocol, 5-epoch linear probe of the head before discovery, discovery on the full train set,
# 35 epochs, test after every epoch. Results: results/fgvc/<task>.json
# Subset: TASKS="cub200" bash scripts/run_fgvc.sh. Extra flags go to run_cft.py.
set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/logs
TASKS=${TASKS:-"cub200 nabirds oxford_flowers stanford_dogs stanford_cars"}
for t in $TASKS; do
    python run_cft.py --fgvc --tasks $t --data-dir data/fgvc --pretrain-head --discovery-pct 100 --ig-steps 12 \
        --epochs 35 --out results/fgvc "$@" 2>&1 | tee results/logs/fgvc_$t.log
done
python scripts/summarize.py results/fgvc
