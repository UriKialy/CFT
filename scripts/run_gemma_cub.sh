#!/usr/bin/env bash
# CFT with Gemma-3-4B-IT on CUB-200 (prepare with scripts/prep_fgvc.py --tasks cub200; Gemma is gated:
# accept its license on the hub and log in first). Hyperparameters: config.GEMMA_CUB_CONFIG.
# Discovery on 20% of train with 8 IG steps, 10 epochs, test after every epoch.
# Results: results/gemma_cub200/cub200.json
set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/logs
python run_cft.py --fgvc --tasks cub200 --backbone gemma --data-dir data/fgvc --discovery-pct 20 --ig-steps 8 \
    --epochs 10 --out results/gemma_cub200 "$@" 2>&1 | tee results/logs/gemma_cub200.log
python scripts/summarize.py results/gemma_cub200 --epochs 2 4 6 8 10
