#!/usr/bin/env bash
# CFT on CBIS-DDSM (binary benign/malignant, cropped lesions, official train/test split; prepare with
# scripts/prep_cbis.py). Per-backbone hyperparameters (config.CBIS_CONFIGS), 5 epochs,
# cutout corruption, discovery on 4% of train. Reports accuracy and binary F1 (malignant) after every epoch.
# Backbone: BACKBONE=vit|dino|swin (default vit). Results: results/cbis_ddsm_<backbone>/cbis_ddsm.json
set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/logs
BACKBONE=${BACKBONE:-vit}
OUT=results/cbis_ddsm_$BACKBONE
python run_cft.py --tasks cbis_ddsm --backbone $BACKBONE --data-dir data --train-file train.txt --epochs 5 \
    --corruption cutout --discovery-pct 4 --out $OUT "$@" 2>&1 | tee results/logs/cbis_ddsm_$BACKBONE.log
python scripts/summarize.py $OUT --epochs 1 2 3 4 5
