#!/usr/bin/env bash
# Python deps, then a version / GPU check.
set -e
cd "$(dirname "$0")/.."
pip install -r requirements.txt
python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())"
