#!/usr/bin/env bash
# VTAB-1k (NOAH layout: <task>/{train800val200.txt,train800.txt,test.txt,images}) -> data/vtab-1k
set -e
cd "$(dirname "$0")/.."
mkdir -p data
[ -d data/vtab-1k/dtd ] && { echo "data/vtab-1k already present"; exit 0; }
gdown 1l6pee_JfU7zSxNR3icH3Lpvg_g8JQ8i8 -O data/vtab-1k.tar   # gdown >= 5: file id is positional
tar -xf data/vtab-1k.tar -C data && rm data/vtab-1k.tar
python scripts/check_vtab.py data/vtab-1k
