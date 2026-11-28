#!/usr/bin/env python3
"""Table of test accuracy / F1 (binary F1 on CBIS-DDSM, else macro-F1) per results folder (runs test every epoch; the table shows
epochs 10/20/30/35 and the last one, or --epochs).
Usage: python scripts/summarize.py results/cft_ep35 [results/fgvc ...] [--epochs 1 5 10 35]"""
import argparse
import glob
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--epochs", type=int, nargs="+", default=[10, 20, 30, 35])
args = ap.parse_args()

for d in args.dirs:
    runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(d, "*.json")))]
    if not runs:
        print(f"{d}: no results")
        continue
    tested = {int(e) for r in runs for e in r["test_history"]}
    epochs = sorted(tested & (set(args.epochs) | {max(tested)}))
    print(f"\n## {d}\n")
    print("| task | budget % | " + " | ".join(f"ep{e} acc / F1" for e in epochs) + " |")
    print("|---|---|" + "---|" * len(epochs))
    sums = {e: [] for e in epochs}
    for r in runs:
        cells = []
        for e in epochs:
            h = r["test_history"].get(str(e))
            cells.append(f"{h['acc']:.2f} / {h['f1']:.2f}" if h else "–")
            if h:
                sums[e].append(h["acc"])
        print(f"| {r['task']} | {r['budget_pct_actual']:.1f} | " + " | ".join(cells) + " |")
    print(f"| **mean acc ({len(runs)} tasks)** | | " +
          " | ".join(f"{sum(v) / len(v):.2f}" if len(v) == len(runs) else "–" for v in sums.values()) + " |")
