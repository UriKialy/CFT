#!/usr/bin/env python3
"""Check that every VTAB-1k task has 1000 train images (train800val200.txt) and its test list."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import VTAB_TASKS  # noqa: E402

root = sys.argv[1] if len(sys.argv) > 1 else "data/vtab-1k"
bad = 0
for t in VTAB_TASKS:
    n = {f: sum(1 for _ in open(os.path.join(root, t, f))) if os.path.exists(os.path.join(root, t, f)) else 0
         for f in ["train800val200.txt", "test.txt"]}
    ok = n["train800val200.txt"] == 1000 and n["test.txt"] > 0
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {t:22s} train {n['train800val200.txt']:5d}  test {n['test.txt']:6d}")
sys.exit(1 if bad else 0)
