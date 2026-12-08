#!/usr/bin/env python3
"""Turn RESULT lines (from nnbench / baseline) into markdown tables.

usage: make_table.py raw1.txt [raw2.txt ...]
Lines may carry config=<name>; the original code's line for the same config
is used as the 1x reference.
"""
import sys
from collections import OrderedDict

rows = []
for path in sys.argv[1:]:
    for line in open(path):
        if not line.startswith("RESULT"):
            continue
        kv = dict(tok.split("=", 1) for tok in line.split()[1:] if "=" in tok)
        rows.append(kv)

by_layers = OrderedDict()
for r in rows:
    by_layers.setdefault((r["layers"], r["batch"]), []).append(r)

for (layers, batch), rs in by_layers.items():
    orig = next((r for r in rs if r["backend"] == "original"), None)
    base = float(orig["train_s_per_epoch"]) if orig else None
    base_eval = float(orig["eval_s"]) if orig else None
    print(f"### {layers}, mini-batch {batch}\n")
    print("| backend | threads | train s/epoch | speed-up | eval s (10k) | eval speed-up | accuracy (epochs) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    rs = sorted(rs, key=lambda r: -float(r["train_s_per_epoch"]))
    for r in rs:
        t = float(r["train_s_per_epoch"])
        e = float(r["eval_s"])
        sp = f"{base / t:.1f}x" if base else "-"
        esp = f"{base_eval / e:.1f}x" if base_eval and e > 0 else "-"
        name = "**original**" if r["backend"] == "original" else r["backend"]
        print(f"| {name} | {r['threads']} | {t:.3f} | {sp} | {e:.4f} | {esp} | "
              f"{100 * float(r['accuracy']):.2f}% ({r['epochs']}) |")
    print()
