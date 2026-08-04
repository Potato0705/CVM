#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Cross-check the gold-vs-development LOGIC on the local PERSUADE compat corpus.
ASAP fold-0 data is server-only, so the paper's exact ASAP rho 0.44-0.83/median 0.71
cannot be reproduced. This checks whether the *premise* (human gold rewards length/
development) holds on the locally-available corpus, exactly as gold_vs_development.py
does on ASAP."""
import csv, os
import numpy as np
from scipy.stats import spearmanr

p = "D:/Python_main/AIforedu/CVM_AAAI/data/processed/persuade_2.0/persuade_2.0_asap_compat.tsv"
by_set = {}
csv.field_size_limit(10**8)
with open(p, encoding="utf-8", errors="replace") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        try:
            g = float(row["domain1_score"])
            wc = float(row["word_count"]) if row["word_count"] else len(row["essay"].split())
        except (TypeError, ValueError):
            continue
        es = row["essay_set"]
        by_set.setdefault(es, []).append((g, wc))

rhos = []
print(f"{'set':>4} | {'n':>5} | rho(gold,word_count)")
for es in sorted(by_set, key=lambda x:int(x)):
    pairs = by_set[es]
    if len(pairs) < 10:
        continue
    g, w = zip(*pairs)
    rho = spearmanr(g, w).correlation
    rhos.append(rho)
    print(f"{es:>4} | {len(pairs):5d} | {rho:+.3f}")
print(f"\nPERSUADE-compat rho(gold,length): range [{min(rhos):.2f},{max(rhos):.2f}], "
      f"median {np.median(rhos):.2f}; positive on {sum(1 for r in rhos if r>0)}/{len(rhos)} sets")
print("(LOGIC cross-check only. Paper's headline rho 0.44-0.83/median 0.71 is ASAP, server-only.)")
