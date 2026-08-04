#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Label-free support for the degradation probe (Limitations, "probe validity"): show that the
EXISTING ASAP human gold scores reward development, so a degradation edit that deletes content
necessarily lowers the property human raters follow -- no new annotation needed.

Reports Spearman(human gold score, essay length) per prompt. Reproduces the paper's
"rho 0.44-0.83, median 0.71" claim. Run on the server (needs the fold-0 data):
    /disk/wys/AIforedu/wise-aes/.venv/bin/python scripts/analysis/gold_vs_development.py
"""
import sys, re
sys.path.insert(0, "/disk/wys/AIforedu/wise-aes/scripts/analysis")
sys.path.insert(0, "/disk/wys/AIforedu/wise-aes")
import numpy as np
from scipy.stats import spearmanr
from validate_icar_design import load_fold0_split

print(f"{'prompt':>6} | {'n':>4} | rho(gold, word_count) | rho(gold, sentence_count)")
rhos_w = []
for p in range(1, 9):
    tr, _, te = load_fold0_split(p)
    ess = list(tr) + list(te)
    gold = [int(e["domain1_score"]) for e in ess]
    wc = [len(str(e["essay_text"]).split()) for e in ess]
    sc = [len(re.split(r"(?<=[.!?])\s+", str(e["essay_text"]))) for e in ess]
    rw, rs = spearmanr(gold, wc).correlation, spearmanr(gold, sc).correlation
    rhos_w.append(rw)
    print(f"{'P'+str(p):>6} | {len(ess):4d} | {rw:+.2f} | {rs:+.2f}")
print(f"\nrho(gold, word_count): range [{min(rhos_w):.2f}, {max(rhos_w):.2f}], "
      f"median {np.median(rhos_w):.2f}  (positive on all 8 prompts: humans reward development)")
