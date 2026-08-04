#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""C5 statistical rigor (R6): per-prompt mean+-std over training seeds, plus a paired Wilcoxon
signed-rank test of dCVM_worst and dQWK across the 8 prompts (ours = contrastive vs acc baseline).
Uses the p{N}_ac_s*.json multi-seed runs (acc + contrastive, n=500, early stop). Run after the
8x3 seed grid lands.  Usage: python c5_significance.py [logs/c5_grid/qwen_n500]"""
import json, glob, os, sys
from collections import defaultdict
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else "logs/c5_grid/qwen_n500"
byp = defaultdict(lambda: {"acc_cvm": [], "our_cvm": [], "acc_qwk": [], "our_qwk": []})
for f in sorted(glob.glob(os.path.join(D, "*_ac_s*.json"))):
    d = json.load(open(f))
    p = int(list(d.keys())[0]); m = d[str(p)]
    if "acc" in m and "contrastive" in m:
        byp[p]["acc_cvm"].append(m["acc"]["CVM_worst"]); byp[p]["our_cvm"].append(m["contrastive"]["CVM_worst"])
        byp[p]["acc_qwk"].append(m["acc"]["QWK"]); byp[p]["our_qwk"].append(m["contrastive"]["QWK"])

prompts = sorted(byp)
print(f"=== C5 multi-seed significance ({D}) ===")
print("per-prompt: acc -> ours  CVM_worst (ours mean+-std) | QWK (ours mean+-std)")
acc_cvm_m, our_cvm_m, acc_qwk_m, our_qwk_m = [], [], [], []
for p in prompts:
    b = byp[p]; n = len(b["our_cvm"])
    ac_c, ou_c = np.mean(b["acc_cvm"]), np.mean(b["our_cvm"])
    ac_q, ou_q = np.mean(b["acc_qwk"]), np.mean(b["our_qwk"])
    acc_cvm_m.append(ac_c); our_cvm_m.append(ou_c); acc_qwk_m.append(ac_q); our_qwk_m.append(ou_q)
    print(f"P{p} (n={n})  CVM {ac_c:+.3f} -> {ou_c:+.3f} (+-{np.std(b['our_cvm']):.3f}) | "
          f"QWK {ac_q:.3f} -> {ou_q:.3f} (+-{np.std(b['our_qwk']):.3f})")

try:
    from scipy.stats import wilcoxon
    dcvm = np.array(our_cvm_m) - np.array(acc_cvm_m)
    dqwk = np.array(our_qwk_m) - np.array(acc_qwk_m)
    wc = wilcoxon(our_cvm_m, acc_cvm_m, alternative="greater")
    wq = wilcoxon(our_qwk_m, acc_qwk_m, alternative="greater")
    print(f"\nPaired Wilcoxon signed-rank (ours > acc across {len(prompts)} prompts, per-prompt seed means):")
    print(f"  dCVM_worst: mean {dcvm.mean():+.3f} (min {dcvm.min():+.3f}); W={wc.statistic:.1f}, p={wc.pvalue:.4f}"
          + ("  [sig .05]" if wc.pvalue < 0.05 else "  [n.s.]"))
    print(f"  dQWK:       mean {dqwk.mean():+.3f} (min {dqwk.min():+.3f}); W={wq.statistic:.1f}, p={wq.pvalue:.4f}"
          + ("  [sig .05]" if wq.pvalue < 0.05 else "  [n.s.]"))
    print(f"  CVM_worst > 0 (ours) on {sum(c > 0 for c in our_cvm_m)}/{len(prompts)} prompts")
except Exception as e:
    print(f"[wilcoxon skipped: {e}]")
