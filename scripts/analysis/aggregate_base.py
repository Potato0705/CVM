"""Aggregate one base-model's C5 grid dir: per-prompt acc-vs-contrastive + headline + ablation.
Usage: python aggregate_base.py logs/c5_grid/mistral
"""
import json, glob, os, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
base = sys.argv[1] if len(sys.argv) > 1 else "logs/c5_grid/mistral"
d = os.path.join(REPO, *base.split("/"))
data = {}
for f in sorted(glob.glob(os.path.join(d, "*.json"))):
    if os.path.basename(f).startswith("_"):
        continue
    try:
        j = json.load(open(f))
    except Exception:
        continue
    for p, methods in j.items():
        if not isinstance(methods, dict):
            continue
        for m, r in methods.items():
            if isinstance(r, dict) and "CVM_worst" in r:
                r["_src"] = os.path.basename(f)
                data.setdefault((int(p), m), []).append(r)

prompts = sorted(set(p for p, m in data))


def pick(key):
    """One coherent source per (prompt,method): prefer the 6-method 'sixm' run, else seed-0,
    else the first file. Prevents mixing a 2-method 'ac' file with a 6-method file in one number
    (the bug that desynced the headline from the paper tables). Multi-seed means are computed
    separately where the paper reports them (e.g. prompt 1)."""
    cand = data.get(key)
    if not cand:
        return None
    return next((x for x in cand if "sixm" in x.get("_src", "")),
                next((x for x in cand if "_s0" in x.get("_src", "")), cand[0]))


print(f"=== {base}  (prompts={prompts}) ===")
print("P  | acc:CVMw  QWK | con:CVMw  QWK  Inv_kw  xfer | dCVM   dQWK   [single-source pick]")
dcvm, dqwk = [], []
for p in prompts:
    a, c = pick((p, "acc")), pick((p, "contrastive"))
    if not (a and c):
        continue
    dcvm.append(c["CVM_worst"] - a["CVM_worst"]); dqwk.append(c["QWK"] - a["QWK"])
    print(f"P{p} | {a['CVM_worst']:+.3f} {a['QWK']:.3f} | {c['CVM_worst']:+.3f} {c['QWK']:.3f} {c.get('Inv_keyword_UNSEEN',0):.3f} {c.get('xfer_Inv_keyword',0):.3f} | {dcvm[-1]:+.3f} {dqwk[-1]:+.3f}")
if dcvm:
    print(f">> mean dCVM_worst={np.mean(dcvm):+.3f}  mean dQWK={np.mean(dqwk):+.3f}  (n={len(dcvm)} prompts; CVM>0 on {sum(pick((p,'contrastive'))['CVM_worst'] > 0 for p in prompts if pick((p,'contrastive')))}/{len(prompts)})")

for p in prompts:
    present = {m for (pp, m) in data if pp == p}
    if len({"aug", "nosens", "noinv"} & present) >= 2:
        print(f"-- ablation P{p}:")
        for m in ["acc", "aug", "augplus", "nosens", "noinv", "odin", "contrastive"]:
            r = pick((p, m))
            if r is not None:
                print(f"   {m:11s}: CVMw={r['CVM_worst']:+.3f} QWK={r['QWK']:.3f} Inv_kw={r['Inv_keyword_UNSEEN']:.3f} Sens={r.get('Sens',0):.3f}")
