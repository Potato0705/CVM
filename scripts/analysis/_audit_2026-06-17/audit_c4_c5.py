#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Throwaway reproduction audit for C4 (hardening null) + C5 derived quantities.

C4 result numbers (dCVM, placebo) require logs/harden/h_*.json (v1) and
logs/harden_v2/h2_*.json (v2) which are SERVER-ONLY. Here we verify everything
that IS local:
  - C4 structural counts from harden_cells.json (24 cells, composition split,
    QWK>=0.5 subset, which cells -> which arms / Qwen3-8B exclusion of 4).
  - C5 anchor: llama8b mean CVM = -1.97 sigma_H, valid 0/8  vs cvm_matrix.json.
  - C5 table-internal consistency: per-row CVM = Sens - Inv? 3-seed means;
    the "~3x (.54 vs .16)" prose claim vs Table c5-seed 'ours' vs 'aug/aug+' means.
"""
import json
from pathlib import Path

LOG = Path(r"D:/Python_main/AIforedu/CVM_AAAI/logs")

def sec(t): print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)

# ---------------------------------------------------------------- C4 inputs
sec("C4: harden_cells.json structural counts (LOCAL INPUT, not results)")
hc = json.load(open(LOG / "harden_cells.json", encoding="utf-8"))
cells = hc["cells"]
print(f"declared n_cells={hc['n_cells']}  declared n_composition={hc['n_composition']}")
print(f"actual len(cells)={len(cells)}")
comp = [c for c in cells if c["is_composition"]]
sing = [c for c in cells if not c["is_composition"]]
print(f"actual composition={len(comp)}  single={len(sing)}")
# all CVM<=0 (these are failing cells)?
print(f"all cvm<=0: {all(c['cvm']<=0 for c in cells)}  "
      f"(max cvm={max(c['cvm'] for c in cells)})")
# QWK>=0.5 subset
q05 = [c for c in cells if c["qwk"] >= 0.5]
print(f"cells with QWK>=0.5: {len(q05)}")
# grader breakdown -- paper drops the 4 Qwen3-8B cells (reasoning-token exclusion)
from collections import Counter
gc = Counter(c["grader"] for c in cells)
print("grader counts:", dict(gc))
qwen7b = [c for c in cells if c["grader"] == "qwen7b_api"]
print(f"qwen7b_api (==Qwen3-8B 'qwen8b'?) cells: {len(qwen7b)}  "
      f"=> 24 - {len(qwen7b)} = {24-len(qwen7b)} analyzed (paper says 20)")
# prompts present
print("prompt set:", sorted(set(c["prompt"] for c in cells)))

# ---------------------------------------------------------------- C5 anchor
sec("C5 anchor: llama8b mean CVM vs cvm_matrix.json")
cm = json.load(open(LOG / "cvm_matrix.json", encoding="utf-8"))
mat = cm["matrix"]
print(f"cvm_matrix n_cells={cm.get('n_cells')}  note={cm.get('note','')[:120]}")
print("matrix type:", type(mat), "keys/len:",
      list(mat.keys())[:12] if isinstance(mat, dict) else len(mat))

# Try to locate llama8b rows. Grader label in summary is 'llama8b'; in harden it's 'llama8b_api'.
def find_grader_cells(mat, names):
    out = []
    if isinstance(mat, dict):
        for k, v in mat.items():
            if any(n in k for n in names):
                out.append((k, v))
    elif isinstance(mat, list):
        for row in mat:
            g = str(row.get("grader", ""))
            if any(n in g for n in names):
                out.append((g + "|p" + str(row.get("prompt", "?")), row))
    return out

print("\n--- sample matrix entry (structure) ---")
if isinstance(mat, dict):
    k0 = list(mat.keys())[0]; print(repr(k0), "->", json.dumps(mat[k0])[:400])
else:
    print(json.dumps(mat[0])[:400])

llama8b = find_grader_cells(mat, ["llama8b", "llama-3.1-8b", "Llama-3.1-8B"])
print(f"\nllama8b-matching entries: {len(llama8b)}")
for k, v in llama8b[:12]:
    print("  ", k, "->", json.dumps(v)[:200])

if __name__ == "__main__":
    pass
