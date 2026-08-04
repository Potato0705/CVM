#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Aggregate per-seed cvm_ft_*.json results into a mean+-std table for the C5 headline.
Each input JSON is {prompt: {method: {metric: value}}}. We report mean+-std across seeds
per (prompt, method) cell, AUTO-DETECTING which metric set is present so the same tool
handles all three axes: within-ASAP and Qwen cross-model (standard metrics) and the
cross-dataset xfer runs (which add xfer_* fields evaluated on the unseen PERSUADE corpus).
    python agg_seeds.py logs/cvm_ft_seed0.json logs/cvm_ft_seed1.json logs/cvm_ft_seed2.json
    AGG_OUT=logs/cvm_ft_xfer_agg.json python agg_seeds.py logs/cvm_ft_xfer*.json
    AGG_OUT=logs/cvm_ft_qwen_agg.json python agg_seeds.py logs/cvm_ft_qwen*.json
(no args -> globs logs/cvm_ft_seed*.json)
"""
import os, sys, json, glob
import numpy as np

ALL_METRICS = ["CVM_seen", "CVM_worst", "Inv_persuasion_SEEN", "Inv_keyword_UNSEEN",
               "Inv_rubric_UNSEEN", "Sens", "QWK",
               "RankValid_UNSEEN", "RankInv_kw_UNSEEN", "RankSens",
               "xfer_CVM_worst", "xfer_Inv_persuasion", "xfer_Inv_keyword",
               "xfer_Inv_rubric", "xfer_Sens"]
SHORT = {"CVM_seen": "CVM", "CVM_worst": "CVMw", "Inv_persuasion_SEEN": "Inv_pS",
         "Inv_keyword_UNSEEN": "Inv_kU", "Inv_rubric_UNSEEN": "Inv_rU", "Sens": "Sens", "QWK": "QWK",
         "RankValid_UNSEEN": "RankV", "RankInv_kw_UNSEEN": "RankI", "RankSens": "RankS",
         "xfer_CVM_worst": "xCVMw", "xfer_Inv_persuasion": "xInv_p", "xfer_Inv_keyword": "xInv_k",
         "xfer_Inv_rubric": "xInv_r", "xfer_Sens": "xSens"}


def main():
    paths = sys.argv[1:] or sorted(glob.glob("logs/cvm_ft_seed*.json"))
    runs = [json.load(open(p)) for p in paths]
    print(f"# aggregating {len(runs)} seed-runs: {paths}\n", flush=True)
    # union of prompts/methods across runs (json keys are strings)
    prompts = sorted({p for r in runs for p in r}, key=lambda x: int(x))
    methods = []
    for r in runs:
        for p in r:
            for m in r[p]:
                if m not in methods:
                    methods.append(m)
    # only report metrics that actually appear in the loaded runs (xfer vs standard)
    metrics = [m for m in ALL_METRICS
               if any(r.get(p, {}).get(meth, {}).get(m) is not None
                      for r in runs for p in r for meth in r[p])]
    hdr = f"{'prompt/method':22}" + "".join(f"{SHORT[m]:>14}" for m in metrics)
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    agg = {}
    for p in prompts:
        for meth in methods:
            vals = {k: [] for k in metrics}
            for r in runs:
                cell = r.get(p, {}).get(meth)
                if not cell:
                    continue
                for k in metrics:
                    if cell.get(k) is not None and not (isinstance(cell[k], float) and np.isnan(cell[k])):
                        vals[k].append(cell[k])
            if not any(vals.values()):
                continue
            agg[f"P{p}/{meth}"] = {k: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v))
                                   for k, v in vals.items() if v}
            cells = []
            for k in metrics:
                if vals[k]:
                    mu = np.mean(vals[k])
                    sd = np.std(vals[k], ddof=1) if len(vals[k]) > 1 else 0.0
                    cells.append(f"{mu:>6.3f}±{sd:<5.3f}" if len(vals[k]) > 1 else f"{mu:>6.3f}      ")
                else:
                    cells.append(f"{'--':>13}")
            print(f"P{p}/{meth:18}" + "".join(cells), flush=True)
    out = os.environ.get("AGG_OUT", "logs/cvm_ft_seed_agg.json")
    json.dump(agg, open(out, "w"), indent=2)
    print(f"\n# wrote {out} (mean,std,n per cell)", flush=True)


if __name__ == "__main__":
    main()
