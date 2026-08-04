#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Phase 1 aggregation: turn C5 grid JSONs into the generalization matrix + 6-method table.

Reads:
  logs/c5_val_qwen_p1.json            (P1 seed0, 6-method validation)
  logs/c5_grid/qwen/p{P}_{lbl}_s{S}.json
Each file: { "<prompt>": { "<method>": {CVM_seen, CVM_worst, Inv_persuasion_SEEN,
  Inv_keyword_UNSEEN, Inv_rubric_UNSEEN, Sens, QWK, xfer_*}, ... } }

Writes:
  results/c5_sixmethod.csv          method x metric, mean +/- CI over (prompt,seed)
  results/c5_generalization_matrix.csv   contrastive: Inv on SEEN vs UNSEEN vs cross-corpus per prompt
  results/c5_summary.txt
"""
from __future__ import annotations
import json, re
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
GRID = REPO / "logs" / "c5_grid" / "qwen"
VAL = REPO / "logs" / "c5_val_qwen_p1.json"
OUT = REPO / "results"
METRICS = ["CVM_seen", "CVM_worst", "Inv_persuasion_SEEN", "Inv_keyword_UNSEEN",
           "Inv_rubric_UNSEEN", "Sens", "QWK", "xfer_Inv_keyword", "xfer_CVM_worst"]


def load():
    rows = []

    def add(path, seed, src):
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception:
            return
        for prompt, methods in d.items():
            if not isinstance(methods, dict):
                continue
            for method, r in methods.items():
                if not isinstance(r, dict):
                    continue
                row = {"prompt": int(prompt), "method": method, "seed": seed, "src": src}
                row.update({k: r.get(k, np.nan) for k in METRICS})
                rows.append(row)

    if VAL.exists():
        add(VAL, 0, "val_l1.0")   # P1 6-method at lam=1.0 (lambda-too-high reference)
    if GRID.exists():
        for f in sorted(GRID.glob("*.json")):
            m = re.search(r"_s(\d+)\.json$", f.name)
            add(f, int(m.group(1)) if m else 0, "grid_l0.1")
    return pd.DataFrame(rows)


def ci95(s):
    s = s.dropna().values
    if len(s) < 2:
        return (float(s[0]) if len(s) else np.nan, np.nan, np.nan)
    rng = np.random.default_rng(0)
    bs = [s[rng.integers(0, len(s), len(s))].mean() for _ in range(2000)]
    return float(s.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    df = load()
    OUT.mkdir(parents=True, exist_ok=True)
    if df.empty:
        print("no grid data yet")
        return
    df.to_csv(OUT / "c5_grid_raw.csv", index=False)
    gdf = df[df.src == "grid_l0.1"]    # tuned-lambda runs = the headline
    vdf = df[df.src == "val_l1.0"]     # P1 6-method @lam=1.0 reference
    lines = [f"C5 GRID AGGREGATE  grid(lam=0.1): rows={len(gdf)} prompts={sorted(gdf.prompt.unique())}; "
             f"val(lam=1.0): prompts={sorted(vdf.prompt.unique())}", ""]

    # ---- 6-method ablation @lam=0.1 ----
    six = {"acc", "aug", "augplus", "nosens", "noinv", "contrastive"}
    have6 = [p for p in gdf.prompt.unique() if six.issubset(set(gdf[gdf.prompt == p].method))]
    lines.append(f"[6-method ablation @lam=0.1] prompts with all 6: {sorted(have6)}")
    if have6:
        tbl = gdf[gdf.prompt.isin(have6)].groupby("method")[
            ["CVM_seen", "CVM_worst", "Inv_keyword_UNSEEN", "Sens", "QWK"]].mean()
        order = [m for m in ["acc", "aug", "augplus", "nosens", "noinv", "contrastive"] if m in tbl.index]
        tbl.loc[order].to_csv(OUT / "c5_sixmethod.csv")
        lines.append(tbl.loc[order].round(3).to_string())
    else:
        lines.append("  (none complete yet; P7/P8 6-method pending)")
    if len(vdf):
        lines += ["[reference: P1 6-method @lam=1.0 (too aggressive)]",
                  vdf.groupby("method")[["CVM_worst", "QWK"]].mean().round(3).to_string()]
    lines.append("")

    # ---- generalization matrix @lam=0.1: contrastive, per prompt ----
    con = gdf[gdf.method == "contrastive"].groupby("prompt")[
        ["Inv_persuasion_SEEN", "Inv_keyword_UNSEEN", "Inv_rubric_UNSEEN",
         "xfer_Inv_keyword", "CVM_worst", "Sens", "QWK"]].mean()
    con.to_csv(OUT / "c5_generalization_matrix.csv")
    lines += ["[generalization matrix @lam=0.1] contrastive (trained on persuasion only):",
              "  Inv: persuasion=SEEN, keyword/rubric=UNSEEN attack, xfer=UNSEEN corpus (PERSUADE)",
              con.round(3).to_string(), ""]

    # ---- headline @lam=0.1: contrastive vs acc, per prompt ----
    piv = gdf.groupby(["prompt", "method"])[["CVM_worst", "QWK"]].mean().reset_index()
    a = piv[piv.method == "acc"].set_index("prompt")
    c = piv[piv.method == "contrastive"].set_index("prompt")
    common = sorted(set(a.index) & set(c.index))
    if common:
        dcvm = (c.loc[common, "CVM_worst"] - a.loc[common, "CVM_worst"]).mean()
        dqwk = (c.loc[common, "QWK"] - a.loc[common, "QWK"]).mean()
        lines += [f"[headline @lam=0.1] contrastive vs acc over prompts {common}:",
                  f"   mean delta CVM_worst = {dcvm:+.3f}   mean delta QWK = {dqwk:+.3f}"]
        for p in common:
            lines.append(f"     P{p}: CVM_worst {a.loc[p,'CVM_worst']:+.3f}->{c.loc[p,'CVM_worst']:+.3f}   "
                         f"QWK {a.loc[p,'QWK']:.3f}->{c.loc[p,'QWK']:.3f}")

    # ---- multi-seed variance for contrastive (key robustness check) ----
    cg = gdf[gdf.method == "contrastive"]
    cnt = cg.groupby("prompt")["seed"].nunique()
    multi = cnt[cnt > 1].index.tolist()
    if multi:
        agg = cg[cg.prompt.isin(multi)].groupby("prompt").agg(
            n_seed=("seed", "nunique"),
            CVMw_mean=("CVM_worst", "mean"), CVMw_min=("CVM_worst", "min"), CVMw_max=("CVM_worst", "max"),
            QWK_mean=("QWK", "mean"), QWK_min=("QWK", "min"), QWK_max=("QWK", "max"))
        lines += ["", "[seed variance: contrastive, prompts with >1 seed (mean/min/max over seeds)]",
                  agg.round(3).to_string()]
    txt = "\n".join(lines)
    (OUT / "c5_summary.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
