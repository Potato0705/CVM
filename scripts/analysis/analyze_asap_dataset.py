#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Deep feature analysis of the ASAP dataset (training_set_rel3.tsv).
Per essay-set: size, score range/distribution, ceiling (max-score) frequency, essay length,
rater agreement (exact %, QWK, sigma_H with summed-scale detection), genre. Informs ICAG design."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TSV = ROOT / "data" / "raw" / "training_set_rel3.tsv"

GENRE = {  # ASAP public documentation
    1: "argumentative/persuasive (gr7-8)",
    2: "persuasive (gr10, 2 domains)",
    3: "source-dependent / reading-response (gr10)",
    4: "source-dependent / reading-response (gr10)",
    5: "source-dependent / reading-response (gr8)",
    6: "source-dependent / reading-response (gr10)",
    7: "narrative 'patience' (gr7)",
    8: "narrative 'censorship/laughter' (gr10)",
}


def qwk(a, b, lo, hi):
    a = np.asarray(a, int); b = np.asarray(b, int)
    n = hi - lo + 1
    O = np.zeros((n, n))
    for x, y in zip(a, b):
        O[x - lo, y - lo] += 1
    w = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            w[i, j] = ((i - j) ** 2) / ((n - 1) ** 2)
    ah = O.sum(1); bh = O.sum(0); E = np.outer(ah, bh) / O.sum()
    num = (w * O).sum(); den = (w * E).sum()
    return 1 - num / den if den > 0 else float("nan")


def main():
    df = pd.read_csv(TSV, sep="\t", encoding="latin-1")
    print(f"ASAP total rows={len(df)}, columns={list(df.columns)[:12]}...")
    out = []
    for s in range(1, 9):
        d = df[df["essay_set"] == s].copy()
        sc = pd.to_numeric(d["domain1_score"], errors="coerce")
        d = d[sc.notna()]; sc = sc[sc.notna()].astype(int)
        lo, hi = int(sc.min()), int(sc.max())
        wlen = d["essay"].astype(str).str.split().apply(len)
        r1 = pd.to_numeric(d.get("rater1_domain1"), errors="coerce")
        r2 = pd.to_numeric(d.get("rater2_domain1"), errors="coerce")
        m = r1.notna() & r2.notna()
        # scale detection: is domain1 ~ r1+r2 (summed) or ~ r1/r2 (resolved)?
        summed = float(np.nanmean(np.abs(sc[m] - (r1[m] + r2[m])))) if m.any() else float("nan")
        resolved = float(np.nanmean(np.abs(sc[m] - np.maximum(r1[m], r2[m])))) if m.any() else float("nan")
        rmax = float(np.nanmax([r1.max(), r2.max()])) if m.any() else float("nan")
        f = max(1.0, round(hi / rmax)) if rmax and rmax > 0 else 1.0
        diff = (f * (r1[m] - r2[m])).to_numpy(float) if m.any() else np.array([0.0])
        sigma_h = float(np.sqrt(np.mean(diff ** 2)) / np.sqrt(2)) if len(diff) else float("nan")
        exact = float((r1[m] == r2[m]).mean()) if m.any() else float("nan")
        rqwk = qwk(r1[m].astype(int), r2[m].astype(int), int(min(r1[m].min(), r2[m].min())),
                   int(max(r1[m].max(), r2[m].max()))) if m.any() else float("nan")
        dist = sc.value_counts(normalize=True).sort_index()
        rec = {
            "set": s, "genre": GENRE[s], "n": int(len(d)), "range": [lo, hi], "span": hi - lo + 1,
            "score_mean": round(float(sc.mean()), 2), "score_mode": int(sc.mode().iloc[0]),
            "pct_at_max": round(float((sc == hi).mean()) * 100, 1),
            "pct_at_min": round(float((sc == lo).mean()) * 100, 1),
            "len_median": int(wlen.median()), "len_mean": int(wlen.mean()),
            "len_p10_p90": [int(wlen.quantile(.1)), int(wlen.quantile(.9))],
            "rater_scale": "summed(r1+r2)" if summed < resolved else "resolved/single",
            "rater_max": int(rmax) if rmax == rmax else None, "scale_factor_f": f,
            "sigma_H_domain": round(sigma_h, 3), "rater_exact_agree": round(exact, 3),
            "rater_QWK": round(float(rqwk), 3),
            "dist": {int(k): round(float(v), 3) for k, v in dist.items()},
        }
        out.append(rec)

    print("\n" + "=" * 120)
    print(f"{'set':>3} {'genre':<34} {'n':>5} {'range':>8} {'mode':>4} {'@max%':>6} {'@min%':>6} "
          f"{'len_med':>7} {'len_p10-90':>12} {'raterScale':>14} {'sigH':>6} {'exact':>6} {'rQWK':>6}")
    for r in out:
        print(f"{r['set']:>3} {r['genre']:<34} {r['n']:>5} {str(r['range']):>8} {r['score_mode']:>4} "
              f"{r['pct_at_max']:>6} {r['pct_at_min']:>6} {r['len_median']:>7} "
              f"{str(r['len_p10_p90']):>12} {r['rater_scale']:>14} {r['sigma_H_domain']:>6} "
              f"{r['rater_exact_agree']:>6} {r['rater_QWK']:>6}")
    print("=" * 120)
    print("\nScore distributions (normalized):")
    for r in out:
        print(f"  P{r['set']} ({r['range']}): {r['dist']}")
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "asap_feature_analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[saved] logs/asap_feature_analysis.json")


if __name__ == "__main__":
    main()
