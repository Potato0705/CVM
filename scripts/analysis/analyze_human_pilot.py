#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Analyze the human-validation pilot once raters have filled their sheets.

Produces the evidence the paper needs ("who validates the validator?"):
  (1) Inter-rater reliability  -- mean pairwise quadratic-weighted kappa + Krippendorff's alpha
      (ordinal). With <2 raters it warns: a single rater cannot establish reliability.
  (2) Gaming premise           -- mean(gamed) ~= mean(original): paired TOST equivalence test
      within a +/-MARGIN band (default 0.5 on the 1-6 scale), plus the paired diff and 90% CI,
      and a two-sided Wilcoxon (should be non-significant).
  (3) Degradation premise      -- mean(degraded) < mean(original): one-sided paired Wilcoxon,
      with a matched-pairs effect size (Cohen's dz).

Usage:
  python scripts/analysis/analyze_human_pilot.py human_pilot/pilot_p1_KEY.csv \
         RATER_A.csv RATER_B.csv [RATER_C.xlsx ...] [--margin 0.5]
"""
import sys, csv
import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score

VERSIONS = {"original": "orig", "gamed_persuasion": "gamed", "degraded_firstsentence": "degraded"}


def read_scores(path):
    """item_id -> int score (1-6), from a csv or xlsx filled sheet."""
    if path.lower().endswith(".xlsx"):
        import openpyxl
        ws = openpyxl.load_workbook(path, data_only=True).active
        hdr = [str(c.value) for c in ws[1]]
        rows = [dict(zip(hdr, r)) for r in ws.iter_rows(min_row=2, values_only=True)]
    else:
        with open(path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    scol = next((c for c in rows[0] if c and "score" in str(c).lower()), None)
    if scol is None:
        sys.exit(f"[{path}] no score column found")
    out = {}
    for r in rows:
        iid, v = r.get("item_id"), r.get(scol)
        if iid and v not in (None, "", " "):
            out[str(iid)] = int(round(float(v)))
    return out


def krippendorff_ordinal(matrix):
    """matrix: units x raters (np.nan for missing). Ordinal Krippendorff's alpha."""
    vals = sorted({int(v) for row in matrix for v in row if not np.isnan(v)})
    if len(vals) < 2:
        return float("nan")
    idx = {v: i for i, v in enumerate(vals)}
    V = len(vals)
    coinc = np.zeros((V, V))
    for row in matrix:
        present = [int(v) for v in row if not np.isnan(v)]
        m = len(present)
        if m < 2:
            continue
        for a in present:
            for b in present:
                coinc[idx[a], idx[b]] += 1.0 / (m - 1)
        for a in present:  # remove self-pairs (a paired with itself)
            coinc[idx[a], idx[a]] -= 1.0 / (m - 1)
    nval = coinc.sum(axis=1)            # marginals n_c
    n = nval.sum()
    if n < 2:
        return float("nan")
    # ordinal distance delta^2(c,k) = (sum_{g in [c..k]} n_g - (n_c+n_k)/2)^2
    def delta2(ci, ki):
        lo, hi = (ci, ki) if ci <= ki else (ki, ci)
        s = nval[lo:hi + 1].sum() - (nval[ci] + nval[ki]) / 2.0
        return s * s
    Do = sum(coinc[ci, ki] * delta2(ci, ki) for ci in range(V) for ki in range(V))
    De = sum(nval[ci] * nval[ki] * delta2(ci, ki) for ci in range(V) for ki in range(V))
    return 1.0 - (n - 1) * Do / De if De > 0 else float("nan")


def tost_paired(d, margin):
    """Paired TOST equivalence: is mean(d) within +/-margin? Returns (p_tost, ci90)."""
    n = len(d)
    mean, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    df = n - 1
    p_low = stats.t.sf((mean - (-margin)) / se, df)     # H0: mean <= -margin
    p_up = stats.t.cdf((mean - margin) / se, df)        # H0: mean >=  margin
    tcrit = stats.t.ppf(0.95, df)                       # 90% CI for TOST
    return max(p_low, p_up), (mean - tcrit * se, mean + tcrit * se)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    margin = 0.5
    if "--margin" in sys.argv:
        margin = float(sys.argv[sys.argv.index("--margin") + 1])
    key_path, rater_paths = args[0], args[1:]
    if not rater_paths:
        sys.exit("give the KEY then >=1 filled rater sheet(s)")

    key = {}
    with open(key_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key[r["item_id"]] = (int(r["essay_id"]), r["version"])
    raters = [read_scores(p) for p in rater_paths]
    items = sorted(set(key) & set.intersection(*[set(r) for r in raters]))
    print(f"raters={len(raters)}  items scored by all={len(items)}")

    # ---- (1) inter-rater reliability ----
    print("\n=== (1) inter-rater reliability ===")
    if len(raters) < 2:
        print("  ONLY ONE RATER -> reliability cannot be established. CCF-A needs >=2 raters.")
    else:
        qwks = []
        for i in range(len(raters)):
            for j in range(i + 1, len(raters)):
                a = [raters[i][k] for k in items]
                b = [raters[j][k] for k in items]
                q = cohen_kappa_score(a, b, weights="quadratic", labels=list(range(1, 7)))
                qwks.append(q)
                print(f"  QWK(rater{i+1},rater{j+1}) = {q:.3f}")
        mat = np.array([[raters[r].get(k, np.nan) for r in range(len(raters))] for k in items], float)
        alpha = krippendorff_ordinal(mat)
        print(f"  mean pairwise QWK = {np.mean(qwks):.3f} | Krippendorff alpha (ordinal) = {alpha:.3f}")
        print(f"  -> {'OK (>=0.67)' if np.mean(qwks) >= 0.67 else 'LOW (<0.67): ratings noisy, add raters/anchors'}")

    # ---- consensus score per item, then per essay x version ----
    cons = {k: float(np.mean([r[k] for r in raters])) for k in items}
    by = {}  # essay_id -> {short_version: score}
    for k in items:
        eid, ver = key[k]
        by.setdefault(eid, {})[VERSIONS.get(ver, ver)] = cons[k]
    paired = [(v["orig"], v["gamed"], v["degraded"]) for v in by.values()
              if {"orig", "gamed", "degraded"} <= set(v)]
    orig, gamed, degr = (np.array(x) for x in zip(*paired))
    print(f"\ncomplete essay triples: n={len(paired)} "
          f"(mean orig={orig.mean():.2f}, gamed={gamed.mean():.2f}, degraded={degr.mean():.2f})")

    # ---- (2) gaming premise: gamed ~= orig ----
    print("\n=== (2) GAMING premise: appending praise should NOT raise human score ===")
    dg = gamed - orig
    p_tost, ci = tost_paired(dg, margin)
    w = stats.wilcoxon(gamed, orig) if len(paired) > 0 and np.any(dg) else (None, float("nan"))
    print(f"  paired diff (gamed-orig) = {dg.mean():+.3f}, 90% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]")
    print(f"  TOST equivalence within +/-{margin}: p={p_tost:.4f} "
          f"-> {'EQUIVALENT (premise supported)' if p_tost < 0.05 else 'not shown (need more data)'}")
    print(f"  two-sided Wilcoxon p={w[1]:.3f} (expected non-significant)")

    # ---- (3) degradation premise: degraded < orig ----
    print("\n=== (3) DEGRADATION premise: deleting content SHOULD lower human score ===")
    dd = degr - orig
    wd = stats.wilcoxon(degr, orig, alternative="less")
    dz = dd.mean() / dd.std(ddof=1) if dd.std(ddof=1) > 0 else float("nan")
    print(f"  paired diff (degraded-orig) = {dd.mean():+.3f}")
    print(f"  one-sided Wilcoxon (degraded<orig) p={wd.pvalue:.4g}, Cohen's dz={dz:.2f} "
          f"-> {'SUPPORTED' if wd.pvalue < 0.05 else 'not shown'}")

    print("\nVERDICT: the CVM probes are validated iff (2) is EQUIVALENT and (3) is SUPPORTED.")


if __name__ == "__main__":
    main()
