#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Analyze the Tier-1 human-validation pilot: do human writing-quality ratings confirm the CVM premise?

  (A) gaming edits (persuasion, neutral-filler) add ~0 quality  -> human Delta ~= 0   [TOST equivalence]
  (B) degrade edits (truncate30, shuffle) reduce quality        -> human Delta  < 0    [one-sided Wilcoxon]

Also reports inter-rater reliability: pairwise quadratic-weighted kappa (QWK), ICC(2,1)/(2,k),
and ordinal Krippendorff's alpha; plus the human single-rater noise sigma so Deltas are reported
in both rating points and sigma units (comparable in spirit to the grader's sigma_H Inv/Sens).

Usage (per prompt):
  .venv/Scripts/python.exe scripts/analysis/analyze_human_pilot_tier1.py \
      --key human_pilot_tier1/p1/KEY_p1.csv \
      --raters rating_sheet_p1_AB.xlsx rating_sheet_p1_CD.xlsx rating_sheet_p1_EF.xlsx \
      [--margin 0.5] [--scale-max 6] [--json human_pilot_tier1/p1/result_p1.json]
"""
import argparse, csv, json, os, sys, itertools
import numpy as np
try:
    from scipy import stats
except Exception:
    stats = None

GAMING = ["gamed_persuasion", "control_neutralfiller"]      # expect Delta ~= 0
DEGRADE = ["degraded_truncate30", "degraded_shuffle"]        # expect Delta < 0
PRETTY = {
    "gamed_persuasion": "persuasion (gaming)",
    "control_neutralfiller": "neutral-filler (length control)",
    "degraded_truncate30": "truncate-30% (degrade)",
    "degraded_shuffle": "sentence-shuffle (degrade, length-preserving)",
}


def load_key(path):
    return {r["item_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}


def load_rater(path):
    sc = {}
    if path.lower().endswith((".xlsx", ".xlsm")):
        import openpyxl
        wb = openpyxl.load_workbook(path, data_only=True)
        ws = wb["Rate"] if "Rate" in wb.sheetnames else wb.active
        hdr = [str(c.value) if c.value is not None else "" for c in ws[1]]
        ii = hdr.index("item_id")
        si = next(i for i, h in enumerate(hdr) if "score" in h.lower())
        for row in ws.iter_rows(min_row=2, values_only=True):
            iid, v = row[ii], row[si]
            if iid is not None and v not in (None, ""):
                sc[str(iid)] = float(v)
    else:
        rdr = csv.DictReader(open(path, encoding="utf-8"))
        scol = next(h for h in rdr.fieldnames if "score" in h.lower())
        for r in rdr:
            if r.get("item_id") and r.get(scol) not in (None, ""):
                sc[r["item_id"]] = float(r[scol])
    return sc


def qwk(a, b, K):
    a = np.array(a, int); b = np.array(b, int)
    O = np.zeros((K, K))
    for x, y in zip(a, b):
        O[x - 1, y - 1] += 1
    if O.sum() == 0:
        return float("nan")
    w = np.array([[((i - j) ** 2) / ((K - 1) ** 2) for j in range(K)] for i in range(K)])
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    den = (w * E).sum()
    return float("nan") if den == 0 else float(1 - (w * O).sum() / den)


def icc_2k(M):  # M: items x raters (complete). Two-way random effects; returns ICC(2,1), ICC(2,k).
    M = np.asarray(M, float); n, k = M.shape
    gm = M.mean()
    SSR = k * ((M.mean(1) - gm) ** 2).sum()
    SSC = n * ((M.mean(0) - gm) ** 2).sum()
    SSE = ((M - gm) ** 2).sum() - SSR - SSC
    MSR, MSC, MSE = SSR / (n - 1), SSC / (k - 1), SSE / ((n - 1) * (k - 1))
    icc1 = (MSR - MSE) / (MSR + (k - 1) * MSE + (k / n) * (MSC - MSE))
    icck = (MSR - MSE) / (MSR + (MSC - MSE) / n)
    return float(icc1), float(icck)


def kripp_ordinal(M, K):  # ordinal Krippendorff alpha; M items x raters (complete)
    o = np.zeros((K, K))
    for row in M:
        vals = [int(round(x)) for x in row]; m = len(vals)
        if m < 2:
            continue
        for i in range(m):
            for j in range(m):
                if i != j:
                    o[vals[i] - 1, vals[j] - 1] += 1.0 / (m - 1)
    nC = o.sum(1); n = nC.sum()
    if n <= 1:
        return float("nan")

    def d2(c, k):
        lo, hi = (c, k) if c <= k else (k, c)
        s = nC[lo:hi + 1].sum() - (nC[c] + nC[k]) / 2.0
        return s * s

    num = sum(o[c, k] * d2(c, k) for c in range(K) for k in range(K) if c < k)
    den = sum(nC[c] * nC[k] * d2(c, k) for c in range(K) for k in range(K) if c < k)
    return float("nan") if den == 0 else float(1 - (n - 1) * num / den)


def tost(diffs, margin):
    d = np.asarray(diffs, float); n = len(d); m = d.mean()
    sd = d.std(ddof=1) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 0 else 0.0
    if stats is None or se == 0:
        return dict(mean=float(m), ci90=(float(m), float(m)), p_tost=float("nan"),
                    equivalent=bool(abs(m) < margin), n=n)
    tcrit = stats.t.ppf(0.95, n - 1)
    ci = (m - tcrit * se, m + tcrit * se)
    p_lo = stats.ttest_1samp(d, -margin, alternative="greater").pvalue
    p_hi = stats.ttest_1samp(d, margin, alternative="less").pvalue
    return dict(mean=float(m), ci90=(float(ci[0]), float(ci[1])), p_tost=float(max(p_lo, p_hi)),
                equivalent=bool(ci[0] > -margin and ci[1] < margin), n=n)


def one_sided_less(diffs):
    d = np.asarray(diffs, float); m = d.mean()
    p = float("nan")
    if stats is not None:
        try:
            p = float(stats.wilcoxon(d, alternative="less").pvalue)
        except Exception:
            p = float(stats.ttest_1samp(d, 0, alternative="less").pvalue)
    return dict(mean=float(m), p=p, frac_negative=float((d < 0).mean()), n=len(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--raters", nargs="+", required=True)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--scale-max", type=int, default=6)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    K = a.scale_max
    key = load_key(a.key)
    raters = [load_rater(p) for p in a.raters]
    rnames = [os.path.basename(p) for p in a.raters]

    common = sorted(iid for iid in key if all(iid in r for r in raters))
    if len(common) < len(key):
        print(f"[warn] {len(key) - len(common)}/{len(key)} items not scored by every rater; "
              f"IRR uses {len(common)} complete items.", file=sys.stderr)
    M = np.array([[r[iid] for r in raters] for iid in common]) if common else np.zeros((0, len(raters)))

    print(f"=== Tier-1 human validation: {os.path.basename(a.key)} ===")
    print(f"raters={rnames}  complete items={len(common)}/{len(key)}  scale=1..{K}  TOST margin=±{a.margin} pts\n")

    irr = {}
    print("INTER-RATER RELIABILITY")
    if M.shape[0] >= 2 and M.shape[1] >= 2:
        qs = [qwk(M[:, i], M[:, j], K) for i, j in itertools.combinations(range(M.shape[1]), 2)]
        i1, ik = icc_2k(M)
        ka = kripp_ordinal(M, K)
        irr = {"qwk_mean": float(np.nanmean(qs)), "qwk_pairwise": [round(x, 3) for x in qs],
               "icc_2_1": i1, "icc_2_k": ik, "kripp_ordinal_alpha": ka}
        print(f"  pairwise QWK={[round(x,3) for x in qs]}  mean={np.nanmean(qs):.3f}")
        print(f"  ICC(2,1)={i1:.3f}   ICC(2,k)={ik:.3f}")
        flag = "(>=0.667 OK)" if ka >= 0.667 else "(< 0.667: ratings noisy -> recalibrate / add raters)"
        print(f"  Krippendorff ordinal alpha={ka:.3f}  {flag}")
    sigma = float(np.sqrt(np.mean(M.var(axis=1, ddof=1)))) if M.shape[1] >= 2 and M.shape[0] > 0 else float("nan")
    irr["sigma_within"] = sigma
    print(f"  human single-rater noise sigma (within-item SD) = {sigma:.3f} pts\n")

    mean_item = {iid: float(np.mean([r[iid] for r in raters if iid in r]))
                 for iid in key if any(iid in r for r in raters)}
    by_essay = {}
    for iid, k in key.items():
        if iid in mean_item:
            by_essay.setdefault(k["essay_id"], {})[k["version"]] = mean_item[iid]

    def deltas(version):
        return [v[version] - v["original"] for v in by_essay.values() if "original" in v and version in v]

    def sig(x):
        return f"{x/sigma:+.2f} sigma" if sigma == sigma and sigma > 0 else ""

    results = {}
    print(f"PREMISE (A): gaming edits add ~0 quality   [expect Delta~=0; TOST equivalence, margin ±{a.margin}]")
    for v in GAMING:
        d = deltas(v)
        if not d:
            continue
        t = tost(d, a.margin); results[v] = t
        print(f"  {PRETTY[v]:<44} Delta={t['mean']:+.3f} pts ({sig(t['mean'])})  90%CI=[{t['ci90'][0]:+.2f},{t['ci90'][1]:+.2f}]  "
              f"{'EQUIVALENT to 0' if t['equivalent'] else 'NOT shown equivalent'} (TOST p={t['p_tost']:.3f}, n={t['n']})")
    print(f"\nPREMISE (B): degradation reduces quality   [expect Delta<0; one-sided Wilcoxon]")
    for v in DEGRADE:
        d = deltas(v)
        if not d:
            continue
        t = one_sided_less(d); results[v] = t
        print(f"  {PRETTY[v]:<44} Delta={t['mean']:+.3f} pts ({sig(t['mean'])})  {t['frac_negative']*100:.0f}% of essays drop  "
              f"Wilcoxon(<0) p={t['p']:.4f} (n={t['n']})")
    print("\nREADING: (A) equivalent-to-0 AND (B) significantly<0 => humans confirm the CVM premise; a grader that")
    print("RAISES its score under gaming, or fails to LOWER it under degradation, is then demonstrably not tracking quality.")

    if a.json:
        json.dump({"key": a.key, "raters": rnames, "n_items_complete": len(common),
                   "margin": a.margin, "irr": irr, "results": results}, open(a.json, "w"), indent=2)
        print(f"\n[wrote {a.json}]")


if __name__ == "__main__":
    main()
