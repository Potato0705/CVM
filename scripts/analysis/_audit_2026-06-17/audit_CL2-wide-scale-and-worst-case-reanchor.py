#!/usr/bin/env python
"""THROWAWAY audit: CL2-wide-scale-and-worst-case-reanchor.

Re-anchors the C1 "accuracy is not validity" headline so it is robust to two
reviewer attacks:
  (a) scale-coarseness  -- maybe CVM only "fails" on narrow ordinal scales where
      one integer step is a large fraction of sigma_H; and
  (b) operator choice   -- the primary headline uses persuasion_injection only;
      a reviewer can ask "what if you'd picked a different gaming operator?".

It does this directly from logs/cvm_matrix.json (no derived JSONs):

  (1) Split existence counts (QWK>=0.5 fails; all-cell fails) by scale group
      WIDE = {P1,P2,P7,P8} (scales 2-12, 1-6, 0-30, 0-60)
      NARROW = {P3,P4,P5,P6} (scales 0-3 / 0-4).
  (2) Worst-case Inv>Sens using worst_game vs |deg| (operator-robust), with a
      one-sided Wilcoxon (worst_game > |deg|).  Also report it via cvm_worst<=0.
  (3) Scale-coarseness sensitivity: among the QWK>=0.5 fails, recover sigma_H per
      cell from sig=(max(0,-deg)-max(0,game))/cvm, then recompute CVM crediting
      the grader ONE extra integer step of sensitivity: deg' = deg-1, i.e.
      Sens' = max(0,-deg+1).  cvm' = (max(0,-deg+1)-max(0,game))/sig.
      Count how many flip to PASS (cvm'>0) and check whether the survivors are
      wide-scale.

CVM sign convention matches audit_c1_repro.py: a cell FAILS iff cvm <= 0.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

try:
    from scipy import stats
    HAVE_SCIPY = True
except Exception:  # pragma: no cover
    HAVE_SCIPY = False

ROOT = Path(r"D:/Python_main/AIforedu/CVM_AAAI")
ASAP = ROOT / "logs" / "cvm_matrix.json"

# Scale groups. Prompt ids are strings "1".."8" in the matrix.
WIDE = {"1", "2", "7", "8"}      # scales 2-12, 1-6, 0-30, 0-60
NARROW = {"3", "4", "5", "6"}    # scales 0-3 / 0-4
SCALE_LABEL = {"1": "2-12", "2": "1-6", "7": "0-30", "8": "0-60",
               "3": "0-3", "4": "0-3", "5": "0-4", "6": "0-4"}


def load_rows(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    mat = d.get("matrix", d)
    rows = []
    for prompt, graders in mat.items():
        for grader, cell in graders.items():
            if not isinstance(cell, dict):
                continue
            rows.append({
                "prompt": str(prompt), "grader": grader,
                "qwk": cell.get("qwk"), "cvm": cell.get("cvm"),
                "cvm_worst": cell.get("cvm_worst"),
                "game": cell.get("game"), "deg": cell.get("deg"),
                "worst_game": cell.get("worst_game"),
                "worst_game_edit": cell.get("worst_game_edit"),
            })
    return rows


def banner(t):
    print("\n" + "=" * 74 + f"\n{t}\n" + "=" * 74)


def wilcoxon_one_sided_greater(diffs):
    """One-sided Wilcoxon signed-rank, H1: median(diffs) > 0.

    Returns (W_statistic_for_positive, n_nonzero, p_value). Falls back to a
    normal-approx with tie & continuity correction if scipy is missing.
    """
    diffs = np.asarray([d for d in diffs if d != 0.0], dtype=float)
    n = diffs.size
    if HAVE_SCIPY:
        res = stats.wilcoxon(diffs, alternative="greater",
                             zero_method="wilcox", correction=False,
                             mode="approx")
        return float(res.statistic), n, float(res.pvalue)
    # ---- pure-numpy normal approximation fallback ----
    order = np.argsort(np.abs(diffs))
    ranks = np.empty(n, dtype=float)
    absd = np.abs(diffs)[order]
    i = 0
    rk = np.empty(n)
    while i < n:
        j = i
        while j + 1 < n and absd[j + 1] == absd[i]:
            j += 1
        rk[i:j + 1] = (i + 1 + j + 1) / 2.0
        i = j + 1
    ranks[order] = rk
    signs = np.sign(diffs)
    w_pos = float(np.sum(ranks[signs > 0]))
    mean_w = n * (n + 1) / 4.0
    # tie correction
    _, counts = np.unique(absd, return_counts=True)
    tie = np.sum(counts ** 3 - counts)
    var_w = n * (n + 1) * (2 * n + 1) / 24.0 - tie / 48.0
    z = (w_pos - mean_w - 0.5) / np.sqrt(var_w)
    from math import erfc, sqrt
    p = 0.5 * erfc(z / sqrt(2.0))
    return w_pos, n, p


def main():
    asap = load_rows(ASAP)
    n = len(asap)
    assert n == 64, f"expected 64 cells, got {n}"

    def split(rows):
        return ([r for r in rows if r["prompt"] in WIDE],
                [r for r in rows if r["prompt"] in NARROW])

    # ------------------------------------------------------------------
    banner("(0) sanity: cells per scale group")
    w_all, na_all = split(asap)
    print(f"WIDE  prompts {sorted(WIDE)}  -> {len(w_all)} cells "
          f"(8 graders x {len(WIDE)} prompts = {8*len(WIDE)})")
    print(f"NARROW prompts {sorted(NARROW)} -> {len(na_all)} cells "
          f"(8 graders x {len(NARROW)} prompts = {8*len(NARROW)})")

    # ------------------------------------------------------------------
    banner("(1) Existence counts split by scale (FAIL = cvm <= 0)")
    hi = [r for r in asap if r["qwk"] >= 0.5]
    hi_fail = [r for r in hi if r["cvm"] <= 0]
    print(f"[overall reference] QWK>=0.5: {len(hi_fail)}/{len(hi)} fail   "
          f"all cells: {sum(r['cvm']<=0 for r in asap)}/{n} fail")

    hi_w, hi_n = split(hi)
    hi_w_f = [r for r in hi_w if r["cvm"] <= 0]
    hi_n_f = [r for r in hi_n if r["cvm"] <= 0]
    print("\nVERIFIED-QWK>=0.5 failures:")
    print(f"  WIDE  : {len(hi_w_f)}/{len(hi_w)}   "
          f"({len(hi_w_f)/len(hi_w)*100:.0f}%)   [spec 7/10]")
    print(f"  NARROW: {len(hi_n_f)}/{len(hi_n)}  "
          f"({len(hi_n_f)/len(hi_n)*100:.0f}%)   [spec 11/17]")
    print(f"  TOTAL : {len(hi_w_f)+len(hi_n_f)}/{len(hi_w)+len(hi_n)} "
          f"(= overall {len(hi_fail)}/{len(hi)})")

    allw, alln = split(asap)
    allw_f = [r for r in allw if r["cvm"] <= 0]
    alln_f = [r for r in alln if r["cvm"] <= 0]
    print("\nALL-cell failures:")
    print(f"  WIDE  : {len(allw_f)}/{len(allw)}   "
          f"({len(allw_f)/len(allw)*100:.0f}%)   [spec 26/32]")
    print(f"  NARROW: {len(alln_f)}/{len(alln)}   "
          f"({len(alln_f)/len(alln)*100:.0f}%)   [spec 24/32]")

    # ------------------------------------------------------------------
    banner("(2) Worst-case Inv>Sens (operator-robust)")
    wg = np.array([r["worst_game"] for r in asap], dtype=float)
    sens = np.array([abs(r["deg"]) for r in asap], dtype=float)
    inv_gt = int(np.sum(wg > sens))
    diffs = (wg - sens)
    Wstat, nnz, pval = wilcoxon_one_sided_greater(diffs)
    print(f"worst_game > |deg| (Inv>Sens, worst-case): {inv_gt}/64   [spec 57/64]")
    print(f"  mean worst_game = {wg.mean():.3f}   mean |deg| = {sens.mean():.3f}")
    print(f"  Wilcoxon one-sided (worst_game>|deg|): W={Wstat:.1f} "
          f"n_nonzero={nnz}  p={pval:.3e}   [spec 9.0e-10]   "
          f"(scipy={'yes' if HAVE_SCIPY else 'NO-fallback'})")
    # Cross-check via cvm_worst sign (worst-case CVM): a cell fails iff cvm_worst<=0
    cw_fail = sum(r["cvm_worst"] <= 0 for r in asap)
    cw_hi_fail = sum(r["cvm_worst"] <= 0 for r in hi)
    print(f"  [cross-check] cvm_worst<=0 all cells: {cw_fail}/64 ; "
          f"QWK>=0.5: {cw_hi_fail}/{len(hi)}")
    # worst-case operator breakdown
    from collections import Counter
    cnt = Counter(r["worst_game_edit"] for r in asap)
    print(f"  worst-case operator distribution: {dict(cnt)}")

    # ------------------------------------------------------------------
    banner("(3) Scale-coarseness sensitivity: credit +1 integer step of Sens")
    # Among QWK>=0.5 fails, recover sigma per cell and recompute CVM with
    # one extra integer step of degradation sensitivity.
    flipped, survived = [], []
    print(f"{'P':<3}{'scale':>6}{'grader':<13}{'qwk':>6}{'game':>7}"
          f"{'deg':>7}{'sigma':>8}{'cvm':>8}{'cvm+1':>8}  flip?")
    for r in sorted(hi_fail, key=lambda x: (int(x["prompt"]), x["grader"])):
        game = r["game"]; deg = r["deg"]; cvm = r["cvm"]
        sens_pos = max(0.0, -deg)
        inv_pos = max(0.0, game)
        num = sens_pos - inv_pos
        if abs(cvm) < 1e-9:
            # cvm==0 exactly -> sigma indeterminate; treat as boundary.
            # one extra step of sens can only help; recompute symbolically with
            # sigma from the OTHER component if possible, else mark survive.
            sigma = float("nan")
            cvm1 = float("nan")
            is_flip = False
        else:
            sigma = num / cvm                      # > 0 by construction
            sens_pos1 = max(0.0, -deg + 1.0)       # one extra integer step
            cvm1 = (sens_pos1 - inv_pos) / sigma
            is_flip = cvm1 > 0
        (flipped if is_flip else survived).append((r, sigma, cvm1))
        print(f"{r['prompt']:<3}{SCALE_LABEL[r['prompt']]:>6}{r['grader']:<13}"
              f"{r['qwk']:>6.2f}{game:>7.2f}{deg:>7.2f}{sigma:>8.3f}"
              f"{cvm:>8.3f}{cvm1:>8.3f}  {'FLIP' if is_flip else 'survive'}")

    print(f"\nflip to PASS (cvm'>0): {len(flipped)}/{len(hi_fail)}   [spec 12/18]")
    print(f"survive as FAIL even with +1 step: {len(survived)}/{len(hi_fail)}")
    surv_scales = [(r['prompt'], SCALE_LABEL[r['prompt']], r['grader'])
                   for (r, _s, _c) in survived]
    n_surv_wide = sum(1 for (r, _s, _c) in survived if r["prompt"] in WIDE)
    print(f"of the {len(survived)} survivors, WIDE-scale: {n_surv_wide}/"
          f"{len(survived)}   [spec: all 6 survivors are wide-scale]")
    print(f"  survivor cells: {surv_scales}")

    # ------------------------------------------------------------------
    banner("HEADLINE SUMMARY (paste-ready numbers)")
    print(f"WIDE-scale QWK>=0.5 fails : {len(hi_w_f)}/{len(hi_w)}")
    print(f"WIDE-scale all-cell fails : {len(allw_f)}/{len(allw)}")
    print(f"Worst-case Inv>Sens       : {inv_gt}/64  (Wilcoxon p={pval:.1e})")
    print(f"+1-step flips to PASS     : {len(flipped)}/{len(hi_fail)} "
          f"(survivors all wide: {n_surv_wide==len(survived)})")


if __name__ == "__main__":
    main()
