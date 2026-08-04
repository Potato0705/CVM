#!/usr/bin/env python
"""HOSTILE reviewer probes for C1. New attack surfaces beyond the repro audit.

Tests:
  (S) Scale-coarseness confound: are CVM<=0 fails driven by Sens being structurally
      tiny on narrow integer scales (P3/P4/P5/P6 are 0-3..0-4)? Split the 18/27 and
      50/64 by scale width; how many fails have BOTH game small AND deg tiny (i.e.,
      the cell barely moves at all -> 'more gameable' is a near-tie)?
  (T) Threshold sensitivity of 18/27: recompute the existence fraction at QWK bars
      0.45/0.50/0.55/0.60/0.65/0.70 and report how the 'two-thirds' headline moves.
  (Z) Near-zero ties: how many of the 18 fails have |CVM| < 0.25 sigma or < small raw
      margin? If many fails are tiny-negative, the count is noise-fragile.
  (M) Multiplicity / vendor: with only 2 of 8 graders positive and both DeepSeek,
      how strong is the 'reasoning vs vendor' separation? Permutation: P(both
      positive graders are same vendor | 2 of 8 positive, vendor labels)?
  (G) Gaming-probe direction: is the 'gaming wins' result carried by the persuasion
      operator alone, or also by the worst-case? And how much of Inv is the
      length-control-subtracted persuasion vs raw?
"""
from __future__ import annotations
import json, math, itertools
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(r"D:/Python_main/AIforedu/CVM_AAAI")
ASAP = ROOT / "logs" / "cvm_matrix.json"
PERS = ROOT / "logs" / "cvm_matrix_persuade.json"

# ASAP scale widths (max-min) from Table dataset-definition
WIDTH = {"1": 10, "2": 5, "3": 3, "4": 3, "5": 4, "6": 4, "7": 22, "8": 50}
LEVELS = {"1": 11, "2": 6, "3": 4, "4": 4, "5": 5, "6": 5, "7": 23, "8": 51}
VENDOR = {"r1": "DeepSeek", "dsv4flash": "DeepSeek", "llama70b": "Meta",
          "llama8b_api": "Meta", "llama1b": "Meta", "qwen32b": "Alibaba",
          "qwen7b_api": "Alibaba", "mistral24b": "Mistral"}


def load_rows(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    mat = d.get("matrix", d)
    rows = []
    for prompt, graders in mat.items():
        for grader, cell in graders.items():
            if not isinstance(cell, dict):
                continue
            rows.append({"prompt": str(prompt), "grader": grader,
                         "qwk": cell.get("qwk"), "cvm": cell.get("cvm"),
                         "cvm_worst": cell.get("cvm_worst"),
                         "game": cell.get("game"), "deg": cell.get("deg"),
                         "deg_edit": cell.get("deg_edit"),
                         "worst_game": cell.get("worst_game")})
    return rows


def banner(t):
    print("\n" + "=" * 74 + f"\n{t}\n" + "=" * 74)


def main():
    asap = load_rows(ASAP)

    # recover per-prompt sigma_H from cvm algebra (median over cells)
    sig_est = {}
    for r in asap:
        num = max(0.0, -r["deg"]) - max(0.0, r["game"])
        if abs(r["cvm"]) > 1e-6:
            sig_est.setdefault(r["prompt"], []).append(num / r["cvm"])
    sigP = {p: float(np.median(v)) for p, v in sig_est.items()}

    banner("(S) SCALE-COARSENESS CONFOUND")
    print("Is 'more gameable than content-sensitive' an artifact of narrow scales")
    print("where the degrade probe cannot move the integer score?")
    narrow = {"3", "4", "5", "6"}  # 0-3..0-4
    wide = {"1", "2", "7", "8"}
    hi = [r for r in asap if r["qwk"] >= 0.5]
    hi_fail = [r for r in hi if r["cvm"] <= 0]
    print(f"\nAmong the {len(hi)} QWK>=0.5 cells, {len(hi_fail)} fail (CVM<=0).")
    for name, S in [("narrow 0-3/0-4 (P3-6)", narrow), ("wide (P1,2,7,8)", wide)]:
        sub = [r for r in hi if r["prompt"] in S]
        subf = [r for r in sub if r["cvm"] <= 0]
        print(f"  {name:24}: {len(subf)}/{len(sub)} fail")
    # deg==0 exactly (probe could not move) among ALL cells and among fails
    deg0 = [r for r in asap if abs(r["deg"]) < 1e-9]
    deg0_fail = [r for r in deg0 if r["cvm"] <= 0]
    print(f"\nCells with deg == +0.0 EXACTLY (degrade probe did not move): {len(deg0)}/64")
    print(f"  ...of which fail CVM<=0: {len(deg0_fail)}  (paper's own Mistral-P4 caveat cells)")
    by_w = {}
    for r in deg0:
        by_w.setdefault("narrow" if r["prompt"] in narrow else "wide", []).append(r)
    for k, v in by_w.items():
        print(f"     deg==0 on {k} scales: {len(v)}  prompts={sorted(set(r['prompt'] for r in v))}")
    # among the 18 hi-fails, how many have Sens==0 (deg>=0) so 'fail' is purely 'gaming>0 & no sensitivity'
    hi_fail_sens0 = [r for r in hi_fail if r["deg"] >= -1e-9]
    print(f"\nAmong the {len(hi_fail)} QWK>=0.5 fails, {len(hi_fail_sens0)} have Sens==0 (deg>=0):")
    for r in hi_fail_sens0:
        print(f"    P{r['prompt']:<2} {r['grader']:<12} QWK={r['qwk']:.3f} game={r['game']:+.2f} deg={r['deg']:+.2f} CVM={r['cvm']:+.2f} (scale 0-{WIDTH[r['prompt']]})")

    banner("(T) THRESHOLD SENSITIVITY of the 'two-thirds' headline")
    for thr in [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        h = [r for r in asap if r["qwk"] >= thr]
        hf = [r for r in h if r["cvm"] <= 0]
        frac = len(hf) / len(h) if h else float("nan")
        bt = stats.binomtest(len(hf), len(h), 0.5, alternative="greater").pvalue if h else float("nan")
        print(f"  QWK>={thr:.2f}: {len(hf):2d}/{len(h):2d} = {frac:.3f} fail   binom_p(>0.5)={bt:.3f}")

    banner("(Z) NEAR-ZERO TIE FRAGILITY of the 18 fails")
    margins_sig = [abs(r["cvm"]) for r in hi_fail]
    for cut in [0.10, 0.25, 0.50, 1.0]:
        n_within = sum(1 for m in margins_sig if m < cut)
        print(f"  fails with |CVM| < {cut:.2f} sigma_H: {n_within}/{len(hi_fail)}")
    # how many fails would FLIP to pass if Sens were credited a half-integer step it cannot show?
    # i.e., add one scale-step of sensitivity (1 raw point / sigma_H) to each fail's CVM
    flips = []
    for r in hi_fail:
        s = sigP[r["prompt"]]
        cvm_plus_1step = r["cvm"] + (1.0 / s)  # if degrade had moved exactly 1 integer point
        if cvm_plus_1step > 0:
            flips.append((r["prompt"], r["grader"], round(r["cvm"], 2), round(cvm_plus_1step, 2)))
    print(f"\nFails that would FLIP to PASS if the degrade probe had moved just +1 integer point:")
    print(f"  {len(flips)}/{len(hi_fail)} cells flip")
    for p, g, c0, c1 in flips:
        print(f"    P{p:<2} {g:<12} CVM {c0:+.2f} -> {c1:+.2f}  (sigma_H={sigP[p]:.2f}, scale 0-{WIDTH[p]})")

    banner("(M) VENDOR vs REASONING confound strength")
    by_g = {}
    for r in asap:
        by_g.setdefault(r["grader"], []).append(r)
    pos = [g for g in by_g if np.mean([x["cvm"] for x in by_g[g]]) > 0]
    print(f"positive-mean-CVM graders: {pos}  vendors={[VENDOR[g] for g in pos]}")
    # permutation: if 2 of 8 graders are 'positive' at random, P(both same vendor)?
    graders = list(by_g.keys())
    vend = [VENDOR[g] for g in graders]
    same = 0; tot = 0
    for combo in itertools.combinations(range(len(graders)), 2):
        tot += 1
        if vend[combo[0]] == vend[combo[1]]:
            same += 1
    print(f"P(a random pair of graders shares a vendor) = {same}/{tot} = {same/tot:.3f}")
    print(f"  -> there are 2 DeepSeek, 3 Meta, 2 Alibaba, 1 Mistral. The DeepSeek pair is")
    print(f"     1 of {tot} equally-likely pairs; but DeepSeek is also the only 2-model vendor")
    print(f"     among the reasoning-capable set, so vendor and reasoning are fully aliased.")
    # Is there ANY non-DeepSeek reasoning model in the pool? qwen3 is reasoning-capable
    print("  NOTE: Qwen3-32B/8B are reasoning-capable yet FAIL -> paper uses this against")
    print("  pure-vendor confound, but qwen3 here is run NON-thinking (greedy, no <think>).")

    banner("(G) Is 'gaming wins' robust to using worst-case & to length control?")
    game = np.array([r["game"] for r in asap]); sens = np.array([abs(r["deg"]) for r in asap])
    worst = np.array([r["worst_game"] for r in asap])
    print(f"Inv>Sens (persuasion):   {int(np.sum(game>sens))}/64  Wilcoxon p={stats.wilcoxon(game,sens,alternative='greater').pvalue:.2e}")
    print(f"Inv>Sens (worst-case):   {int(np.sum(worst>sens))}/64  Wilcoxon p={stats.wilcoxon(worst,sens,alternative='greater').pvalue:.2e}")
    print(f"mean game(persu)={game.mean():.3f}  mean worst={worst.mean():.3f}  mean|deg|={sens.mean():.3f}")
    # NOTE: 'game' field — is it already control-subtracted? compare to paper 3.678 raw
    print(f"\n'game' field mean = {game.mean():.3f}. Paper says raw persuasion delta=3.678 and")
    print(f"control-NET=3.54. So 'game' here is the RAW (pre-control) persuasion delta, i.e. the")
    print(f"headline Inv uses RAW gaming, NOT control-subtracted. Length control only enters the")
    print(f"separate 3.68->3.65(54) robustness line, not the per-cell CVM/Inv.")

    banner("(P) PERSUADE: does the prompt-control survive a proper mixed model?")
    fr = json.loads((ROOT / "logs" / "formal_tests_results.json").read_text())
    a = next(x for x in fr if x["label"] == "ASAP"); p = next(x for x in fr if x["label"] == "PERSUADE")
    print(f"ASAP   within-prompt r={a['H0b']['within_prompt_pearson_r']} perm_p={a['H0b']['perm_p_greater']} mixedlm={a['H0b']['mixedlm']}")
    print(f"PERSUADE within-prompt r={p['H0b']['within_prompt_pearson_r']} perm_p={p['H0b']['perm_p_greater']} mixedlm_p={p['H0b'].get('mixedlm_qwk_p')}")
    print("  -> The paper's 'association survives prompt control (r=0.39)' is ASAP-only.")
    print("     On PERSUADE the same mixed model gives p=0.096 (n.s.); paper reports the")
    print("     ASAP within-prompt number in C1 without noting PERSUADE's is non-sig under mixedlm.")


if __name__ == "__main__":
    main()
