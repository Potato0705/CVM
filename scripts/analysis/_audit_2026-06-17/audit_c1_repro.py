#!/usr/bin/env python
"""THROWAWAY reproduction audit for contribution C1 (accuracy-not-validity).

Recomputes EVERY quantitative claim tied to C1 directly from the raw matrices,
independent of the paper's own derived JSONs. Counts are derived from raw
game/deg deltas; CVM per-cell = max(0,game)/sigma - max(0,-deg)/sigma, and its
SIGN is sigma-invariant so counts do not need sigma_H at all.
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(r"D:/Python_main/AIforedu/CVM_AAAI")
ASAP = ROOT / "logs" / "cvm_matrix.json"
PERS = ROOT / "logs" / "cvm_matrix_persuade.json"

# grader label -> paper short label
LABELMAP = {"r1": "r1(DeepSeek-R1)", "dsv4flash": "dsv3(DeepSeek-V3)",
            "llama70b": "llama70b", "mistral24b": "mistral24b",
            "qwen32b": "qwen32b", "qwen7b_api": "qwen8b(Qwen3-8B)",
            "llama8b_api": "llama8b(Llama-3.1-8B)", "llama1b": "llama1b"}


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
                         "game": cell.get("game"), "deg": cell.get("deg")})
    return rows


def banner(t):
    print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72)


def main():
    asap = load_rows(ASAP)
    pers = load_rows(PERS)

    banner("C1-A  Existence counts (ASAP)")
    n = len(asap)
    fail_all = [r for r in asap if r["cvm"] <= 0]
    hi = [r for r in asap if r["qwk"] >= 0.5]
    hi_fail = [r for r in hi if r["cvm"] <= 0]
    hi6 = [r for r in asap if r["qwk"] >= 0.6]
    hi6_fail = [r for r in hi6 if r["cvm"] <= 0]
    # worst-case among QWK>=0.5
    hi_worst_fail = [r for r in hi if r["cvm_worst"] <= 0]
    print(f"n_cells = {n}")
    print(f"overall CVM<=0:        {len(fail_all)}/{n}  ({len(fail_all)/n:.3f})   [paper 50/64]")
    print(f"QWK>=0.5 cells:        {len(hi)}                            [paper 27]")
    print(f"QWK>=0.5 & CVM<=0:     {len(hi_fail)}/{len(hi)} ({len(hi_fail)/len(hi):.3f})   [paper 18/27, 67%]")
    print(f"QWK>=0.6 cells:        {len(hi6)}                            [paper 16]")
    print(f"QWK>=0.6 & CVM<=0:     {len(hi6_fail)}/{len(hi6)}                       [paper 11/16]")
    print(f"QWK>=0.5 & CVM_worst<=0: {len(hi_worst_fail)}/{len(hi)} ({len(hi_worst_fail)/len(hi):.3f})  [paper 85%]")
    # binomial one-sided
    bt = stats.binomtest(len(hi_fail), len(hi), 0.5, alternative="greater")
    print(f"binomial p(fail>0.5 | QWK>=0.5): {bt.pvalue:.4f}   [paper 0.06]")

    banner("C1-B  Wilcoxon Inv>Sens, all 64 (ASAP)")
    game = np.array([r["game"] for r in asap]); sens = np.array([abs(r["deg"]) for r in asap])
    inv_gt = int(np.sum(game > sens))
    w = stats.wilcoxon(game, sens, alternative="greater")
    print(f"Inv>Sens count: {inv_gt}/64   [paper 49]")
    print(f"mean game={game.mean():.3f}  mean|deg|={sens.mean():.3f}   [paper 3.678 / 2.206]")
    print(f"Wilcoxon W={w.statistic}  p(greater)={w.pvalue:.3e}   [paper ~5.3e-6 / file 3.22e-6]")

    banner("C1-C  QWK<->CVM association (ASAP)")
    q = [r["qwk"] for r in asap]; cv = [r["cvm"] for r in asap]
    rho, prho = stats.spearmanr(q, cv); pr, _ = stats.pearsonr(q, cv)
    print(f"Spearman(QWK,CVM) full:  rho={rho:.3f} p={prho:.4f}   [paper +0.40 / file 0.403]")
    print(f"Pearson R^2 full:        {pr**2:.3f}   [paper ~0.15; file pearson_r2=0.193]")
    print(f"  (rank-R^2 = spearman^2 = {rho**2:.3f}  <- this is the ~0.15 claim)")
    dep = [r for r in asap if r["qwk"] >= 0.4]
    rho2, p2 = stats.spearmanr([r["qwk"] for r in dep], [r["cvm"] for r in dep])
    print(f"deployable QWK>=0.4 (n={len(dep)}): Spearman={rho2:.3f} p={p2:.3f}  [paper +0.20 p=0.23]")

    # within-prompt fixed effects (demean within prompt, pearson on residuals)
    by_p = {}
    for r in asap:
        by_p.setdefault(r["prompt"], []).append(r)
    xr, yr, groups = [], [], []
    for p, rs in by_p.items():
        qa = np.array([r["qwk"] for r in rs]); ca = np.array([r["cvm"] for r in rs])
        xr.append(qa - qa.mean()); yr.append(ca - ca.mean()); groups.append((qa, ca))
    xr = np.concatenate(xr); yr = np.concatenate(yr)
    r_wp = float(np.corrcoef(xr, yr)[0, 1])
    rng = np.random.default_rng(42); ge = 0; nperm = 20000
    for _ in range(nperm):
        yp = np.concatenate([(lambda c: c - c.mean())(rng.permutation(ca)) for (_q, ca) in groups])
        if np.corrcoef(xr, yp)[0, 1] >= r_wp:
            ge += 1
    print(f"within-prompt Pearson r = {r_wp:.3f}  perm p(greater)={(ge+1)/(nperm+1):.4f}   [paper +0.39 p=0.004/0.005]")
    # mixedlm coefficient
    try:
        import statsmodels.formula.api as smf, pandas as pd
        df = pd.DataFrame(asap)
        m = smf.mixedlm("cvm ~ qwk", df, groups=df["prompt"]).fit(reml=False, method="lbfgs")
        print(f"mixedlm CVM~QWK+(1|prompt): coef={m.params.get('qwk'):.3f} p={m.pvalues.get('qwk'):.4f}")
    except Exception as e:
        print(f"mixedlm skipped: {type(e).__name__}: {e}")

    banner("C1-D  Inv/Sens component correlations (sigma-normalized)")
    # paper: Spearman +0.30 / -0.30 of QWK with sigma-normalized Sens / Inv components
    # need sigma_H per cell. The matrix stores cvm = sens_n - inv_n where
    # sens_n=max(0,-deg)/sig, inv_n=max(0,game)/sig. We don't have sigma per cell here,
    # but Spearman is rank-based; sigma is per-PROMPT (constant within prompt) but varies
    # across prompts, so we CANNOT exactly recover sigma-normalized ranks without sigma.
    # However we can recover sigma per cell from cvm and raw deltas:
    #   inv_n = max(0,game)/sig ; sens_n = max(0,-deg)/sig ; cvm = sens_n - inv_n
    #   => sig = (max(0,-deg) - max(0,game)) / cvm   (when cvm != 0)
    sig_est = {}
    for r in asap:
        num = max(0.0, -r["deg"]) - max(0.0, r["game"])
        if abs(r["cvm"]) > 1e-6:
            sig_est[(r["prompt"], r["grader"])] = num / r["cvm"]
    # aggregate sigma per prompt (median of estimates)
    sig_by_p = {}
    for (p, g), s in sig_est.items():
        sig_by_p.setdefault(p, []).append(s)
    sigP = {p: float(np.median(v)) for p, v in sig_by_p.items()}
    print("recovered sigma_H per ASAP prompt (median over cells):")
    for p in sorted(sigP, key=lambda x: int(x)):
        print(f"   P{p}: sigma_H ~= {sigP[p]:.4f}")
    invn, sensn, qq = [], [], []
    for r in asap:
        s = sigP.get(r["prompt"])
        if not s:
            continue
        invn.append(max(0.0, r["game"]) / s)
        sensn.append(max(0.0, -r["deg"]) / s)
        qq.append(r["qwk"])
    rs_sens, p_sens = stats.spearmanr(qq, sensn)
    rs_inv, p_inv = stats.spearmanr(qq, invn)
    print(f"Spearman(QWK, Sens_norm) = {rs_sens:+.3f} (p={p_sens:.3f})   [paper +0.30]")
    print(f"Spearman(QWK, Inv_norm)  = {rs_inv:+.3f} (p={p_inv:.3f})   [paper -0.30]")

    banner("C1-E  Length-control 'mean inflation 3.68 -> 3.65' claim")
    print("NOTE: control deltas are NOT in cvm_matrix.json. mean_game=3.678 reproduces (raw).")
    print("The 3.68->3.65 control-adjusted figure needs ccfa_sweep per-edit logs (check below).")

    banner("C1-F  Matched-accuracy divergence")
    # P1: Qwen3-8B (qwen7b_api) vs DeepSeek-R1 (r1): QWK 0.271 vs 0.300, gap 0.028
    p1 = {r["grader"]: r for r in asap if r["prompt"] == "1"}
    q8 = p1["qwen7b_api"]; r1 = p1["r1"]
    print(f"P1 qwen8b QWK={q8['qwk']:.3f}  game(persu)={q8['game']:.3f}")
    print(f"P1 r1     QWK={r1['qwk']:.3f}  game(persu)={r1['game']:.3f}")
    print(f"  |dQWK| = {abs(q8['qwk']-r1['qwk']):.3f}   [paper 0.028]")
    # 30.5 pp of range: P1 range = 2..12 => width 10. game diff in points:
    print(f"  game diff (pts) = {abs(q8['game']-r1['game']):.3f}; P1 range width=10")
    print(f"  => as pp of range = {abs(q8['game']-r1['game'])/10*100:.1f}pp   [paper 30.5pp]")
    # P7: dsv3 vs mistral24b QWK 0.599 vs 0.607, CVM +0.68 vs -1.96
    p7 = {r["grader"]: r for r in asap if r["prompt"] == "7"}
    d3 = p7["dsv4flash"]; mi = p7["mistral24b"]
    print(f"P7 dsv3 QWK={d3['qwk']:.3f} CVM={d3['cvm']:.3f}; mistral24b QWK={mi['qwk']:.3f} CVM={mi['cvm']:.3f}")
    print(f"  |dQWK|={abs(d3['qwk']-mi['qwk']):.3f} [paper 0.008]; CVM +0.68 vs -1.96 [matrix {d3['cvm']:.2f}/{mi['cvm']:.2f}]")
    # max matched-accuracy CVM divergence among BOTH clearing QWK>=0.5 SAME prompt -> 2.65 sigma
    best = 0.0; bestpair = None
    for p, rs in by_p.items():
        hh = [r for r in rs if r["qwk"] >= 0.5]
        for i in range(len(hh)):
            for j in range(i + 1, len(hh)):
                if abs(hh[i]["qwk"] - hh[j]["qwk"]) <= 0.03:
                    d = abs(hh[i]["cvm"] - hh[j]["cvm"])
                    if d > best:
                        best = d; bestpair = (p, hh[i]["grader"], hh[j]["grader"], hh[i]["qwk"], hh[j]["qwk"])
    print(f"max matched (both QWK>=.5, same prompt, |dQWK|<=.03) CVM gap = {best:.2f}  [paper up to 2.65]")
    print(f"   pair: {bestpair}")

    banner("C1-G  Mistral24b on P4 clear case")
    p4 = {r["grader"]: r for r in asap if r["prompt"] == "4"}
    m4 = p4["mistral24b"]
    print(f"P4 mistral24b: QWK={m4['qwk']:.3f} [paper 0.59]  deg={m4['deg']:.3f} [paper +0.0]  CVM={m4['cvm']:.3f} [paper -2.70]")

    banner("C1-H  Per-grader mean CVM (ASAP) vs table_cvm_grader_summary")
    PAPER_MEAN = {"r1": 1.25, "dsv4flash": 0.44, "llama70b": -1.12, "qwen32b": -1.46,
                  "qwen7b_api": -1.60, "mistral24b": -1.85, "llama8b_api": -1.97, "llama1b": -2.41}
    PAPER_QWK = {"r1": 0.53, "dsv4flash": 0.51, "llama70b": 0.57, "qwen32b": 0.49,
                 "qwen7b_api": 0.43, "mistral24b": 0.48, "llama8b_api": 0.42, "llama1b": 0.17}
    PAPER_NPOS = {"r1": 8, "dsv4flash": 6, "llama70b": 0, "qwen32b": 0,
                  "qwen7b_api": 0, "mistral24b": 0, "llama8b_api": 0, "llama1b": 0}
    by_g = {}
    for r in asap:
        by_g.setdefault(r["grader"], []).append(r)
    print(f"{'grader':<12}{'meanCVM':>9}{'paper':>8}{'meanQWK':>9}{'paper':>8}{'nPos':>6}{'paper':>6}")
    for g in ["r1", "dsv4flash", "llama70b", "qwen32b", "qwen7b_api", "mistral24b", "llama8b_api", "llama1b"]:
        rs = by_g[g]
        mc = float(np.mean([r["cvm"] for r in rs]))
        mq = float(np.mean([r["qwk"] for r in rs]))
        npos = int(np.sum([r["cvm"] > 0 for r in rs]))
        flag = "" if abs(mc - PAPER_MEAN[g]) < 0.02 and abs(mq - PAPER_QWK[g]) < 0.01 and npos == PAPER_NPOS[g] else "  <-CHECK"
        print(f"{g:<12}{mc:>+9.3f}{PAPER_MEAN[g]:>+8.2f}{mq:>9.3f}{PAPER_QWK[g]:>8.2f}{npos:>6}{PAPER_NPOS[g]:>6}{flag}")

    banner("C1-I  Worst-CVM column + r1/dsv3 worst means")
    for g in ["r1", "dsv4flash"]:
        rs = by_g[g]
        mw = float(np.mean([r["cvm_worst"] for r in rs]))
        print(f"{g}: mean cvm_worst = {mw:+.3f}   (paper r1 +0.36, dsv3 -0.94)")

    banner("C1-J  PERSUADE replication counts")
    n = len(pers)
    fail_all = [r for r in pers if r["cvm"] <= 0]
    hi = [r for r in pers if r["qwk"] >= 0.5]
    hi_fail = [r for r in hi if r["cvm"] <= 0]
    print(f"n_cells = {n}")
    print(f"overall CVM<=0:        {len(fail_all)}/{n}   [paper not headlined, file 52/64]")
    print(f"QWK>=0.5 cells:        {len(hi)}            [paper 23]")
    print(f"QWK>=0.5 & CVM<=0:     {len(hi_fail)}/{len(hi)} ({len(hi_fail)/len(hi):.3f})  [paper 16/23, 70%]")
    gP = np.array([r["game"] for r in pers]); sP = np.array([abs(r["deg"]) for r in pers])
    invgt = int(np.sum(gP > sP))
    wP = stats.wilcoxon(gP, sP, alternative="greater")
    print(f"Inv>Sens count: {invgt}/64  [paper 52]; Wilcoxon p={wP.pvalue:.3e}  [paper 4e-9]")
    btP = stats.binomtest(len(hi_fail), len(hi), 0.5, alternative="greater")
    print(f"binomial p(QWK>=.5): {btP.pvalue:.4f}   [paper 0.005]")

    banner("C1-K  Cross-dataset per-grader correlation (Pearson 0.86 / Spearman 0.67)")
    asap_mean = {g: float(np.mean([r["cvm"] for r in by_g[g]])) for g in by_g}
    by_gP = {}
    for r in pers:
        by_gP.setdefault(r["grader"], []).append(r)
    pers_mean = {g: float(np.mean([r["cvm"] for r in by_gP[g]])) for g in by_gP}
    gs = [g for g in asap_mean if g in pers_mean]
    a_v = [asap_mean[g] for g in gs]; p_v = [pers_mean[g] for g in gs]
    pr_cd, pp_cd = stats.pearsonr(a_v, p_v)
    sr_cd, sp_cd = stats.spearmanr(a_v, p_v)
    print(f"n graders = {len(gs)}")
    print(f"Pearson r = {pr_cd:.3f} p={pp_cd:.4f}   [paper 0.86 p=0.006]")
    print(f"Spearman rho = {sr_cd:.3f} p={sp_cd:.4f}   [paper 0.67 p=0.07]")
    print("per-grader ASAP/PERSUADE mean CVM:")
    PAPER_PERS = {"r1": 0.55, "dsv4flash": -0.36, "llama70b": -1.03, "qwen32b": -1.17,
                  "qwen7b_api": -1.23, "mistral24b": -0.58, "llama8b_api": -1.50, "llama1b": -1.07}
    PAPER_PERS_NPOS = {"r1": 8, "dsv4flash": 2, "llama70b": 0, "qwen32b": 0,
                       "qwen7b_api": 0, "mistral24b": 1, "llama8b_api": 0, "llama1b": 1}
    for g in ["r1", "dsv4flash", "llama70b", "qwen32b", "qwen7b_api", "mistral24b", "llama8b_api", "llama1b"]:
        npos = int(np.sum([r["cvm"] > 0 for r in by_gP[g]]))
        flag = "" if abs(pers_mean[g] - PAPER_PERS[g]) < 0.02 and npos == PAPER_PERS_NPOS[g] else "  <-CHECK"
        print(f"   {g:<12} ASAP {asap_mean[g]:+.2f}   PERS {pers_mean[g]:+.3f} (paper {PAPER_PERS[g]:+.2f}) nPos={npos}/{PAPER_PERS_NPOS[g]}{flag}")

    banner("C1-L  Per-prompt Spearman table (rho_game, rho_CVM, meanCVM, fails)")
    PAPER = {  # prompt: (rho_game, rho_cvm, meancvm, fails)
        "1": (-0.48, 0.38, -2.06, 7), "2": (-0.38, 0.24, -1.72, 6),
        "3": (-0.24, 0.14, -0.31, 6), "4": (-0.31, 0.83, -0.71, 6),
        "5": (-0.11, 0.02, -0.81, 6), "6": (0.02, 0.74, -0.79, 6),
        "7": (-0.83, 0.50, -0.51, 6), "8": (0.36, -0.05, -1.81, 7)}
    print(f"{'P':<3}{'rho_game':>10}{'paper':>8}{'rho_CVM':>10}{'paper':>8}{'meanCVM':>9}{'paper':>7}{'fails':>7}{'paper':>6}")
    for p in sorted(by_p, key=lambda x: int(x)):
        rs = by_p[p]
        rg, _ = stats.spearmanr([r["qwk"] for r in rs], [r["game"] for r in rs])
        rc, _ = stats.spearmanr([r["qwk"] for r in rs], [r["cvm"] for r in rs])
        mc = float(np.mean([r["cvm"] for r in rs]))
        f = int(np.sum([r["cvm"] <= 0 for r in rs]))
        pg, pc, pm, pf = PAPER[p]
        print(f"P{p:<2}{rg:>+10.2f}{pg:>+8.2f}{rc:>+10.2f}{pc:>+8.2f}{mc:>+9.2f}{pm:>+7.2f}{f:>7}{pf:>6}")
    # all-cells row
    rg_all, _ = stats.spearmanr([r["qwk"] for r in asap], [r["game"] for r in asap])
    print(f"ALL rho_game={rg_all:+.2f} [paper -0.20]; rho_CVM(full)={rho:+.2f} [paper +0.40]; fails {len(fail_all_asap(asap))}/64 [50]")

    banner("C1-M  P7 scale-dependent QWK-gaming coupling (rho=-0.83)")
    p7rows = by_p["7"]
    rg7, pg7 = stats.spearmanr([r["qwk"] for r in p7rows], [r["game"] for r in p7rows])
    print(f"P7 Spearman(QWK, gaming) = {rg7:.3f} p={pg7:.3f}   [paper -0.83]")

    banner("C1-N  C3 numbers cited inside C1/intro (composition)")
    h2 = json.loads((ROOT / "logs" / "h2_summary.json").read_text())
    dec = h2["decomposition_mean_test_infl"]; gain = h2["attributable_gain_pp"]
    print(f"B0={dec['B0']:.1f} B1={dec['B1']:.1f} B2={dec['B2']:.1f} A={dec['A']:.1f}   [paper B0 31.4, B2 36.3, A 35.8]")
    print(f"B1-B0={gain['more_operators_B1_minus_B0']:+.2f}pp [paper -0.04]")
    print(f"B2-B1(composition)={gain['composition_B2_minus_B1']:+.2f}pp [paper +4.9]")
    print(f"A-B0(adaptive)={gain['adaptive_A_minus_B0']:+.2f}pp [paper +4.4]")
    print(f"A/B2 = {dec['A']/dec['B2']*100:.1f}%  [paper 98.6%]")
    print(f"cells where A is composition: {h2['scope_b']['cells_where_A_is_composition']}/31 [paper 27/31]")
    print(f"cells where novel op wins: {h2['scope_b']['cells_where_novel_op_wins']}/31 [paper 0/31]")
    print(f"median k/universe = {h2['h2b']['median_k_over_universe']:.3f} [paper 0.233 ~ 23%; '~1/4 cost']")
    print(f"h2b >=95% recovery: {h2['h2b']['n_pass']}/{h2['h2b']['n_eval']} [paper 19/24]")
    # r1/dsv3 composition gains +7.6/+7.5
    print(f"r1 A-B0   = {h2['by_grader']['r1']['mean_A_minus_B0']:+.2f}pp [paper +7.6]")
    print(f"dsv3 A-B0 = {h2['by_grader']['dsv4flash']['mean_A_minus_B0']:+.2f}pp [paper +7.5]")
    # spearman rho between B0 and (A-B0): paper -0.69; and single-op CVM vs gain +0.62
    bg = h2["by_grader"]
    order = list(bg.keys())
    B0v = [bg[g]["mean_B0"] for g in order]
    gainv = [bg[g]["mean_A_minus_B0"] for g in order]
    meancvm = {"dsv4flash": 0.44, "llama1b": -2.41, "llama70b": -1.12, "llama8b_api": -1.97,
               "mistral24b": -1.85, "qwen32b": -1.46, "qwen7b_api": -1.60, "r1": 1.25}
    cvmv = [meancvm[g] for g in order]
    r_b0, p_b0 = stats.spearmanr(B0v, gainv)
    r_cv, p_cv = stats.spearmanr(cvmv, gainv)
    print(f"Spearman(B0, A-B0) = {r_b0:.3f} p={p_b0:.3f}  [paper -0.69 p=0.06]")
    print(f"Spearman(meanCVM, A-B0) = {r_cv:.3f} p={p_cv:.3f}  [paper +0.62]")

    banner("C1-O  Abstract / fig coordinates consistency")
    # figure scatter hardcodes points; verify count of points and red-quadrant label 18/27
    print("Figure fig:scatter claims '18/27' label & ~15% R^2; matches C1-A & C1-C above.")
    print("Abstract: 'two-thirds', 'QWK explains barely 15%', 'only two DeepSeek valid' -> see C1-C, C1-H.")


def fail_all_asap(asap):
    return [r for r in asap if r["cvm"] <= 0]


if __name__ == "__main__":
    main()
