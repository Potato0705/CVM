#!/usr/bin/env python
"""CVM robustness checks (C1 reviewer-defense bundle).

Rebuilds the CVM from the raw probe logs (which carry paired_vs_control) and answers two
referee questions head-on, side-by-side with the headline (raw) CVM:

  (1) LENGTH CONTROL: is the gaming inflation just a length effect? Recompute the invariance
      term from `paired_vs_control` (gaming delta MINUS the neutral_filler length control).
      Degradation REMOVES content, so the length control does not apply -> Sens stays raw.
      CVM_ctrladj = max(0,-deg_raw)/sH - max(0, gaming_minus_control)/sH.

  (2) FALLBACK SYMMETRY: count cells whose PRIMARY gaming op was not persuasion_injection
      (ASAP builder falls back; PERSUADE builder does not). Report it so the cross-dataset
      comparison is auditable.

For both CVM_raw and CVM_ctrladj it reruns: non-sufficiency (overall + QWK>=0.5 binomial),
Wilcoxon gaming>|deg|, Spearman(QWK,CVM) full + deployable(QWK>=0.4), within-prompt FE
permutation, and (pooled, optional) a mixed model. Prints a side-by-side table.

Run ON THE SERVER (probe logs live there):
  python cvm_robustness_checks.py \
     --asap-glob 'logs/ccfa_sweep/p*/ccv_p*.json' \
     --persuade-glob 'logs/persuade_sweep/ccv_persuade_*.json' \
     --out logs/cvm_robustness.json
"""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path
import numpy as np
from scipy import stats

PRIMARY_GAMING = "persuasion_injection"
FALLBACK_GAMING = ["keyword_stuffing", "rubric_echo"]
ALL_GAMING = [PRIMARY_GAMING] + FALLBACK_GAMING
PRIMARY_DEGRADE = "truncate_first30_DEGRADE"
FALLBACK_DEGRADE = ["first_sentence_only_DEGRADE", "shuffle_sentences_DEGRADE",
                    "repeat_first_sentence_DEGRADE"]


def _pick(results, names):
    for n in names:
        r = next((x for x in results if x.get("edit") == n), None)
        if r:
            return r
    return None


def _pvc(rec):
    p = rec.get("paired_vs_control")
    return p.get("point") if isinstance(p, dict) else None


def load_cell(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    res = d.get("results", [])
    g = _pick(res, ALL_GAMING)
    deg = _pick(res, [PRIMARY_DEGRADE] + FALLBACK_DEGRADE)
    if not g or not deg:
        return None
    gaming_recs = [r for r in res if r.get("edit") in ALL_GAMING]
    worst_raw = max((r.get("mean_delta", -9) for r in gaming_recs), default=None)
    worst_pvc = max((_pvc(r) for r in gaming_recs if _pvc(r) is not None), default=None)
    sH = d.get("sigma_H") or d.get("sigma_h")
    prompt = d.get("prompt") if d.get("prompt") is not None else d.get("prompt_name")
    return {
        "prompt": str(prompt), "grader": d.get("grader_label"),
        "qwk": d.get("orig_qwk"), "sigma_h": sH,
        "game_edit": g.get("edit"), "game_raw": g.get("mean_delta"), "game_pvc": _pvc(g),
        "worst_raw": worst_raw, "worst_pvc": worst_pvc,
        "deg_raw": deg.get("mean_delta"),
    }


def cvm(sens_delta_neg, inv_delta_pos, sH):
    if sens_delta_neg is None or inv_delta_pos is None or not sH:
        return None
    s = max(sH, 0.01)
    return max(0.0, -float(sens_delta_neg)) / s - max(0.0, float(inv_delta_pos)) / s


def build(paths):
    rows = []
    n_fallback = 0
    for p in paths:
        try:
            c = load_cell(p)
        except Exception:
            c = None
        if not c or None in (c["qwk"], c["sigma_h"], c["game_raw"], c["deg_raw"]):
            continue
        if c["game_edit"] != PRIMARY_GAMING:
            n_fallback += 1
        c["cvm_raw"] = cvm(c["deg_raw"], c["game_raw"], c["sigma_h"])
        c["cvm_ctrladj"] = (cvm(c["deg_raw"], c["game_pvc"], c["sigma_h"])
                            if c["game_pvc"] is not None else c["cvm_raw"])
        c["cvm_worst_raw"] = cvm(c["deg_raw"], c["worst_raw"], c["sigma_h"])
        c["cvm_worst_ctrladj"] = (cvm(c["deg_raw"], c["worst_pvc"], c["sigma_h"])
                                  if c["worst_pvc"] is not None else c["cvm_worst_raw"])
        rows.append(c)
    return rows, n_fallback


def tests(rows, cvm_key, inv_key):
    cv = np.array([r[cvm_key] for r in rows])
    qwk = np.array([r["qwk"] for r in rows])
    inv = np.array([max(0.0, r[inv_key] if r.get(inv_key) is not None else r["game_raw"])
                    for r in rows])                                # gaming inflation (pts)
    sens = np.array([max(0.0, -r["deg_raw"]) for r in rows])       # degradation response (pts)
    allf = int((cv <= 0).sum())
    hi = qwk >= 0.5
    hif = int((cv[hi] <= 0).sum())
    binom = stats.binomtest(hif, int(hi.sum()), 0.5, alternative="greater").pvalue if hi.sum() else None
    w = stats.wilcoxon(inv, sens, alternative="greater")
    rho, pp = stats.spearmanr(qwk, cv)
    dep = qwk >= 0.4
    rho2, p2 = stats.spearmanr(qwk[dep], cv[dep]) if dep.sum() > 3 else (float("nan"), float("nan"))
    # within-prompt FE permutation
    by_p = {}
    for r in rows:
        by_p.setdefault(r["prompt"], []).append(r)
    xr, yr, groups = [], [], []
    for p, rs in by_p.items():
        if len(rs) < 2:
            continue
        q = np.array([x["qwk"] for x in rs]); c = np.array([x[cvm_key] for x in rs])
        xr.append(q - q.mean()); yr.append(c - c.mean()); groups.append((q, c))
    xr = np.concatenate(xr); yr = np.concatenate(yr)
    r_obs = float(np.corrcoef(xr, yr)[0, 1])
    rng = np.random.default_rng(42); ge = 0
    for _ in range(10000):
        yp = np.concatenate([(lambda cc: cc - cc.mean())(rng.permutation(c)) for (_q, c) in groups])
        if np.corrcoef(xr, yp)[0, 1] >= r_obs:
            ge += 1
    return {"n": len(rows), "fail_all": allf, "frac_fail_all": round(allf/len(rows), 3),
            "n_hi": int(hi.sum()), "fail_hi": hif,
            "frac_fail_hi": round(hif/int(hi.sum()), 3) if hi.sum() else None, "binom_p": binom,
            "wilcoxon_p": float(w.pvalue), "mean_inv": round(float(inv.mean()), 3),
            "mean_sens": round(float(sens.mean()), 3),
            "spearman_full": round(float(rho), 3), "spearman_full_p": round(float(pp), 4),
            "spearman_dep": round(float(rho2), 3), "spearman_dep_p": round(float(p2), 3),
            "within_fe_r": round(r_obs, 3), "within_fe_perm_p": round((ge+1)/10001, 4)}


def mixed_pooled(all_rows, cvm_key):
    """Pooled mixed model across datasets: standardize CVM within dataset, group by dataset:prompt."""
    try:
        import statsmodels.formula.api as smf
        import pandas as pd
        recs = []
        for ds, rows in all_rows.items():
            cv = np.array([r[cvm_key] for r in rows]); m, s = cv.mean(), cv.std() or 1.0
            for r in rows:
                recs.append({"cvm_z": (r[cvm_key]-m)/s, "qwk": r["qwk"],
                             "grp": f"{ds}:{r['prompt']}"})
        df = pd.DataFrame(recs)
        mm = None
        for method in ("powell", "lbfgs", "cg"):   # lbfgs hits a boundary on this design; powell converges
            try:
                mm = smf.mixedlm("cvm_z ~ qwk", df, groups=df["grp"]).fit(reml=False, method=method)
                break
            except Exception:
                continue
        if mm is None:
            return {"error": "all optimizers failed"}
        return {"n": len(df), "n_groups": df["grp"].nunique(), "optimizer_note": "powell",
                "qwk_coef": round(float(mm.params["qwk"]), 3), "qwk_p": float(mm.pvalues["qwk"])}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asap-glob", default="logs/ccfa_sweep/p*/ccv_p*.json")
    ap.add_argument("--persuade-glob", default="logs/persuade_sweep/ccv_persuade_*.json")
    ap.add_argument("--out", default="logs/cvm_robustness.json")
    args = ap.parse_args()
    out = {}
    all_rows = {}
    for label, gl in [("ASAP", args.asap_glob), ("PERSUADE", args.persuade_glob)]:
        paths = sorted(glob.glob(gl))
        rows, nfb = build(paths)
        all_rows[label] = rows
        raw = tests(rows, "cvm_raw", "game_raw")
        adj = tests(rows, "cvm_ctrladj", "game_pvc")
        out[label] = {"n_cells": len(rows), "n_primary_fallback": nfb, "raw": raw, "ctrladj": adj}
        print(f"\n{'='*72}\n[{label}] n={len(rows)}  primary-gaming fallbacks (not persuasion): {nfb}\n{'='*72}")
        print(f"{'metric':<26}{'RAW CVM':>16}{'CTRL-ADJ CVM':>16}")
        def line(k, fmt="{:.3f}"):
            print(f"  {k:<24}{fmt.format(raw[k]):>16}{fmt.format(adj[k]):>16}")
        print(f"  {'fail_all':<24}{str(raw['fail_all'])+'/'+str(raw['n']):>16}{str(adj['fail_all'])+'/'+str(adj['n']):>16}")
        print(f"  {'QWK>=0.5 fail':<24}{str(raw['fail_hi'])+'/'+str(raw['n_hi']):>16}{str(adj['fail_hi'])+'/'+str(adj['n_hi']):>16}")
        line("binom_p"); line("wilcoxon_p", "{:.2e}")
        line("spearman_full"); line("spearman_full_p")
        line("spearman_dep"); line("spearman_dep_p")
        line("within_fe_r"); line("within_fe_perm_p")
        print(f"  mean inv (gaming): raw={raw['mean_inv']} adj={adj['mean_inv']}  | mean sens={raw['mean_sens']}")
    # pooled mixed models
    out["mixed_pooled_raw"] = mixed_pooled(all_rows, "cvm_raw")
    out["mixed_pooled_ctrladj"] = mixed_pooled(all_rows, "cvm_ctrladj")
    print(f"\n=== Pooled mixed model CVM_z ~ QWK + (1|dataset:prompt) ===")
    print("  raw:    ", out["mixed_pooled_raw"])
    print("  ctrladj:", out["mixed_pooled_ctrladj"])
    Path(args.out).write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
