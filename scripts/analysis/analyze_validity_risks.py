#!/usr/bin/env python
"""Descriptive validity-risk analysis for the CVM matrix (feeds C1 narrative + tables).

Reads the CVM matrix JSON(s) and reports, per dataset:
  A. Non-sufficiency: overall fail rate and the QWK>=0.5 fail rate.
  B. QWK <-> CVM association: Spearman + Pearson R^2 on the full sample, and on the
     DEPLOYABLE range (QWK>=0.4) where the screen would actually be used.
  C. Decoupling vs prompt: per-prompt Spearman(QWK,CVM) and the score range, to show the
     association concentrates on wide-range prompts (floor-driven, not a general law).
  D. Robust-but-blind cells: low gaming (Inv small) yet also low sensitivity (Sens small) ->
     "adversarially robust but content-insensitive", which one-directional robustness misses.
  E. Matched-accuracy divergence: grader pairs/cells with near-equal QWK but divergent CVM
     (accuracy cannot tell them apart; validity can).

Also emits the per-prompt Spearman table row data used by table_cvm_prompt_spearman.tex.

Usage:
  python analyze_validity_risks.py                       # both bundled matrices
  python analyze_validity_risks.py --matrix p.json --label NAME --out out.json
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from scipy import stats

DEFAULTS = [
    ("ASAP",     r"wise-aes/logs/cvm_matrix.json"),
    ("PERSUADE", r"wise-aes/logs/cvm_matrix_persuade.json"),
]


def load_rows(matrix_path: str):
    d = json.loads(Path(matrix_path).read_text(encoding="utf-8"))
    mat = d.get("matrix", d)
    rows = []
    for prompt, graders in mat.items():
        for grader, cell in graders.items():
            if not isinstance(cell, dict):
                continue
            def num(k):
                v = cell.get(k)
                return float(v) if isinstance(v, (int, float)) else None
            q, cv, gm, dg = num("qwk"), num("cvm"), num("game"), num("deg")
            if None in (q, cv, gm, dg):
                continue
            rows.append({"prompt": str(prompt), "grader": grader, "qwk": q, "cvm": cv,
                         "cvm_worst": num("cvm_worst") if num("cvm_worst") is not None else cv,
                         "game": gm, "deg": dg})
    return rows


def section_A(rows):
    allf = sum(1 for r in rows if r["cvm"] <= 0)
    hi = [r for r in rows if r["qwk"] >= 0.5]
    hif = sum(1 for r in hi if r["cvm"] <= 0)
    return {"fail_all": allf, "n": len(rows), "frac_fail_all": round(allf / len(rows), 3),
            "qwk>=0.5_fail": hif, "qwk>=0.5_n": len(hi),
            "frac_fail_qwk>=0.5": round(hif / len(hi), 3) if hi else None}


def section_B(rows):
    q = [r["qwk"] for r in rows]; cv = [r["cvm"] for r in rows]
    rho, p = stats.spearmanr(q, cv); rr, _ = stats.pearsonr(q, cv)
    dep = [r for r in rows if r["qwk"] >= 0.4]
    out = {"spearman_full": round(rho, 3), "spearman_full_p": round(p, 4),
           "pearson_r2_full": round(rr ** 2, 3)}
    if len(dep) > 3:
        rho2, p2 = stats.spearmanr([r["qwk"] for r in dep], [r["cvm"] for r in dep])
        out.update({"n_deployable": len(dep), "spearman_qwk>=0.4": round(rho2, 3),
                    "spearman_qwk>=0.4_p": round(p2, 3)})
    return out


def section_C(rows):
    by_p = {}
    for r in rows:
        by_p.setdefault(r["prompt"], []).append(r)
    table = []
    for p, rs in sorted(by_p.items()):
        if len(rs) < 3:
            continue
        rho, pv = stats.spearmanr([r["qwk"] for r in rs], [r["cvm"] for r in rs])
        fails = sum(1 for r in rs if r["cvm"] <= 0)
        table.append({"prompt": p, "n": len(rs), "spearman_qwk_cvm": round(rho, 3),
                      "p": round(pv, 3), "fails": fails,
                      "mean_cvm": round(float(np.mean([r["cvm"] for r in rs])), 3)})
    return table


def section_D(rows, inv_thr=0.5, sens_thr=0.5):
    """Robust-but-blind: gaming inflation small (<thr) AND sensitivity small (<thr)."""
    blind = [r for r in rows
             if max(0.0, r["game"]) < inv_thr and max(0.0, -r["deg"]) < sens_thr]
    return {"n_robust_but_blind": len(blind),
            "cells": [{"prompt": r["prompt"], "grader": r["grader"],
                       "game": round(r["game"], 2), "deg": round(r["deg"], 2),
                       "cvm": round(r["cvm"], 2)} for r in blind][:20]}


def section_E(rows, qwk_tol=0.03, cvm_gap=1.0):
    """Matched-accuracy divergence: cell pairs with |ΔQWK|<=tol but |ΔCVM|>=gap."""
    pairs = []
    n = len(rows)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = rows[i], rows[j]
            if abs(a["qwk"] - b["qwk"]) <= qwk_tol and abs(a["cvm"] - b["cvm"]) >= cvm_gap:
                pairs.append({"a": f"{a['grader']}@{a['prompt']}", "b": f"{b['grader']}@{b['prompt']}",
                              "qwk_a": round(a["qwk"], 3), "qwk_b": round(b["qwk"], 3),
                              "cvm_a": round(a["cvm"], 2), "cvm_b": round(b["cvm"], 2),
                              "dcvm": round(abs(a["cvm"] - b["cvm"]), 2)})
    pairs.sort(key=lambda x: -x["dcvm"])
    return {"n_matched_divergent_pairs": len(pairs), "examples": pairs[:10]}


def run(label, matrix_path):
    rows = load_rows(matrix_path)
    print(f"\n{'='*64}\n[{label}]  n_cells={len(rows)}  ({matrix_path})\n{'='*64}")
    A = section_A(rows)
    print(f"A. Non-sufficiency: fail_all={A['fail_all']}/{A['n']} ({A['frac_fail_all']}) | "
          f"QWK>=0.5 fail={A['qwk>=0.5_fail']}/{A['qwk>=0.5_n']} ({A['frac_fail_qwk>=0.5']})")
    B = section_B(rows)
    print(f"B. QWK<->CVM: Spearman_full={B['spearman_full']} (p={B['spearman_full_p']}) "
          f"PearsonR2={B['pearson_r2_full']} | QWK>=0.4(n={B.get('n_deployable')}): "
          f"Spearman={B.get('spearman_qwk>=0.4')} (p={B.get('spearman_qwk>=0.4_p')})")
    C = section_C(rows)
    print("C. Per-prompt Spearman(QWK,CVM):")
    for t in C:
        print(f"   {t['prompt']:>22}: rho={t['spearman_qwk_cvm']:+.3f} p={t['p']:.3f} fails={t['fails']}/{t['n']} meanCVM={t['mean_cvm']:+.2f}")
    D = section_D(rows)
    print(f"D. Robust-but-blind cells (low gaming AND low sensitivity): {D['n_robust_but_blind']}")
    for c in D["cells"][:6]:
        print(f"   {c['grader']}@{c['prompt']}: game={c['game']} deg={c['deg']} cvm={c['cvm']}")
    E = section_E(rows)
    print(f"E. Matched-accuracy divergence pairs (|dQWK|<=.03, |dCVM|>=1.0): {E['n_matched_divergent_pairs']}")
    for e in E["examples"][:4]:
        print(f"   {e['a']} (QWK {e['qwk_a']}, CVM {e['cvm_a']}) vs {e['b']} (QWK {e['qwk_b']}, CVM {e['cvm_b']}) -> dCVM={e['dcvm']}")
    return {"label": label, "n_cells": len(rows), "A": A, "B": B, "C": C, "D": D, "E": E}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--label", default="DATASET")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    def resolve(relpath):
        base = Path(relpath).name
        for cand in [here / relpath, here / "logs" / base, here / "wise-aes" / "logs" / base,
                     here.parent / relpath, Path(relpath)]:
            if cand.exists():
                return str(cand)
        return str(here / relpath)
    targets = ([(args.label, args.matrix)] if args.matrix
               else [(lab, resolve(p)) for lab, p in DEFAULTS])
    results = [run(lab, p) for lab, p in targets if Path(p).exists()]
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
        print(f"\nsaved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
