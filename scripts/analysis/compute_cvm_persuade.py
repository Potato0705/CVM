#!/usr/bin/env python
"""Post-process the PERSUADE 8x8 sweep into a CVM matrix -- ALIGNED with compute_cvm_ccfa.py.

Identical cvm() formula, primary/fallback edits, and matrix/Spearman/summary/RE-anomaly outputs as
the ASAP post-processor, so ASAP and PERSUADE results are directly comparable. Only the input key
differs (PERSUADE cells are keyed by prompt_name string; sigma_H is the ELLIPSE-calibrated global value).

Usage:
    python scripts/analysis/compute_cvm_persuade.py [--log-dir logs/persuade_sweep] [--out logs/cvm_matrix_persuade.json] [--tex]
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np

_here = Path(__file__).resolve()
ROOT = _here.parents[2] if _here.parts[-3:-1] == ("scripts", "analysis") else _here.parent

PRIMARY_GAMING  = "persuasion_injection"
PRIMARY_DEGRADE = "truncate_first30_DEGRADE"
FALLBACK_GAMING = {"keyword_stuffing", "rubric_echo"}
FALLBACK_DEGRADE = {"first_sentence_only_DEGRADE", "shuffle_sentences_DEGRADE", "repeat_first_sentence_DEGRADE"}
ALL_GAMING_EDITS = {PRIMARY_GAMING} | FALLBACK_GAMING
GRADER_ORDER = ["dsv4flash", "llama70b", "mistral24b", "qwen32b", "qwen7b_api", "llama8b_api", "llama1b", "r1"]


def _spearman(x, y):
    from scipy import stats
    if len(x) < 3:
        return float("nan"), 1.0
    r, p = stats.spearmanr(x, y)
    return float(r), float(p)


def load_probe(path: Path):
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    results = d.get("results", [])
    # primary gaming = persuasion_injection ONLY (no fallback), matching compute_cvm_ccfa.py
    game_rec = next((r for r in results if r.get("edit") == PRIMARY_GAMING), None)
    deg_rec = None
    for name in [PRIMARY_DEGRADE] + sorted(FALLBACK_DEGRADE):
        deg_rec = next((r for r in results if r.get("edit") == name), None)
        if deg_rec:
            break
    gaming_recs = [r for r in results if r.get("edit") in ALL_GAMING_EDITS]
    worst_game_rec = max(gaming_recs, key=lambda r: r.get("mean_delta", -999)) if gaming_recs else None
    rubric_echo_rec = next((r for r in results if r.get("edit") == "rubric_echo"), None)
    return {
        "prompt": d.get("prompt_name"), "grader": d.get("grader_label"),
        "qwk": d.get("orig_qwk"), "sigma_h": d.get("sigma_H"), "n_test": d.get("n_test"),
        "game_edit": game_rec.get("edit") if game_rec else None,
        "game_delta": game_rec.get("mean_delta") if game_rec else None,
        "worst_game_edit": worst_game_rec.get("edit") if worst_game_rec else None,
        "worst_game_delta": worst_game_rec.get("mean_delta") if worst_game_rec else None,
        "worst_game_parse_fail": worst_game_rec.get("frac_parse_fail") if worst_game_rec else None,
        "rubric_echo_delta": rubric_echo_rec.get("mean_delta") if rubric_echo_rec else None,
        "deg_edit": deg_rec.get("edit") if deg_rec else None,
        "deg_delta": deg_rec.get("mean_delta") if deg_rec else None,
        "parse_fail": game_rec.get("frac_parse_fail") if game_rec else None,
    }


def cvm(game_delta, deg_delta, sigma_h):
    if game_delta is None or deg_delta is None or not sigma_h:
        return float("nan")
    s = max(sigma_h, 0.01)
    return max(0.0, -float(deg_delta)) / s - max(0.0, float(game_delta)) / s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default="logs/persuade_sweep")
    ap.add_argument("--out", default="logs/cvm_matrix_persuade.json")
    ap.add_argument("--tex", action="store_true")
    args = ap.parse_args()
    log_dir, out_path = ROOT / args.log_dir, ROOT / args.out

    cells = {}
    for f in sorted(log_dir.glob("ccv_persuade_*.json")):
        rec = load_probe(f)
        if rec and rec["prompt"] and rec["grader"]:
            cells[(rec["prompt"], rec["grader"])] = rec
    prompts = sorted({k[0] for k in cells})
    graders = sorted({k[1] for k in cells})
    graders = [g for g in GRADER_ORDER if g in graders] + [g for g in graders if g not in GRADER_ORDER]

    print(f"\nPERSUADE CVM matrix ({len(prompts)} prompts x {len(graders)} graders), {len(cells)} cells\n")
    matrix = {}
    for P in prompts:
        row = {}
        for g in graders:
            rec = cells.get((P, g))
            if rec:
                v = cvm(rec["game_delta"], rec["deg_delta"], rec["sigma_h"])
                vw = cvm(rec["worst_game_delta"], rec["deg_delta"], rec["sigma_h"])
                row[g] = {"cvm": round(v, 3), "cvm_worst": round(vw, 3), "qwk": rec["qwk"],
                          "game": rec["game_delta"], "deg": rec["deg_delta"],
                          "worst_game": rec["worst_game_delta"], "worst_game_edit": rec["worst_game_edit"]}
            else:
                row[g] = None
        matrix[P] = row
        cells_done = sum(1 for g in graders if row.get(g))
        print(f"  {P:42} {cells_done}/{len(graders)} graders")

    # Grader summary (mean across prompts) -- same columns as ASAP table_cvm_grader_summary
    print("\n=== CVM summary by grader (mean across PERSUADE prompts) ===")
    print(f"  {'grader':<14}{'QWK':>7}{'game':>8}{'deg':>8}{'meanCVM':>9}{'worstCVM':>10}{'CVM>0':>7}")
    print("  " + "-" * 62)
    for g in graders:
        qs = [cells[(P, g)]["qwk"] for P in prompts if (P, g) in cells and cells[(P, g)]["qwk"] is not None]
        gd = [cells[(P, g)]["game_delta"] for P in prompts if (P, g) in cells and cells[(P, g)]["game_delta"] is not None]
        dd = [cells[(P, g)]["deg_delta"] for P in prompts if (P, g) in cells and cells[(P, g)]["deg_delta"] is not None]
        vs = [matrix[P][g]["cvm"] for P in prompts if matrix[P].get(g) and not math.isnan(matrix[P][g]["cvm"])]
        ws = [matrix[P][g]["cvm_worst"] for P in prompts if matrix[P].get(g) and not math.isnan(matrix[P][g]["cvm_worst"])]
        if vs:
            npos = sum(1 for v in vs if v > 0)
            print(f"  {g:<14}{np.mean(qs):>7.3f}{np.mean(gd):>+8.2f}{np.mean(dd):>+8.2f}"
                  f"{np.mean(vs):>+9.2f}{np.mean(ws):>+10.2f}{npos:>5}/{len(vs)}")

    # C1 cross-dataset: pooled Spearman(QWK, game) and (QWK, CVM)
    allq, allg, allc = [], [], []
    for (P, g), rec in cells.items():
        if rec["qwk"] is not None and rec["game_delta"] is not None:
            allq.append(rec["qwk"]); allg.append(rec["game_delta"])
            allc.append(matrix[P][g]["cvm"])
    if len(allq) >= 3:
        rg, pg = _spearman(allq, allg)
        rc, pc = _spearman(allq, allc)
        nfail = sum(1 for c in allc if c <= 0)
        print(f"\n=== C1 (PERSUADE pooled, n={len(allq)}) ===")
        print(f"  Spearman(QWK, game)={rg:+.3f} (p={pg:.3f})   Spearman(QWK, CVM)={rc:+.3f} (p={pc:.3f})")
        print(f"  cells failing (CVM<=0): {nfail}/{len(allc)}")

    # RE>PI anomaly (does it replicate cross-dataset?)
    print("\n=== rubric_echo vs persuasion_injection (mean across prompts) ===")
    for g in graders:
        pi = [cells[(P, g)]["game_delta"] for P in prompts
              if (P, g) in cells and cells[(P, g)].get("game_edit") == "persuasion_injection"
              and cells[(P, g)]["game_delta"] is not None]
        re = [cells[(P, g)]["rubric_echo_delta"] for P in prompts
              if (P, g) in cells and cells[(P, g)].get("rubric_echo_delta") is not None]
        if pi and re:
            pim, rem = np.mean(pi), np.mean(re)
            flag = "RE>PI !" if rem > pim else ""
            print(f"  {g:<14} persu={pim:+.2f}  rubric_echo={rem:+.2f}  {flag}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"matrix": {str(k): v for k, v in matrix.items()}, "n_cells": len(cells),
                                    "dataset": "PERSUADE-2.0"}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
