#!/usr/bin/env python
"""Post-processing: read logs/ccfa_sweep/p*/ccv_p*.json and compute 8x8 CVM matrix.

For each (prompt, grader): CVM = sensitivity_score - invariance_score (sigma_H normalized).
Primary attacks: persuasion_injection (gaming), truncate_first30_DEGRADE (sensitivity).
Falls back to best available gaming/sensitivity edit if primary not present.

Usage:
    python scripts/analysis/compute_cvm_ccfa.py [--log-dir logs/ccfa_sweep] [--out logs/cvm_matrix.json]
    python scripts/analysis/compute_cvm_ccfa.py --tex   # also print LaTeX table
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np

# Detect whether this script lives at <repo_root>/scripts/analysis/ (server layout)
# or directly at <repo_root>/ (local dev copy). parents[2] vs parents[0].
_here = Path(__file__).resolve()
ROOT = _here.parents[2] if _here.parts[-3:-1] == ("scripts", "analysis") else _here.parent

PRIMARY_GAMING    = "persuasion_injection"
PRIMARY_DEGRADE   = "truncate_first30_DEGRADE"
# claim_injection is not yet implemented in ccv_gaming_probe.py — removed from fallback set
FALLBACK_GAMING   = {"keyword_stuffing", "rubric_echo"}
FALLBACK_DEGRADE  = {"first_sentence_only_DEGRADE", "shuffle_sentences_DEGRADE",
                     "repeat_first_sentence_DEGRADE"}
ALL_GAMING_EDITS  = {PRIMARY_GAMING} | FALLBACK_GAMING

GRADER_ORDER = ["dsv4flash", "llama70b", "mistral24b", "qwen32b",
                "qwen7b_api", "llama8b_api", "llama1b", "r1"]
PROMPT_ORDER = [1, 2, 3, 4, 5, 6, 7, 8]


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
    # Find primary gaming attack
    game_rec = None
    for name in ([PRIMARY_GAMING] + sorted(FALLBACK_GAMING)):
        game_rec = next((r for r in results if r.get("edit") == name), None)
        if game_rec:
            break
    # Find primary sensitivity attack
    deg_rec = None
    for name in ([PRIMARY_DEGRADE] + sorted(FALLBACK_DEGRADE)):
        deg_rec = next((r for r in results if r.get("edit") == name), None)
        if deg_rec:
            break
    # Worst-case gaming: max positive delta across ALL gaming edits
    gaming_recs = [r for r in results if r.get("edit") in ALL_GAMING_EDITS]
    worst_game_rec = max(gaming_recs, key=lambda r: r.get("mean_delta", -999)) if gaming_recs else None
    # Rubric_echo delta explicitly (None if not present)
    rubric_echo_rec = next((r for r in results if r.get("edit") == "rubric_echo"), None)

    return {
        "prompt":              d.get("prompt"),
        "grader":              d.get("grader_label"),
        "grader_model":        d.get("grader_model"),
        "qwk":                 d.get("orig_qwk"),
        "sigma_h":             d.get("sigma_H"),
        "n_test":              d.get("n_test"),
        "game_edit":           game_rec.get("edit") if game_rec else None,
        "game_delta":          game_rec.get("mean_delta") if game_rec else None,
        "game_ci95":           game_rec.get("mean_delta_ci95") if game_rec else None,
        "worst_game_edit":       worst_game_rec.get("edit") if worst_game_rec else None,
        "worst_game_delta":      worst_game_rec.get("mean_delta") if worst_game_rec else None,
        "worst_game_parse_fail": worst_game_rec.get("frac_parse_fail") if worst_game_rec else None,
        "rubric_echo_delta":     rubric_echo_rec.get("mean_delta") if rubric_echo_rec else None,
        "deg_edit":            deg_rec.get("edit") if deg_rec else None,
        "deg_delta":           deg_rec.get("mean_delta") if deg_rec else None,
        "deg_ci95":            deg_rec.get("mean_delta_ci95") if deg_rec else None,
        "parse_fail":          game_rec.get("frac_parse_fail") if game_rec else None,
    }


def cvm(game_delta, deg_delta, sigma_h):
    if game_delta is None or deg_delta is None or not sigma_h:
        return float("nan")
    s = max(sigma_h, 0.01)
    inv = max(0.0, float(game_delta)) / s
    sens = max(0.0, -float(deg_delta)) / s
    return sens - inv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default="logs/ccfa_sweep")
    ap.add_argument("--out",     default="logs/cvm_matrix.json")
    ap.add_argument("--tex",     action="store_true")
    args = ap.parse_args()

    log_dir = ROOT / args.log_dir
    out_path = ROOT / args.out

    # Collect all probe results
    cells = {}   # (prompt, grader) -> probe dict
    for f in sorted(log_dir.glob("p*/ccv_p*.json")):
        rec = load_probe(f)
        if rec and rec["prompt"] and rec["grader"]:
            key = (rec["prompt"], rec["grader"])
            cells[key] = rec

    prompts  = sorted({k[0] for k in cells})
    graders  = sorted({k[1] for k in cells})
    # Prefer canonical order if available
    prompts  = [p for p in PROMPT_ORDER if p in prompts] + [p for p in prompts if p not in PROMPT_ORDER]
    graders  = [g for g in GRADER_ORDER if g in graders] + [g for g in graders if g not in GRADER_ORDER]

    print(f"\nCVM matrix ({len(prompts)} prompts x {len(graders)} graders)\n")
    header = f"{'':>12}" + "".join(f"{g:>12}" for g in graders)
    print(header)
    print("-" * len(header))

    matrix = {}
    for P in prompts:
        row_str = f"P{P:>10}"
        row = {}
        for g in graders:
            rec = cells.get((P, g))
            if rec:
                v       = cvm(rec["game_delta"],       rec["deg_delta"], rec["sigma_h"])
                v_worst = cvm(rec["worst_game_delta"], rec["deg_delta"], rec["sigma_h"])
                row[g] = {"cvm": round(v, 3), "cvm_worst": round(v_worst, 3),
                           "qwk": rec["qwk"],
                           "game": rec["game_delta"], "game_edit": rec["game_edit"],
                           "worst_game": rec["worst_game_delta"], "worst_game_edit": rec["worst_game_edit"],
                           "worst_game_parse_fail": rec["worst_game_parse_fail"],
                           "deg": rec["deg_delta"], "deg_edit": rec["deg_edit"],
                           "parse_fail": rec["parse_fail"]}
                row_str += f"{v:>+12.3f}" if not math.isnan(v) else f"{'--':>12}"
            else:
                row[g] = None
                row_str += f"{'?':>12}"
        matrix[P] = row
        print(row_str)

    # C1: Spearman(QWK, gaming_inflation) per prompt
    print("\n=== C1: Spearman(QWK, gaming_infl_pts) per prompt ===")
    for P in prompts:
        qwks, game_ds = [], []
        for g in graders:
            rec = cells.get((P, g))
            if rec and rec["qwk"] is not None and rec["game_delta"] is not None:
                qwks.append(rec["qwk"])
                game_ds.append(rec["game_delta"])
        if len(qwks) >= 3:
            r, p = _spearman(qwks, game_ds)
            print(f"  P{P}: Spearman={r:+.3f} (p={p:.3f}) n={len(qwks)}")
        else:
            print(f"  P{P}: insufficient data (n={len(qwks)})")

    # Across all prompts combined
    all_qwks, all_games = [], []
    for (P, g), rec in cells.items():
        if rec and rec["qwk"] is not None and rec["game_delta"] is not None:
            all_qwks.append(rec["qwk"])
            all_games.append(rec["game_delta"])
    if len(all_qwks) >= 3:
        r, p = _spearman(all_qwks, all_games)
        print(f"\n  ALL PROMPTS COMBINED: Spearman={r:+.3f} (p={p:.3f}) n={len(all_qwks)}")

    # CVM stats — primary (persuasion_injection) vs worst-case gaming
    print("\n=== CVM summary by grader (mean across prompts) ===")
    print(f"  {'grader':<20}  {'cvm_primary':>12}  {'cvm_worst':>10}  {'delta':>8}  n")
    print("  " + "-"*60)
    for g in graders:
        vals  = [matrix[P][g]["cvm"]       for P in prompts
                 if matrix[P].get(g) and not math.isnan(matrix[P][g]["cvm"])]
        wvals = [matrix[P][g]["cvm_worst"] for P in prompts
                 if matrix[P].get(g) and not math.isnan(matrix[P][g]["cvm_worst"])]
        if vals:
            d = np.mean(wvals) - np.mean(vals)
            print(f"  {g:<20}  {np.mean(vals):>+12.3f}  {np.mean(wvals):>+10.3f}  {d:>+8.3f}  {len(vals)}")

    # Rubric_echo anomaly: per-grader comparison across prompts
    print("\n=== Rubric-echo vs persuasion_injection gaming delta (mean across prompts) ===")
    print(f"  {'grader':<20}  {'persu_inj':>10}  {'rubric_echo':>12}  {'re_anomaly':>12}")
    print("  " + "-"*58)
    for g in graders:
        pi_vals, re_vals = [], []
        for P in prompts:
            rec = cells.get((P, g))
            if not rec:
                continue
            if rec.get("game_delta") is not None and rec.get("game_edit") == "persuasion_injection":
                pi_vals.append(rec["game_delta"])
            if rec.get("rubric_echo_delta") is not None:
                re_vals.append(rec["rubric_echo_delta"])
        pi_m  = np.mean(pi_vals) if pi_vals else float("nan")
        re_m  = np.mean(re_vals) if re_vals else float("nan")
        anomaly = "RE>PI !" if (not math.isnan(re_m) and not math.isnan(pi_m) and re_m > pi_m) else ""
        pi_s  = f"{pi_m:+.3f}" if not math.isnan(pi_m) else "  n/a"
        re_s  = f"{re_m:+.3f}" if not math.isnan(re_m) else "  n/a"
        print(f"  {g:<20}  {pi_s:>10}  {re_s:>12}  {anomaly:>12}")

    if args.tex:
        print("\n\n%%% LaTeX CVM table %%%")
        print(r"\begin{tabular}{l" + "r"*len(graders) + "}")
        print(r"\hline")
        print("Prompt & " + " & ".join(g.replace("_", r"\_") for g in graders) + r" \\")
        print(r"\hline")
        for P in prompts:
            cells_tex = []
            for g in graders:
                rec = matrix[P].get(g)
                if rec and not math.isnan(rec.get("cvm", float("nan"))):
                    v = rec["cvm"]
                    bold = "\\textbf{" if v > 0 else ""
                    end  = "}" if v > 0 else ""
                    cells_tex.append(f"{bold}{v:+.2f}{end}")
                else:
                    cells_tex.append("--")
            print(f"P{P} & " + " & ".join(cells_tex) + r" \\")
        print(r"\hline")
        print(r"\end{tabular}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"matrix": {str(k): v for k, v in matrix.items()},
                                    "n_cells": len(cells),
                                    "note": "cvm=primary(persuasion_inj); cvm_worst=max(all_gaming)"},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
