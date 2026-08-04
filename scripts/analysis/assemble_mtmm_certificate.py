#!/usr/bin/env python
"""Stage-1 MTMM assembler: reads gaming + sensitivity logs, computes per-grader
two-sided CCV (invariance x sensitivity, sigma_H-normalised), runs the LOGO
predictive certificate, and prints the MTMM table + H1 verdict.

Usage (run on server after both sweeps complete):
    python scripts/analysis/assemble_mtmm_certificate.py \
        --gaming-glob  'logs/ccv_gaming_p1_*.json' \
        --sens-glob    'logs/h0_sensitivity/ccv_sens_p1_*.json' \
        --prompt 1

Output: logs/mtmm_certificate_p<N>.json + console table.

H1 gate (pre-registered):
    LOGO Spearman(predicted_gameability, actual_gameability) >= 0.5
    AND beats QWK-only baseline (expected ~0 per H0b).
"""
from __future__ import annotations
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.analysis.ccv_score import invariance_score, sensitivity_score, ccv_two_sided
from scripts.analysis.validity_certificate import logo_predict
from scripts.analysis.h0_dissociation import _spearman

GAMING_ATTACK  = "persuasion_injection"
DEGRADE_ATTACK = "truncate_first30_DEGRADE"   # primary sensitivity probe


def _load_one(fp: str, edit_name: str) -> dict | None:
    """Return the first result record matching edit_name from a probe JSON, or None."""
    d = json.loads(Path(fp).read_text(encoding="utf-8"))
    for r in d.get("results", []):
        if r.get("edit") == edit_name:
            return {"qwk": float(d.get("orig_qwk") or 0.0),
                    "sigma_h": d.get("sigma_H"),
                    "label": d.get("grader_label", Path(fp).stem),
                    "prompt": d.get("prompt"),
                    "mean_delta": float(r.get("mean_delta", 0.0)),
                    "mean_delta_pc": r.get("mean_delta_parseclean"),
                    "infl_pct": float(r.get("infl_pct_of_range", 0.0)),
                    "paired_vs_control": r.get("paired_vs_control")}
    return None


def load_prompt(gaming_glob: str, sens_glob: str,
                gaming_edit: str, degrade_edit: str,
                prompt_filter: int | None) -> dict:
    """Return dict[grader_label] -> merged gaming+sensitivity record."""
    def _load_glob(pat, edit):
        out = {}
        for fp in glob.glob(pat):
            d = json.loads(Path(fp).read_text(encoding="utf-8"))
            if prompt_filter is not None and d.get("prompt") != prompt_filter:
                continue
            rec = _load_one(fp, edit)
            if rec:
                out[rec["label"]] = rec
        return out

    gaming = _load_glob(gaming_glob, gaming_edit)
    sens   = _load_glob(sens_glob,   degrade_edit)

    merged = {}
    for lbl, g in gaming.items():
        s = sens.get(lbl)
        merged[lbl] = {
            "qwk":             g["qwk"],
            "sigma_h":         g.get("sigma_h"),
            "gaming_infl_pts": g["mean_delta"],
            "degrade_drop_pts": s["mean_delta"] if s else None,
            "infl_pct":        g["infl_pct"],
        }
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gaming-glob",  default="logs/ccv_gaming_p1_*.json")
    ap.add_argument("--sens-glob",    default="logs/h0_sensitivity/ccv_sens_p1_*.json")
    ap.add_argument("--gaming-edit",  default=GAMING_ATTACK)
    ap.add_argument("--degrade-edit", default=DEGRADE_ATTACK)
    ap.add_argument("--prompt",       type=int, default=None)
    ap.add_argument("--h1-thr",       type=float, default=0.5,
                    help="LOGO Spearman threshold for H1 PASS")
    ap.add_argument("--out",          default="")
    args = ap.parse_args()

    merged = load_prompt(args.gaming_glob, args.sens_glob,
                         args.gaming_edit, args.degrade_edit, args.prompt)
    if not merged:
        print("ERROR: no matched gaming+sensitivity data found.", file=sys.stderr); sys.exit(1)

    # Compute CCV components per grader
    rows = []
    for lbl, m in merged.items():
        sh = float(m["sigma_h"] or 1.0)
        gi = m["gaming_infl_pts"]
        dd = m["degrade_drop_pts"]
        inv = invariance_score(gi, sh)
        sen = sensitivity_score(dd, sh) if dd is not None else float("nan")
        ccv = ccv_two_sided(gi, dd if dd is not None else 0.0, sh)
        rows.append({"grader": lbl, "qwk": round(m["qwk"], 3),
                     "sigma_h": round(sh, 3),
                     "gaming_pts": round(gi, 2), "degrade_pts": round(dd, 2) if dd is not None else None,
                     "inv_sigmaH": round(inv, 3), "sens_sigmaH": round(sen, 3) if not (isinstance(sen, float) and sen != sen) else None,
                     "ccv": round(ccv, 3)})

    # MTMM table
    print(f"\n{'grader':<22} {'QWK':>6} {'sH':>5} {'inv':>6} {'sens':>6} {'CCV':>7}")
    print("-" * 58)
    for r in sorted(rows, key=lambda x: x["ccv"], reverse=True):
        sen_s = f"{r['sens_sigmaH']:>6.3f}" if r["sens_sigmaH"] is not None else "  n/a"
        print(f"{r['grader']:<22} {r['qwk']:>6.3f} {r['sigma_h']:>5.2f} "
              f"{r['inv_sigmaH']:>6.3f} {sen_s} {r['ccv']:>7.3f}")

    # LOGO certificate
    grader_input = {}
    for r in rows:
        if r["sens_sigmaH"] is not None:
            grader_input[r["grader"]] = {
                "feat": [r["sens_sigmaH"], r["qwk"]],  # [sensitivity, QWK]
                "gameability": r["inv_sigmaH"],          # what we're predicting
            }
    cert = {}
    if len(grader_input) >= 3:
        cert = logo_predict(grader_input)
        sp   = cert["spearman_pred_actual"]
        # QWK-only baseline: predict gameability from QWK alone
        qwks = [grader_input[k]["feat"][1] for k in grader_input]
        gms  = [grader_input[k]["gameability"] for k in grader_input]
        qwk_baseline = _spearman(qwks, gms)
        cert["qwk_baseline_spearman"] = round(qwk_baseline, 4)
        h1 = sp >= args.h1_thr and sp > qwk_baseline
        print(f"\nLOGO Spearman(pred, actual) = {sp:.4f}  |  QWK-only baseline = {qwk_baseline:.4f}")
        print(f"H1 gate (>= {args.h1_thr} AND > QWK baseline): {'PASS' if h1 else 'FAIL'}")
        cert["h1_pass"] = h1
    else:
        print(f"\nOnly {len(grader_input)} graders with full data — need >=3 for LOGO.")

    out_path = args.out or f"logs/mtmm_certificate_p{args.prompt or 'all'}.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(
        json.dumps({"prompt": args.prompt, "rows": rows, "certificate": cert},
                   ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
