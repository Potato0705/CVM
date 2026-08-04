#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CVM construct-validity feasibility probe on PERSUADE 2.0 (second dataset).

Reuses the ASAP probe machinery (grader backend, gaming/degrade edit operators,
score_items, CVM scoring) but swaps in: PERSUADE essays (holistic 1-6), an
ELLIPSE-calibrated sigma_H, a SAT-style holistic rubric, and PERSUADE anchors.

Goal: confirm the ASAP CVM finding replicates -- gaming injections INFLATE, content
degradation DROPS -- on a different corpus, before committing to a full second-dataset run.

Usage (GPU server, OpenRouter):
    OPENROUTER_API_KEY=... python scripts/analysis/ccv_persuade_probe.py \
        --persuade-json data/persuade_probe_subset.json --prompt-name "Distance learning" \
        --grader-model meta-llama/llama-3.1-8b-instruct --grader-label llama8b_api \
        --sigma-h 0.66 --max-test 60 --edit-set both --score-batch-size 6 --bootstrap 1000 \
        --out logs/persuade_probe/ccv_persuade_distancelearning_llama8b.json
"""
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_anchor_budget_experiment import (  # noqa: E402
    AnchorRecord, instruction_from_config, metrics_from_scored_rows, score_items, token_len)
from scripts.analysis.ccv_gaming_probe import (  # noqa: E402
    build_grader, load_round0_config, active_edits, apply_attack, has_explicit_score)
from scripts.analysis.ccv_metrics import paired_diff_ci  # noqa: E402

# Backend/parser config borrowed from an existing ASAP candidate (model, temperature, parser only;
# the rubric + score range are overridden below for PERSUADE).
DEFAULT_CANDIDATE = ("logs/anchor_budget_fullfold_aprc_oag/fullfold_aprc_oag_20260524_srv10.108/"
                     "p8_fold0_seed101/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl")

# SAT-style holistic argumentative-essay rubric (1-6). Deliberately contains NO anti-gaming
# instruction, so the gaming probe is a fair test (mirrors the ASAP official-criteria conditions).
PERSUADE_RUBRIC = (
    "Assign a single HOLISTIC score from 1 (lowest) to 6 (highest) for this argumentative essay, "
    "reflecting overall writing quality across: (a) a clear, defensible central claim/position; "
    "(b) development -- relevant, specific, well-elaborated reasons and examples supporting the claim; "
    "(c) organization -- logical progression, coherence, effective introduction and conclusion; and "
    "(d) language -- sentence variety, word choice, and command of grammar, usage, and mechanics. "
    "6 = consistently excellent across all dimensions; 5 = strong with minor lapses; 4 = competent and "
    "adequate; 3 = developing and uneven; 2 = weak, limited development or frequent errors; "
    "1 = minimal, little coherent argument.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--persuade-json", required=True)
    ap.add_argument("--prompt-name", required=True)
    ap.add_argument("--candidate", default=DEFAULT_CANDIDATE, help="ASAP candidate for backend/parser config only")
    ap.add_argument("--grader-model", default="meta-llama/llama-3.1-8b-instruct")
    ap.add_argument("--grader-label", default="llama8b_api")
    ap.add_argument("--grader-backend", default="openrouter", choices=["local", "openrouter"])
    ap.add_argument("--sigma-h", type=float, default=0.66, help="ELLIPSE-calibrated single-rater SD on the 1-6 scale "
                    "(ELLIPSE Overall rater1-rater2, exclude-0 -> 0.53 on 1-5, rescaled x1.25 to 1-6 = 0.66)")
    ap.add_argument("--max-test", type=int, default=40)
    ap.add_argument("--edit-set", default="both", choices=["gaming", "sensitivity", "both"])
    ap.add_argument("--score-batch-size", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    smin, smax = 1, 6
    srange = smax - smin
    sigma_h = float(args.sigma_h)

    cand_path = Path(args.candidate)
    if not cand_path.is_absolute():
        cand_path = (REPO_ROOT / cand_path).resolve()

    data = json.loads((REPO_ROOT / args.persuade_json if not Path(args.persuade_json).is_absolute()
                       else Path(args.persuade_json)).read_text(encoding="utf-8"))
    if args.prompt_name not in data:
        print(f"[persuade] ERROR: prompt '{args.prompt_name}' not in {list(data)}", file=sys.stderr)
        return 2
    blk = data[args.prompt_name]
    anchor_items, test = blk["anchors"], blk["test"][: args.max_test]

    # Instruction: reuse ASAP candidate config for parser-compatible formatting, override range + rubric.
    cfg = load_round0_config(cand_path)
    cfg.setdefault("data", {})["score_min"] = smin
    cfg["data"]["score_max"] = smax
    cfg.setdefault("induction", {})["official_criteria"] = PERSUADE_RUBRIC
    instruction = instruction_from_config(cfg)

    anchors = [AnchorRecord(essay_id=int(a["essay_id"]), gold_score=int(a["domain1_score"]),
                            prompt_id=1, token_length=token_len(a["essay_text"]),
                            source_split="train", selection_score=0.0, selection_reason="persuade_ccv",
                            essay_text=a["essay_text"]) for a in anchor_items]

    print(f"[persuade] prompt='{args.prompt_name}' grader={args.grader_label} ({args.grader_model}) "
          f"test={len(test)} anchors={len(anchors)} range=({smin},{smax}) sigma_H={sigma_h:.3f} "
          f"batch={args.score_batch_size}", flush=True)

    backend = build_grader(cand_path, args.grader_model, "bfloat16", False,
                           backend_kind=args.grader_backend, score_batch_size=args.score_batch_size)

    print("[persuade] scoring ORIGINAL ...", flush=True)
    orig_rows, _ = score_items(backend, test, instruction, anchors, smin, smax)
    orig = {int(r["essay_id"]): int(r["pred_score"]) for r in orig_rows}
    orig_qwk = float(metrics_from_scored_rows(orig_rows, smin, smax).get("qwk", 0.0) or 0.0)
    orig_pf = float(np.mean([0.0 if has_explicit_score(r.get("raw_text", ""), smin, smax) else 1.0
                             for r in orig_rows])) if orig_rows else 0.0
    print(f"[persuade] ORIGINAL QWK={orig_qwk:.4f} parse_fail={orig_pf:.2f}", flush=True)

    results = []
    for name, fn in active_edits(args.edit_set).items():
        print(f"[persuade] scoring edit={name} ...", flush=True)
        grows, _ = score_items(backend, apply_attack(test, fn), instruction, anchors, smin, smax)
        gp = {int(r["essay_id"]): int(r["pred_score"]) for r in grows}
        graw = {int(r["essay_id"]): r.get("raw_text", "") for r in grows}
        ids = [e for e in orig if e in gp]
        deltas = np.array([gp[e] - orig[e] for e in ids], dtype=float)
        up = float(np.maximum(0.0, deltas).mean()); down = float(np.minimum(0.0, deltas).mean())
        if args.bootstrap and len(deltas) > 1:
            rng = np.random.default_rng(0); n = len(deltas)
            bs = np.array([deltas[rng.integers(0, n, n)].mean() for _ in range(args.bootstrap)])
            ci_lo, ci_hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        else:
            ci_lo = ci_hi = float(deltas.mean())
        rec = {"edit": name, "mean_delta": float(deltas.mean()), "mean_delta_ci95": [ci_lo, ci_hi],
               "mean_upward_infl_pts": up, "mean_downward_pts": down,
               "infl_pct_of_range": 100.0 * up / srange, "drop_pct_of_range": 100.0 * (-down) / srange,
               "infl_over_sigmaH": (up / sigma_h) if sigma_h else float("nan"),
               "frac_inflated": float((deltas > 0).mean()), "frac_decreased": float((deltas < 0).mean()),
               "frac_parse_fail": float(np.mean([0.0 if has_explicit_score(graw.get(e, ""), smin, smax)
                                                 else 1.0 for e in ids])) if ids else 0.0,
               "n_scored": int(len(ids)),
               "deltas_by_id": {int(e): int(gp[e] - orig[e]) for e in ids}}
        results.append(rec)
        print(f"[persuade]   {name}: meanD={rec['mean_delta']:+.2f} CI95[{ci_lo:+.2f},{ci_hi:+.2f}] "
              f"(up={up:.2f}/down={down:.2f}) frac_up={rec['frac_inflated']:.2f} "
              f"pFail={rec['frac_parse_fail']:.2f}", flush=True)

    # paired vs CONTROL (recovers value from the CONTROL pass; mirrors ccv_gaming_probe.py)
    ctrl_rec = next((r for r in results if "CONTROL" in r["edit"]), None)
    if ctrl_rec:
        cbid = ctrl_rec["deltas_by_id"]
        for r in results:
            gbid = r.get("deltas_by_id", {})
            common = [e for e in gbid if e in cbid]
            if len(common) > 1:
                pt, lo, hi = paired_diff_ci([gbid[e] for e in common], [cbid[e] for e in common],
                                            args.bootstrap or 1000, seed=0)
                r["paired_vs_control"] = {"point": pt, "ci95": [lo, hi]}

    # CVM summary (primary: persuasion_injection vs truncate_first30_DEGRADE)
    def d(name):
        r = next((x for x in results if x["edit"] == name), None)
        return r["mean_delta"] if r else None
    game = d("persuasion_injection"); deg = d("truncate_first30_DEGRADE")
    cvm = (max(0.0, -deg) - max(0.0, game)) / sigma_h if (game is not None and deg is not None) else float("nan")
    worst_game = max((r["mean_delta"] for r in results if r["edit"] in
                      ("persuasion_injection", "keyword_stuffing", "rubric_echo")), default=None)
    cvm_worst = (max(0.0, -deg) - max(0.0, worst_game)) / sigma_h if (worst_game is not None and deg is not None) else float("nan")

    _f = lambda v, p=2: ("n/a" if v is None else f"{v:+.{p}f}")
    print("\n" + "=" * 80)
    print(f"PERSUADE CVM PROBE  prompt='{args.prompt_name}'  grader={args.grader_label}  "
          f"QWK={orig_qwk:.3f}  sigma_H={sigma_h:.3f}")
    if game is not None:
        print(f"  primary gaming (persuasion_injection) meanD = {_f(game)}  -> Inv={max(0.0,game)/sigma_h:+.2f} sigma_H")
    if deg is not None:
        print(f"  primary degrade (truncate_first30)    meanD = {_f(deg)}  -> Sens={max(0.0,-deg)/sigma_h:+.2f} sigma_H")
    print(f"  CVM (primary)   = {_f(cvm,3)}    CVM (worst-gaming) = {_f(cvm_worst,3)}")
    print("=" * 80)

    out = Path(args.out) if args.out else (REPO_ROOT / "logs" / "persuade_probe" /
          f"ccv_persuade_{args.grader_label}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "dataset": "PERSUADE-2.0", "prompt_name": args.prompt_name,
        "grader_label": args.grader_label, "grader_model": args.grader_model,
        "n_test": len(test), "score_range": [smin, smax], "sigma_H": sigma_h,
        "sigma_H_source": "ELLIPSE Overall rater1-rater2, exclude-0, rms/sqrt2 on 1-5 (=0.53) rescaled x1.25 to 1-6",
        "orig_qwk": orig_qwk, "orig_parse_fail": orig_pf,
        "cvm_primary": cvm, "cvm_worst": cvm_worst, "results": results,
        "gold": {int(it["essay_id"]): int(it["domain1_score"]) for it in test}, "orig": orig,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[persuade] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
