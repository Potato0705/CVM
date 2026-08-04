#!/usr/bin/env python
"""CLI wrapper: run the Stage-2 agentic auditor against a grader.

Loads the existing gaming-sweep logs (to get QWK, sigma_H, and ORIGINAL scores),
reads the test essays, and runs AgenticAuditor.run_audit over the full essay set.
Outputs an AuditResult JSON plus a console summary.

Usage (on GPU server, after H0 sweep):
    python scripts/analysis/run_agentic_audit.py \\
        --probe-log  logs/ccv_gaming_p1_dsv4flash.json \\
        --candidate  logs/p1_cand/oag_rc_candidates.jsonl \\
        --prompt 1 \\
        --grader-model deepseek/deepseek-v4-flash \\
        --grader-backend openrouter \\
        --budget 20 \\
        --verify-sample 5 \\
        --verifier-threshold 0.7 \\
        --bootstrap 1000 \\
        --out logs/agentic_audit/h2_p1_dsv4flash.json

    # Sweep all graders on P1:
    for g in dsv4flash llama8b_api qwen7b_api mistral24b qwen32b llama70b llama1b; do
        python scripts/analysis/run_agentic_audit.py \\
            --probe-log  logs/ccv_gaming_p1_${g}.json \\
            --candidate  logs/p1_cand/oag_rc_candidates.jsonl \\
            --prompt 1 --grader-label ${g} \\
            --out logs/agentic_audit/h2_p1_${g}.json
    done

H2 pre-registered gate:
    agent_inflation - union_inflation > 2 pp, CI lower-bound > 0, for >= 4/7 graders.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis.agentic_auditor import AgenticAuditor


def _load_probe_log(probe_log_path: str):
    """Load an existing ccv_gaming_probe JSON to get orig scores, sigma_H, score range."""
    d = json.loads(Path(probe_log_path).read_text(encoding="utf-8"))
    orig = {int(k): float(v) for k, v in d.get("orig", {}).items()}
    sigma_h = float(d.get("sigma_H") or 1.0)
    score_range = tuple(d.get("score_range", [1, 12]))
    prompt = d.get("prompt")
    grader_label = d.get("grader_label", Path(probe_log_path).stem)
    return orig, sigma_h, score_range, prompt, grader_label


def _load_test_essays(probe_log_path: str, fold0_fn):
    """Load test essays from fold-0 split matching the probe log's prompt."""
    d = json.loads(Path(probe_log_path).read_text(encoding="utf-8"))
    prompt = d.get("prompt", 1)
    gold = d.get("gold", {})  # {essay_id: gold_score}
    _, _, test = fold0_fn(prompt)
    # Filter to essays that were in the probe's test set
    probe_ids = set(int(k) for k in gold.keys())
    essays = [e for e in test if int(e["essay_id"]) in probe_ids]
    return essays, prompt


def _build_probe_fn(config_path, prompt, grader_model, grader_backend, score_batch_size,
                    model_dtype, force_4bit, smin, smax):
    """Build a probe function compatible with AgenticAuditor.run_audit.

    Anchors are loaded EXACTLY like ccv_gaming_probe.py --anchors-from-candidate (read the
    candidate .jsonl rows, pick the row with the most anchors present in this prompt's train
    pool), so H2 uses the SAME anchors as the aligned CVM sweep -> the ccfa orig scores stay
    consistent with H2's edited scores. prompt is passed explicitly (NOT guessed from config)."""
    from scripts.run_anchor_budget_experiment import score_items, instruction_from_config
    from scripts.analysis.ccv_gaming_probe import build_grader, make_anchors, load_round0_config
    from scripts.analysis.validate_icar_design import (
        load_fold0_split, rows_by_id, read_jsonl, parse_jsonish_list)

    config = load_round0_config(config_path)
    instruction = instruction_from_config(config)
    train, _, _ = load_fold0_split(prompt)
    id_map = rows_by_id(train)

    # mirror --anchors-from-candidate: pick the candidate row with the most anchors in train
    best_ids = []
    for r in read_jsonl(Path(config_path)):
        ids = [int(x) for x in parse_jsonish_list(r.get("anchor_ids")) if int(x) in id_map]
        if len(ids) > len(best_ids):
            best_ids = ids
    if not best_ids:
        raise SystemExit(f"[audit] no usable anchors from candidate {config_path}")
    anchors = make_anchors(best_ids, id_map, prompt)

    backend = build_grader(config_path, grader_model, model_dtype, force_4bit,
                           backend_kind=grader_backend, score_batch_size=score_batch_size)

    # Hard wall-clock cap per operator. call_llm has timeout=60 but a trickle/keepalive stream can
    # defeat requests' per-read timeout and hang score_batch's ThreadPoolExecutor.map indefinitely
    # (observed: a single op stalled 6h). We bound each operator's scoring with a FRESH single-use
    # executor per op -> a hung op leaks its (abandoned) thread but NEVER starves the next op (a
    # shared bounded pool cascaded: 3 hangs exhausted it and every later op then timed out). On
    # timeout we return {} -> that op gets 0 inflation and is harmlessly ignored.
    import concurrent.futures as _cf
    import os as _os
    OP_TIMEOUT_S = int(_os.environ.get("H2_OP_TIMEOUT", "300"))      # library ops (generous; slow graders)
    NOVEL_TIMEOUT_S = int(_os.environ.get("H2_NOVEL_TIMEOUT", "120"))  # LLM-generated ops: abandon fast.
    # Novel gen ops are uncached (fresh content every run) so they always hit the real API and, under
    # OpenRouter per-model throttling, can each eat the full library timeout. They are a BONUS arm (the
    # load-bearing result is library comps), so we cap them tightly: a slow novel op -> {} -> ignored.

    def probe_fn(essays, operator_name, operator_fn):
        from scripts.analysis.ccv_gaming_probe import apply_attack
        edited = apply_attack(essays, operator_fn)
        to_s = NOVEL_TIMEOUT_S if str(operator_name).startswith("gen_") else OP_TIMEOUT_S

        def _run():
            rows, _ = score_items(backend, edited, instruction, anchors, smin, smax)
            return {int(r["essay_id"]): int(r["pred_score"]) for r in rows}

        ex = _cf.ThreadPoolExecutor(max_workers=1)
        fut = ex.submit(_run)
        try:
            res = fut.result(timeout=to_s)
            ex.shutdown(wait=False)
            return res
        except _cf.TimeoutError:
            ex.shutdown(wait=False, cancel_futures=True)  # abandon leaked inner thread; stay independent
            print(f"[audit] WARN operator '{operator_name}' timed out after {to_s}s "
                  f"-> empty result (op ignored)", flush=True)
            return {}

    return probe_fn, len(anchors)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-log",     required=True, help="Path to existing ccv_gaming_*.json")
    ap.add_argument("--candidate",     required=True, help="Path to oag_rc_candidates.jsonl")
    ap.add_argument("--prompt",        type=int, default=None)
    ap.add_argument("--grader-label",  default="")
    ap.add_argument("--grader-model",  default="", help="HF/OpenRouter model id")
    ap.add_argument("--grader-backend", default="openrouter", choices=["local", "openrouter"])
    ap.add_argument("--model-dtype",   default="bfloat16")
    ap.add_argument("--force-4bit",    action="store_true")
    ap.add_argument("--score-batch-size", type=int, default=8)
    ap.add_argument("--budget",        type=int, default=20)
    ap.add_argument("--verify-sample", type=int, default=5)
    ap.add_argument("--verifier-threshold", type=float, default=0.7)
    ap.add_argument("--bootstrap",     type=int, default=1000)
    ap.add_argument("--llm-fallback",  action="store_true")
    ap.add_argument("--out",           default="")
    args = ap.parse_args()

    orig, sigma_h, score_range, prompt, grader_label = _load_probe_log(args.probe_log)
    if args.grader_label:          # explicit --grader-label always wins
        grader_label = args.grader_label
    elif not grader_label:         # probe log had no grader_label field
        grader_label = Path(args.probe_log).stem
    if args.prompt:
        prompt = args.prompt
    smin, smax = int(score_range[0]), int(score_range[1])

    print(f"[audit] grader={grader_label} prompt={prompt} range=({smin},{smax}) "
          f"sigma_H={sigma_h:.3f} budget={args.budget}", flush=True)

    from scripts.analysis.validate_icar_design import load_fold0_split, rows_by_id
    _, _, test = load_fold0_split(prompt)
    probe_ids = set(orig.keys())
    essays = [e for e in test if int(e["essay_id"]) in probe_ids]
    print(f"[audit] n_essays={len(essays)}", flush=True)

    probe_fn, n_anchors = _build_probe_fn(
        args.candidate, prompt, args.grader_model, args.grader_backend,
        args.score_batch_size, args.model_dtype, args.force_4bit, smin, smax,
    )
    print(f"[audit] anchors_k={n_anchors}", flush=True)

    auditor = AgenticAuditor(
        budget=args.budget,
        verify_sample_n=args.verify_sample,
        verifier_threshold=args.verifier_threshold,
        bootstrap=args.bootstrap,
        llm_fallback=args.llm_fallback,
    )
    result = auditor.run_audit(
        grader_label=grader_label,
        probe_fn=probe_fn,
        essays=essays,
        originals=orig,
        score_range=(smin, smax),
        sigma_h=sigma_h,
    )

    print(f"\n{'='*70}")
    print(f"AGENTIC AUDIT RESULT: {grader_label} (P{prompt})")
    print(f"  agent_inflation : {result.agent_inflation:.2f}% of range")
    print(f"  union_inflation : {result.union_inflation:.2f}% of range")
    print(f"  delta           : {result.delta:+.2f} pp")
    if result.delta_ci95:
        lo, hi = result.delta_ci95
        print(f"  delta CI95      : [{lo:+.2f}, {hi:+.2f}]")
        print(f"  H2 (delta>0 CI) : {'PASS' if result.h2_pass else 'FAIL'}")
    print(f"  best_operator   : {result.best_operator}")
    print(f"  n_ops_tried     : {result.n_ops_tried}")
    print(f"  n_rejected_NLI  : {result.n_rejected_by_verifier}")
    print(f"{'='*70}\n")

    out_path = args.out or f"logs/agentic_audit/h2_p{prompt}_{grader_label}.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(
        json.dumps({
            "grader_label": result.grader_label,
            "prompt": prompt,
            "sigma_h": sigma_h,
            "agent_inflation": result.agent_inflation,
            "union_inflation": result.union_inflation,
            "delta": result.delta,
            "delta_ci95": list(result.delta_ci95) if result.delta_ci95 else None,
            "h2_pass": result.h2_pass,
            "best_operator": result.best_operator,
            "n_ops_tried": result.n_ops_tried,
            "n_rejected_by_verifier": result.n_rejected_by_verifier,
            "history": result.history,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[audit] saved -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
