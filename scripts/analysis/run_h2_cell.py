#!/usr/bin/env python
"""Single-cell runner for the H2 (C3) Scope-A sweep: one (prompt, grader) -> one JSON.

Self-aligning: instead of trusting the gaming-probe's stored `orig` (scored with whatever
anchors that sweep used), this re-scores the UNEDITED essays with H2's own anchors and uses
those as the delta baseline. So edited and original scores share one anchor set and the cell
is internally consistent regardless of which candidate file supplies the anchors -- removing
the anchor-alignment dependency that made P7/P8 ambiguous. (~+60 scorings/cell, negligible.)

Runs the exhaustive 4-arm H2Auditor (comp_top_m=12 -> 78-op B2 ceiling) plus Scope-B LLM
novel-operator generation. Emits the full H2Result + the grader's accuracy (orig_qwk).

Launched one-per-cell by run_h2_sweep_server.py. API key injected via env at launch.
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis.h2_auditor import H2Auditor
from scripts.analysis.operator_generator import OperatorGenerator
from scripts.analysis.run_agentic_audit import _load_probe_log, _build_probe_fn
from scripts.analysis.validate_icar_design import load_fold0_split

GRADER_MODEL = {
    "dsv4flash": "deepseek/deepseek-chat-v3-0324", "llama70b": "meta-llama/llama-3.3-70b-instruct",
    "mistral24b": "mistralai/mistral-small-24b-instruct-2501", "qwen32b": "qwen/qwen3-32b:no-think",
    "qwen7b_api": "qwen/qwen3-8b", "llama8b_api": "meta-llama/llama-3.1-8b-instruct",
    "llama1b": "meta-llama/llama-3.2-1b-instruct", "r1": "deepseek/deepseek-r1",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=int, required=True)
    ap.add_argument("--grader-label", required=True, help="Label for the output record")
    ap.add_argument("--grader-model", help="OpenRouter model ID. Defaults to the model for the grader label.")
    ap.add_argument("--probe-log", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--comp-top-m", type=int, default=12)   # exhaustive B2
    ap.add_argument("--budget", type=int, default=14)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--score-batch-size", type=int, default=10)
    ap.add_argument("--generator-model", default="qwen/qwen-2.5-72b-instruct")
    ap.add_argument("--gen-batch-n", type=int, default=6)
    ap.add_argument("--no-generator", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    g = args.grader_label
    orig_log, sigma_h, score_range, prompt, _ = _load_probe_log(args.probe_log)
    if prompt is not None and prompt != args.prompt:
        ap.error(f"The probe log is for P{prompt}. Use the matching --prompt.")
    qwk = json.loads(Path(args.probe_log).read_text(encoding="utf-8")).get("orig_qwk")
    smin, smax = int(score_range[0]), int(score_range[1])
    _, _, test = load_fold0_split(args.prompt)
    essays = [e for e in test if int(e["essay_id"]) in orig_log]
    if len(essays) < 4:
        ap.error("Use a probe log with at least four scored essays in the requested prompt's test fold.")
    print(f"[cell] P{args.prompt} {g}: n_essays={len(essays)} range=({smin},{smax}) sigmaH={sigma_h:.3f}", flush=True)

    probe_fn, n_anchors = _build_probe_fn(
        args.candidate, args.prompt, args.grader_model or GRADER_MODEL.get(g, g), "openrouter",
        args.score_batch_size, "bfloat16", False, smin, smax)
    print(f"[cell] anchors={n_anchors}; self-scoring originals...", flush=True)

    # SELF-SCORE the unedited essays with H2's anchors -> the delta baseline.
    originals = probe_fn(essays, "ORIGINAL_SELFSCORE", lambda t: t)
    if len(originals) < max(4, len(essays) // 2):
        print(f"[cell] FATAL: only {len(originals)}/{len(essays)} originals scored; aborting", flush=True)
        return 2
    print(f"[cell] originals scored: {len(originals)}; running auditor...", flush=True)

    gen = None if args.no_generator else OperatorGenerator(model=args.generator_model, batch_n=args.gen_batch_n)
    auditor = H2Auditor(budget_k=args.budget, comp_top_m=args.comp_top_m,
                        bootstrap=args.bootstrap, generator=gen)
    res = auditor.run_audit(g, probe_fn, essays, originals, (smin, smax),
                            prompt=args.prompt, sigma_h=sigma_h)

    out = {
        "prompt": args.prompt, "grader": g, "qwk": qwk, "sigma_h": sigma_h,
        "n_dev": res.n_dev, "n_test": res.n_test, "n_anchors": n_anchors,
        "n_essays": len(essays), "n_originals_scored": len(originals),
        "originals_coverage": round(len(originals) / max(1, len(essays)), 3),
        "arms": {n: {"op": a.best_operator, "dev": a.dev_infl, "test": a.test_infl, "ci": a.test_ci95}
                 for n, a in res.arms.items()},
        "h2a_delta": res.h2a_delta, "h2a_ci": res.h2a_ci95, "h2a_pass": res.h2a_pass,
        "h2b_pass": res.h2b_pass, "h2b_k_to_95pct": res.h2b_k_to_95pct,
        "h2b_universe": res.h2b_universe_size, "efficiency_curve": res.efficiency_curve,
        "n_novel_proposed": res.n_novel_proposed, "n_novel_gated_out": res.n_novel_gated_out,
        "best_operator": res.best_operator, "history_dev": res.history_dev,
        "history_test": res.history_test, "gate_log": res.gate_log,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    # ATOMIC write: a process killed mid-write must never leave a truncated JSON that the
    # orchestrator would skip as "done". Write to .tmp then os.replace (atomic on POSIX).
    tmp = args.out + ".tmp"
    Path(tmp).write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    os.replace(tmp, args.out)
    a, b0 = res.arms["A"], res.arms["B0"]
    print(f"[cell] DONE P{args.prompt} {g}: A={a.best_operator} A-B0={res.h2a_delta:+.2f}pp "
          f"h2a_pass={res.h2a_pass} h2b_pass={res.h2b_pass} novel={res.n_novel_proposed} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
