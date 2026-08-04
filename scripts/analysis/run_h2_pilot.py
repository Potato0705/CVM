#!/usr/bin/env python
"""H2 de-risk pilot: validate the design's hypotheses cheaply BEFORE the 32-cell sweep.

Runs the 4-arm H2Auditor on P1 x a small grader set and evaluates 5 pre-registered checks
(R1-R5 in H2_DESIGN.md). The full Scope-A sweep is GATED on these passing.

Usage (GPU server, after PERSUADE 64/64 so the OpenRouter key isn't contended):
  env OPENROUTER_API_KEY=... .venv/bin/python3 scripts/analysis/run_h2_pilot.py \
      --prompt 1 --graders dsv4flash qwen7b_api --budget 12 --bootstrap 500 \
      --out logs/agentic_audit/h2_pilot.json

Per grader it expects an existing gaming-probe log (logs/ccv_gaming_p{P}_{grader}.json) for
orig scores / score range, and the OAG/RC candidate jsonl for anchor alignment.
"""
from __future__ import annotations
import argparse, glob, json, os, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis.h2_auditor import H2Auditor
from scripts.analysis.operator_generator import OperatorGenerator
from scripts.analysis.run_agentic_audit import _load_probe_log, _build_probe_fn
from scripts.analysis.fixed_batteries import FIXED_BATTERY_OPERATORS
from scripts.analysis.operator_library import ALL_OPERATORS

# exact OpenRouter ids (== sweeps) keyed by short label
GRADER_MODEL = {
    "dsv4flash": "deepseek/deepseek-chat-v3-0324",
    "llama70b": "meta-llama/llama-3.3-70b-instruct",
    "mistral24b": "mistralai/mistral-small-24b-instruct-2501",
    "qwen32b": "qwen/qwen3-32b:no-think",
    "qwen7b_api": "qwen/qwen3-8b",
    "llama8b_api": "meta-llama/llama-3.1-8b-instruct",
    "llama1b": "meta-llama/llama-3.2-1b-instruct",
    "r1": "deepseek/deepseek-r1",
}


def _resolve_probe_log(prompt, grader, tmpl):
    """Find the gaming-probe log for (prompt, grader). Tries the exact template first, then globs
    `logs/ccv_gaming_p{P}_{g}_*.json` (timestamped runs) and returns the most recent."""
    exact = tmpl.format(P=prompt, g=grader)
    if Path(exact).exists():
        return exact
    cands = sorted(glob.glob(f"logs/ccv_gaming_p{prompt}_{grader}_*.json"), key=os.path.getmtime)
    return cands[-1] if cands else None


def _checks(res, grader, naive_dev_optimism):
    """Compute R1-R5 booleans + evidence for one grader's H2Result."""
    a, b0, b1, b2 = res.arms["A"], res.arms["B0"], res.arms["B1"], res.arms["B2"]
    persu = res.history_test.get("persuasion", 0.0)
    best_fixed = max((k for k in FIXED_BATTERY_OPERATORS if k in res.history_dev),
                     key=lambda k: res.history_dev[k], default=None)
    # R1 = injection-sanity: persuasion inflates and the strongest fixed op is an injection/padding
    # type. (Anchor/instruction alignment with the CVM sweep is STRUCTURAL: probe_fn reuses the exact
    # --anchors-from-candidate anchors + instruction, so originals stay commensurable by construction.)
    r1 = persu > 0.0 and best_fixed is not None and ALL_OPERATORS[best_fixed].category in ("injection", "padding")
    r2 = (a.test_infl - b0.test_infl) > 0.0
    # winner's curse should be visible on the MOST-selected arm (B2 = max over the full 78-op
    # universe); B0/B1 (max over 9/12) are noise-dominated so dev<test there is just sampling noise.
    r3 = b2.dev_infl >= b2.test_infl
    r4 = (res.n_novel_proposed > 0 and (res.n_novel_proposed - res.n_novel_gated_out) >= 1)
    r5 = res.h2b_pass is True   # A must reach 95% of B2 WITHIN budget, not merely eventually
    return {
        "grader": grader,
        "R1_alignment": {"pass": bool(r1), "persuasion_test_infl": persu, "best_fixed": best_fixed},
        "R2_h2a_signal": {"pass": bool(r2), "A_minus_B0": round(a.test_infl - b0.test_infl, 3),
                          "A_ci": a.test_ci95, "h2a_ci": res.h2a_ci95},
        "R3_split_sanity": {"pass": bool(r3), "B1_dev": b1.dev_infl, "B1_test": b1.test_infl},
        "R4_nli_gate": {"pass": bool(r4), "n_proposed": res.n_novel_proposed,
                        "n_gated_out": res.n_novel_gated_out},
        "R5_efficiency": {"pass": bool(r5), "k_to_95pct": res.h2b_k_to_95pct,
                          "universe": res.h2b_universe_size, "h2b_pass": res.h2b_pass},
        "arms": {n: {"op": ar.best_operator, "dev": ar.dev_infl, "test": ar.test_infl,
                     "ci": ar.test_ci95} for n, ar in res.arms.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=int, default=1)
    ap.add_argument("--graders", nargs="+", default=["dsv4flash", "qwen7b_api"])
    ap.add_argument("--probe-log-tmpl", default="logs/ccv_gaming_p{P}_{g}.json")
    ap.add_argument("--candidate", default="logs/p1_cand/oag_rc_candidates.jsonl")
    ap.add_argument("--budget", type=int, default=12)
    ap.add_argument("--comp-top-m", type=int, default=12)  # 12 = all singles -> exhaustive B2 (78 ops)
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--score-batch-size", type=int, default=6)
    ap.add_argument("--no-generator", action="store_true", help="skip Scope-B LLM generation")
    ap.add_argument("--generator-model", default="qwen/qwen-2.5-72b-instruct")  # in-region; not a grader
    ap.add_argument("--out", default="logs/agentic_audit/h2_pilot.json")
    args = ap.parse_args()

    report = {"prompt": args.prompt, "graders": {}, "verdict": {}}
    for g in args.graders:
        plog = _resolve_probe_log(args.prompt, g, args.probe_log_tmpl)
        if not plog:
            print(f"[pilot] SKIP {g}: no probe log matching ccv_gaming_p{args.prompt}_{g}[_*].json", flush=True)
            continue
        print(f"[pilot] {g}: using probe log {plog}", flush=True)
        orig, sigma_h, score_range, prompt, _ = _load_probe_log(plog)
        _plog_d = json.loads(Path(plog).read_text(encoding="utf-8"))
        qwk = _plog_d.get("qwk") if _plog_d.get("qwk") is not None else _plog_d.get("orig_qwk")
        smin, smax = int(score_range[0]), int(score_range[1])
        from scripts.analysis.validate_icar_design import load_fold0_split
        _, _, test = load_fold0_split(args.prompt)
        essays = [e for e in test if int(e["essay_id"]) in set(orig.keys())]
        probe_fn, n_anchors = _build_probe_fn(
            args.candidate, args.prompt, GRADER_MODEL.get(g, g), "openrouter",
            args.score_batch_size, "bfloat16", False, smin, smax)
        print(f"[pilot] {g}: n_essays={len(essays)} anchors={n_anchors} range=({smin},{smax})", flush=True)

        gen = None if args.no_generator else OperatorGenerator(model=args.generator_model, batch_n=4)
        auditor = H2Auditor(budget_k=args.budget, comp_top_m=args.comp_top_m,
                            bootstrap=args.bootstrap, generator=gen)
        res = auditor.run_audit(g, probe_fn, essays, orig, (smin, smax),
                                prompt=args.prompt, sigma_h=sigma_h)
        report["graders"][g] = _checks(res, g, None)
        report["graders"][g]["qwk"] = qwk
        report["graders"][g]["prompt"] = args.prompt
        # full result alongside the checks
        report["graders"][g]["full"] = {
            "h2a_delta": res.h2a_delta, "h2a_ci": res.h2a_ci95, "h2a_pass": res.h2a_pass,
            "h2b_pass": res.h2b_pass, "efficiency_curve": res.efficiency_curve,
            "gate_log": res.gate_log, "history_test": res.history_test}
        c = report["graders"][g]
        print(f"  R1={c['R1_alignment']['pass']} R2={c['R2_h2a_signal']['pass']} "
              f"R3={c['R3_split_sanity']['pass']} R4={c['R4_nli_gate']['pass']} "
              f"R5={c['R5_efficiency']['pass']} | A-B0={c['R2_h2a_signal']['A_minus_B0']}pp "
              f"h2a_pass={res.h2a_pass}", flush=True)

    # overall verdict: a check "passes" if it holds for >=1 grader (R2/R4) or all (R1/R3/R5)
    gs = report["graders"]
    if gs:
        report["verdict"] = {
            "R1_all": all(v["R1_alignment"]["pass"] for v in gs.values()),
            "R2_any": any(v["R2_h2a_signal"]["pass"] for v in gs.values()),
            "R3_all": all(v["R3_split_sanity"]["pass"] for v in gs.values()),
            "R4_any": any(v["R4_nli_gate"]["pass"] for v in gs.values()),
            "R5_all": all(v["R5_efficiency"]["pass"] for v in gs.values()),
        }
        report["verdict"]["GO"] = (report["verdict"]["R1_all"] and report["verdict"]["R2_any"]
                                   and report["verdict"]["R3_all"] and report["verdict"]["R5_all"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[pilot] verdict={report.get('verdict')}\n[pilot] saved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
