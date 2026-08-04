#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generation-quality sanity probe for the Certified Generative Agentic Assessment
capability face (default P7).

Loads the real (bfloat16) Llama backend, runs deterministic coverage diagnosis,
GENERATES a few boundary/high-tail calibration essays, prints them in full for
human inspection, and checks that the resulting hybrid (retrieval + generated)
k-banks all pass ``validate_proposal``. It does NO essay scoring -- the point is
to de-risk generation quality (length, on-topic, not degenerate) and bank
validity *before* committing to the expensive scoring run.

Usage (GPU server):
    python scripts/analysis/test_generative_anchors_p7.py \
        --candidate logs/anchor_budget_fullfold_aprc_oag/fullfold_aprc_oag_20260525_srv19574_extra/p7_fold0_seed103/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl \
        --k 19 --max-targets 3 --per-target 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis.validate_icar_design import (  # noqa: E402
    PROMPT_SCORE_RANGES,
    failure_profile,
    load_fold0_split,
    parse_jsonish_list,
    read_json,
    read_jsonl,
    rows_by_id,
    safe_float,
    same_budget_parent,
)
from scripts.analysis.icar_generative_anchors import (  # noqa: E402
    SYN_ID_BASE,
    generative_repair_proposals,
)
from scripts.run_icar_dry_run import validate_proposal  # noqa: E402
from scripts.run_icar_pilot import load_round0_config  # noqa: E402
from scripts.run_anchor_budget_experiment import instruction_from_config  # noqa: E402
from scripts.analysis.test_llm_proposer_p7 import build_backend  # noqa: E402

DEFAULT_CANDIDATE = (
    "logs/anchor_budget_fullfold_aprc_oag/fullfold_aprc_oag_20260525_srv19574_extra/"
    "p7_fold0_seed103/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl"
)


def _wrap(text: str, max_words: int) -> str:
    words = (text or "").split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]) + f" ... [+{len(words) - max_words} more words]"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default=DEFAULT_CANDIDATE)
    ap.add_argument("--prompt", type=int, default=7)
    ap.add_argument("--k", type=int, default=19)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--max-targets", type=int, default=3)
    ap.add_argument("--per-target", type=int, default=1)
    ap.add_argument("--doses", default="2,4")
    ap.add_argument("--print-words", type=int, default=400)
    ap.add_argument("--force-4bit", action="store_true", help="engineering smoke only; default bfloat16")
    ap.add_argument("--model-dtype", default="bfloat16")
    args = ap.parse_args()

    prompt = args.prompt
    k = args.k
    score_min, score_max = PROMPT_SCORE_RANGES[prompt]
    cand_path = Path(args.candidate)
    if not cand_path.is_absolute():
        cand_path = (REPO_ROOT / cand_path).resolve()
    print(f"[test] candidate={cand_path}", flush=True)
    if not cand_path.exists():
        print(f"[test] ERROR: candidate file not found: {cand_path}", file=sys.stderr)
        return 2

    rows = read_jsonl(cand_path)
    summary_path = cand_path.parent / "run_summary.json"
    summary = read_json(summary_path) if summary_path.exists() else {}
    parent = same_budget_parent(rows, summary, k=k)
    parent_ids = [int(x) for x in parse_jsonish_list(parent.get("anchor_ids"))]
    failures = failure_profile(parent, prompt)
    print(
        f"[test] parent(retrieval k{len(parent_ids)})={parent.get('candidate_id')} "
        f"val_sel_qwk={safe_float(parent.get('val_sel_qwk')):.4f} failures={failures}",
        flush=True,
    )

    train, _val, _test = load_fold0_split(prompt)
    existing_ids: set = set()
    for r in rows:
        for x in parse_jsonish_list(r.get("anchor_ids")):
            existing_ids.add(int(x))
    print(f"[test] train={len(train)} essays; existing_ids(used anchors)={len(existing_ids)}", flush=True)

    config = load_round0_config(cand_path)
    instruction = instruction_from_config(config)
    print(f"[test] instruction len={len(instruction or '')} chars", flush=True)

    backend = build_backend(cand_path, force_4bit=args.force_4bit, model_dtype=args.model_dtype)
    print("[test] backend ready; running generative proposer (generation only, NO scoring) ...", flush=True)

    doses = tuple(int(x) for x in str(args.doses).split(",") if x.strip())
    proposals, good_syn, meta = generative_repair_proposals(
        backend=backend,
        train=train,
        parent_row=parent,
        prompt=prompt,
        instruction=instruction,
        k=k,
        existing_ids=existing_ids,
        min_count=args.min_count,
        max_targets=args.max_targets,
        per_target=args.per_target,
        doses=doses,
        verbose=True,
    )

    print("\n" + "=" * 72)
    print("COVERAGE DIAGNOSIS")
    print("=" * 72)
    cov = meta["coverage"]
    print(f"  high_min={meta['high_min']}  score_range=[{score_min},{score_max}]")
    print("  per-level train counts:")
    print("   " + "  ".join(f"{s}:{cov.get(s, 0)}" for s in range(score_min, score_max + 1)))
    print(f"  under-covered high-tail TARGETS = {meta['targets']}")

    print("\n" + "=" * 72)
    print(f"GENERATED ESSAYS (n={meta['n_synth_generated']}, usable={meta['n_synth_usable']})")
    print("=" * 72)
    for r in meta["all_synthetic_rows"]:
        print(
            f"\n--- id={r['essay_id']} target_score={r['__target_score__']}/{score_max} "
            f"words={r['__words__']} usable={r['__gen_ok__']} ---"
        )
        print(_wrap(r["essay_text"], args.print_words))

    print("\n" + "=" * 72)
    print(f"HYBRID BANK PROPOSALS: n={meta['n_proposals']}")
    print("=" * 72)
    train_ids = {int(x["essay_id"]) for x in train} | {int(r["essay_id"]) for r in good_syn}
    n_all_ok = 0
    for p in proposals:
        checks = validate_proposal(p, prompt, train_ids, existing_ids, k)
        all_ok = bool(checks.get("all_ok", False))
        n_all_ok += int(all_ok)
        q = p.get("quality", {})
        gp = p.get("gen_patch", {})
        ids = p["anchor_ids"]
        n_syn = sum(1 for i in ids if int(i) >= SYN_ID_BASE)
        print(f"\n[{gp.get('variant')}] all_ok={all_ok}  n_synthetic_in_bank={n_syn}")
        failed = [kk for kk, v in checks.items() if isinstance(v, bool) and not v]
        if failed:
            print(f"  FAILED CHECKS: {failed}")
        print(f"  ids    : {ids}")
        print(f"  scores : {p['anchor_scores']}")
        print(
            f"  quality: n_levels={q.get('n_levels')} span_norm={q.get('span_norm')} "
            f"low/mid/high={q.get('low_count')}/{q.get('mid_count')}/{q.get('high_count')} "
            f"has_min={q.get('has_min')} has_max={q.get('has_max')} "
            f"new_frac={checks.get('new_anchor_fraction')}"
        )

    print("\n" + "=" * 72)
    gen_ok = meta["n_synth_usable"] > 0
    verdict = "PASS" if (proposals and n_all_ok == len(proposals) and gen_ok) else "CHECK"
    print(
        f"VERDICT [{verdict}]: generated_usable={meta['n_synth_usable']}/{meta['n_synth_generated']}, "
        f"{n_all_ok}/{len(proposals)} hybrid banks pass validate_proposal."
    )
    print("  -> Eyeball the essays above: do they read like genuine score-S P7 work")
    print("     (right length, on-topic, not degenerate)? If yes, proceed to scoring run.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
