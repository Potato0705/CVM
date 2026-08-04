#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Cheap proposer-only dry-run for the Rung-3 LLM ICAR proposer (default P7).

Loads the real (bfloat16 by default) Llama backend and issues ONLY the two
proposer LLM calls (Failure Diagnoser + Anchor Repair Planner) -- NO essay
scoring. This validates, before any expensive scoring run, that:
  * the LLM agents return parseable output;
  * the deterministic patch yields k-sized banks; and
  * every emitted proposal passes ``validate_proposal`` (all_ok == True).

Usage (on GPU server):
    python scripts/analysis/test_llm_proposer_p7.py \
        --candidate logs/anchor_budget_fullfold_aprc_oag/fullfold_aprc_oag_20260525_srv19574_extra/p7_fold0_seed103/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl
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
    score_quality,
)
from scripts.analysis.icar_llm_proposer import llm_repair_proposals  # noqa: E402
from scripts.run_icar_dry_run import validate_proposal  # noqa: E402
from scripts.run_icar_pilot import load_round0_config  # noqa: E402

DEFAULT_CANDIDATE = (
    "logs/anchor_budget_fullfold_aprc_oag/fullfold_aprc_oag_20260525_srv19574_extra/"
    "p7_fold0_seed103/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl"
)


def build_backend(cand_path: Path, *, force_4bit: bool, model_dtype: str):
    from baselines.common import BaselineExpManager
    from pace.llm_backend import LocalLlamaBackend
    import wise_aes

    config = load_round0_config(cand_path)
    pace_cfg = config.setdefault("pace", {})
    if force_4bit:
        pace_cfg["load_in_4bit"] = True
    if model_dtype:
        pace_cfg["dtype"] = model_dtype
    pace_cfg.setdefault("scoring_return_hidden", False)
    pace_cfg.setdefault("scoring_batch_size", 4)
    wise_aes.EXP_MANAGER = BaselineExpManager(config)
    backend = LocalLlamaBackend(
        config=config,
        model_path=pace_cfg.get("model_path", "models/Meta-Llama-3.1-8B-Instruct"),
        dtype=pace_cfg.get("dtype", "bfloat16"),
        load_in_4bit=bool(pace_cfg.get("load_in_4bit", False)),
    )
    wise_aes.LOCAL_BACKEND = backend
    return backend


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default=DEFAULT_CANDIDATE)
    ap.add_argument("--prompt", type=int, default=7)
    ap.add_argument("--k", type=int, default=9)
    ap.add_argument("--n-banks", type=int, default=4)
    ap.add_argument("--per-score", type=int, default=3)
    ap.add_argument("--force-4bit", action="store_true", help="engineering smoke only; default is bfloat16")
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
    print(f"[test] loaded {len(rows)} candidate rows; summary={'yes' if summary else 'MISSING'}", flush=True)

    parent = same_budget_parent(rows, summary, k=k)
    parent_ids = [int(x) for x in parse_jsonish_list(parent.get("anchor_ids"))]
    failures = failure_profile(parent, prompt)
    print(
        f"[test] parent k={len(parent_ids)} ids={parent_ids} "
        f"val_sel_qwk={safe_float(parent.get('val_sel_qwk')):.4f} failures={failures}",
        flush=True,
    )

    train, _val, _test = load_fold0_split(prompt)
    train_by_id = rows_by_id(train)
    train_ids = set(train_by_id.keys())
    existing_ids: set = set()
    for r in rows:
        for x in parse_jsonish_list(r.get("anchor_ids")):
            existing_ids.add(int(x))
    print(f"[test] train={len(train)} essays; existing_ids(used anchors)={len(existing_ids)}", flush=True)

    backend = build_backend(cand_path, force_4bit=args.force_4bit, model_dtype=args.model_dtype)
    print("[test] backend ready; calling proposer (2 LLM calls, no scoring) ...", flush=True)

    proposals, meta = llm_repair_proposals(
        backend=backend,
        train=train,
        parent_row=parent,
        prompt=prompt,
        k=k,
        existing_ids=existing_ids,
        n_banks=args.n_banks,
        per_score=args.per_score,
        failures=failures,
        verbose=True,
    )

    diag = meta["diagnosis"]
    print("\n" + "=" * 70)
    print("DIAGNOSIS")
    print("=" * 70)
    print(f"  target_bands   : {diag.get('target_bands')}")
    print(f"  repair_strategy: {diag.get('repair_strategy')}")
    print(f"  anchor_criteria: {diag.get('anchor_criteria')}")
    print(f"  flags          : {diag.get('flags')}")
    print(f"  metrics        : {diag.get('metrics')}")
    print("\n--- diagnoser raw (truncated 800 chars) ---")
    print((diag.get("raw") or "")[:800])

    print("\n--- planner raw (truncated 1200 chars) ---")
    print((meta.get("planner_raw") or "")[:1200])

    print("\n" + "=" * 70)
    print(f"PROPOSALS: n_banks_parsed={meta['n_banks_parsed']} n_proposals={meta['n_proposals']}")
    print("=" * 70)

    n_all_ok = 0
    for p in proposals:
        checks = validate_proposal(p, prompt, train_ids, existing_ids, k)
        all_ok = checks.get("all_ok", False)
        n_all_ok += int(all_ok)
        ids = p["anchor_ids"]
        scores = p["anchor_scores"]
        q = p.get("quality", {})
        print(f"\n[proposal idx={p['proposal_idx']}] all_ok={all_ok}")
        failed = [k2 for k2, v in checks.items() if isinstance(v, bool) and not v]
        if failed:
            print(f"  FAILED CHECKS: {failed}")
        print(f"  ids    : {ids}")
        print(f"  scores : {scores}")
        print(
            f"  quality: n_levels={q.get('n_levels')} span_norm={q.get('span_norm')} "
            f"low/mid/high={q.get('low_count')}/{q.get('mid_count')}/{q.get('high_count')} "
            f"has_min={q.get('has_min')} has_max={q.get('has_max')}"
        )
        print(
            f"  patch  : llm_kept={p['llm_patch'].get('llm_kept')} "
            f"injected={p['llm_patch'].get('injected')} n_llm_ids={p['llm_patch'].get('n_llm_ids')} "
            f"new_frac={checks.get('new_anchor_fraction'):.2f}"
        )
        print(f"  why    : {p.get('llm_rationale', '')[:160]}")

    print("\n" + "=" * 70)
    verdict = "PASS" if (proposals and n_all_ok == len(proposals)) else "CHECK"
    print(f"VERDICT [{verdict}]: {n_all_ok}/{len(proposals)} proposals pass validate_proposal; "
          f"parent val_sel_qwk={safe_float(parent.get('val_sel_qwk')):.4f}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
