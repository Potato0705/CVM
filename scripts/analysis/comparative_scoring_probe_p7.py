#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Probe the 'how to score' lever: POINTWISE vs COMPARATIVE scoring on P7 test.

Same anchors (retrieval-grounded k19, from the pilot merged-candidates file), same
frozen scorer, same TEST set. Only the protocol differs:
  * pointwise  = existing backend.score (PromptIndividual.SCORING_TEMPLATE)
  * comparative = ordinal placement on the sorted anchor ladder (this module)

GO signal: comparative test QWK > pointwise on the independent test set.

Usage (GPU server):
    python scripts/analysis/comparative_scoring_probe_p7.py \
        --merged-candidates logs/icar_pilot/20260530_202031/icar_merged_candidates.jsonl \
        --model-dtype bfloat16
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis.validate_icar_design import (  # noqa: E402
    PROMPT_SCORE_RANGES,
    load_fold0_split,
    parse_jsonish_list,
    read_jsonl,
    rows_by_id,
)
from scripts.analysis.comparative_scoring import (  # noqa: E402
    score_items_comparative, score_items_pairwise, score_items_hybrid_rescue)
from scripts.run_icar_pilot import load_round0_config  # noqa: E402
from scripts.run_anchor_budget_experiment import (  # noqa: E402
    AnchorRecord,
    instruction_from_config,
    metrics_from_scored_rows,
    score_items,
    token_len,
)
from scripts.analysis.test_llm_proposer_p7 import build_backend  # noqa: E402

DEFAULT_CANDIDATE = (
    "logs/anchor_budget_fullfold_aprc_oag/fullfold_aprc_oag_20260525_srv19574_extra/"
    "p7_fold0_seed103/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl"
)
DEFAULT_MERGED = "logs/icar_pilot/20260530_202031/icar_merged_candidates.jsonl"


def make_anchors(anchor_ids, id_map, prompt) -> List[AnchorRecord]:
    out = []
    for eid in [int(x) for x in anchor_ids]:
        row = id_map[eid]
        out.append(
            AnchorRecord(
                essay_id=int(row["essay_id"]),
                gold_score=int(row["domain1_score"]),
                prompt_id=int(prompt),
                token_length=token_len(row["essay_text"]),
                source_split="train",
                selection_score=0.0,
                selection_reason="comparative_probe",
                essay_text=row["essay_text"],
            )
        )
    return out


def summarize(name, rows, smin, smax):
    m = metrics_from_scored_rows(rows, smin, smax)
    return {
        "name": name,
        "qwk": float(m.get("qwk", 0.0) or 0.0),
        "mae": float(m.get("mae", 0.0) or 0.0),
        "high_recall": float(m.get("high_recall", 0.0) or 0.0),
        "max_recall": float(m.get("max_recall", 0.0) or 0.0),
        "range_coverage": float(m.get("range_coverage", 0.0) or 0.0),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default=DEFAULT_CANDIDATE)
    ap.add_argument("--merged-candidates", default=DEFAULT_MERGED)
    ap.add_argument("--retrieval-id", default="oag_retrieval_grounded_anchor_only_k19")
    ap.add_argument("--prompt", type=int, default=7)
    ap.add_argument("--mode", default="hybrid", choices=["comparative", "pairwise", "hybrid", "both"],
                    help="which non-pointwise protocol(s) to run vs the pointwise baseline")
    ap.add_argument("--n-pivots", type=int, default=7)
    ap.add_argument("--bump-min-v", type=int, default=2, help="hybrid: min order-balanced verdict (1 or 2) to bump up")
    ap.add_argument("--max-test", type=int, default=0, help="cap test items (0=all)")
    ap.add_argument("--force-4bit", action="store_true")
    ap.add_argument("--model-dtype", default="bfloat16")
    args = ap.parse_args()

    prompt = args.prompt
    score_min, score_max = PROMPT_SCORE_RANGES[prompt]
    cand_path = Path(args.candidate)
    if not cand_path.is_absolute():
        cand_path = (REPO_ROOT / cand_path).resolve()
    merged_path = Path(args.merged_candidates)
    if not merged_path.is_absolute():
        merged_path = (REPO_ROOT / merged_path).resolve()

    merged = read_jsonl(merged_path)
    anchor_ids = None
    for r in merged:
        if str(r.get("candidate_id", "")) == args.retrieval_id:
            anchor_ids = [int(x) for x in parse_jsonish_list(r.get("anchor_ids"))]
            break
    if not anchor_ids:
        print(f"[probe] ERROR: {args.retrieval_id} not found in {merged_path}", file=sys.stderr)
        return 2
    print(f"[probe] anchors={args.retrieval_id} k={len(anchor_ids)}", flush=True)

    train, _val, test = load_fold0_split(prompt)
    if args.max_test and len(test) > args.max_test:
        test = test[: args.max_test]
    id_map = rows_by_id(train)
    anchors = make_anchors(anchor_ids, id_map, prompt)
    instruction = instruction_from_config(load_round0_config(cand_path))
    print(f"[probe] train={len(train)} test={len(test)} | scoring both protocols on test ...", flush=True)

    backend = build_backend(cand_path, force_4bit=args.force_4bit, model_dtype=args.model_dtype)

    print("[probe] POINTWISE (backend.score) ...", flush=True)
    pw_rows, _ = score_items(backend, test, instruction, anchors, score_min, score_max)
    pw = summarize("pointwise", pw_rows, score_min, score_max)
    print(f"[probe] pointwise qwk={pw['qwk']:.4f} mae={pw['mae']:.4f} hi_recall={pw['high_recall']:.4f}", flush=True)

    results = [pw]
    if args.mode in ("comparative", "both"):
        print("[probe] COMPARATIVE (single-call ordinal ladder placement) ...", flush=True)
        cmp_rows = score_items_comparative(backend, test, instruction, anchors, score_min, score_max, verbose=True)
        cm = summarize("comparative", cmp_rows, score_min, score_max)
        results.append(cm)
        print(f"[probe] comparative qwk={cm['qwk']:.4f} mae={cm['mae']:.4f} hi_recall={cm['high_recall']:.4f}", flush=True)
    if args.mode in ("pairwise", "both"):
        print(f"[probe] PAIRWISE (binary, {args.n_pivots} pivots/essay) ...", flush=True)
        pwc_rows = score_items_pairwise(backend, test, instruction, anchors, score_min, score_max,
                                        n_pivots=args.n_pivots, verbose=True)
        pwc = summarize("pairwise", pwc_rows, score_min, score_max)
        results.append(pwc)
        print(f"[probe] pairwise qwk={pwc['qwk']:.4f} mae={pwc['mae']:.4f} hi_recall={pwc['high_recall']:.4f}", flush=True)
    if args.mode in ("hybrid", "both"):
        base_preds = {int(r["essay_id"]): int(r["pred_score"]) for r in pw_rows}
        print(f"[probe] HYBRID (pointwise base + pairwise high-tail rescue, bump_v>={args.bump_min_v}) ...", flush=True)
        hy_rows = score_items_hybrid_rescue(backend, test, instruction, anchors, base_preds, score_min, score_max,
                                            n_pivots=args.n_pivots, bump_min_v=args.bump_min_v, verbose=True)
        hy = summarize("hybrid", hy_rows, score_min, score_max)
        results.append(hy)
        print(f"[probe] hybrid qwk={hy['qwk']:.4f} mae={hy['mae']:.4f} hi_recall={hy['high_recall']:.4f}", flush=True)

    print("\n" + "=" * 76)
    print(f"PROTOCOL PROBE (P{prompt}, anchors={args.retrieval_id} k{len(anchor_ids)}, n_test={len(test)})")
    print("=" * 76)
    print(f"{'protocol':<14}{'qwk':>10}{'mae':>10}{'hi_recall':>12}{'max_rec':>10}{'range_cov':>11}")
    for r in results:
        print(f"{r['name']:<14}{r['qwk']:>10.4f}{r['mae']:>10.4f}{r['high_recall']:>12.4f}"
              f"{r['max_recall']:>10.4f}{r['range_coverage']:>11.4f}")
    best = max((r for r in results if r["name"] != "pointwise"), key=lambda r: r["qwk"], default=None)
    print("=" * 76)
    if best:
        d = best["qwk"] - pw["qwk"]
        verdict = "PROTOCOL WINS" if d > 1e-4 else ("TIE" if abs(d) <= 1e-4 else "POINTWISE WINS")
        print(f"VERDICT [{verdict}]: best protocol '{best['name']}' {best['qwk']:.4f} vs pointwise "
              f"{pw['qwk']:.4f} (delta {d:+.4f}) on n={len(test)} test essays.")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
