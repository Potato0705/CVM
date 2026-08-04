#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Diagnostic: print RAW comparative-scoring outputs to see why QWK collapsed.
Prints gold / parsed-pred / raw text for N essays, with the full anchor ladder
AND a reduced (one-per-band, evenly spread) ladder, to tell apart a parsing bug
vs the 8B being overwhelmed by 19 references in a single ordinal-placement call.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis.validate_icar_design import (PROMPT_SCORE_RANGES, load_fold0_split,
    parse_jsonish_list, read_jsonl, rows_by_id)
from scripts.analysis.comparative_scoring import ladder_text, build_comparative_prompt, parse_final_score
from scripts.analysis.icar_llm_proposer import _gen
from scripts.run_icar_pilot import load_round0_config
from scripts.run_anchor_budget_experiment import AnchorRecord, instruction_from_config, token_len
from scripts.analysis.test_llm_proposer_p7 import build_backend

DEFAULT_CANDIDATE = ("logs/anchor_budget_fullfold_aprc_oag/fullfold_aprc_oag_20260525_srv19574_extra/"
    "p7_fold0_seed103/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl")
DEFAULT_MERGED = "logs/icar_pilot/20260530_202031/icar_merged_candidates.jsonl"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default=DEFAULT_CANDIDATE)
    ap.add_argument("--merged-candidates", default=DEFAULT_MERGED)
    ap.add_argument("--retrieval-id", default="oag_retrieval_grounded_anchor_only_k19")
    ap.add_argument("--prompt", type=int, default=7)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--reduced", type=int, default=7, help="reduced ladder size (evenly spread)")
    ap.add_argument("--model-dtype", default="bfloat16")
    args = ap.parse_args()

    prompt = args.prompt
    smin, smax = PROMPT_SCORE_RANGES[prompt]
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
    train, _val, test = load_fold0_split(prompt)
    id_map = rows_by_id(train)
    anchors = [AnchorRecord(essay_id=int(id_map[e]["essay_id"]), gold_score=int(id_map[e]["domain1_score"]),
                            prompt_id=prompt, token_length=token_len(id_map[e]["essay_text"]),
                            source_split="train", selection_score=0.0, selection_reason="dbg",
                            essay_text=id_map[e]["essay_text"]) for e in anchor_ids]
    instruction = instruction_from_config(load_round0_config(cand_path))
    backend = build_backend(cand_path, force_4bit=False, model_dtype=args.model_dtype)

    anchors_sorted = sorted(anchors, key=lambda a: a.gold_score)
    full_ladder, _ = ladder_text(anchors_sorted)
    idx = sorted(set(np.linspace(0, len(anchors_sorted) - 1, args.reduced).round().astype(int)))
    reduced_anchors = [anchors_sorted[i] for i in idx]
    reduced_ladder, _ = ladder_text(reduced_anchors)
    print(f"[dbg] full ladder anchors={len(anchors_sorted)} scores={[a.gold_score for a in anchors_sorted]}", flush=True)
    print(f"[dbg] reduced ladder anchors={len(reduced_anchors)} scores={[a.gold_score for a in reduced_anchors]}", flush=True)

    for tag, ladder in (("FULL-19", full_ladder), ("REDUCED-%d" % len(reduced_anchors), reduced_ladder)):
        print("\n" + "#" * 70 + f"\n# {tag} LADDER\n" + "#" * 70, flush=True)
        for item in test[: args.n]:
            p = build_comparative_prompt(instruction, ladder, item["essay_text"], smin, smax)
            raw = _gen(backend, p, 220)
            pred = parse_final_score(raw, smin, smax)
            print(f"\n--- gold={int(item['domain1_score'])} parsed_pred={pred} ---", flush=True)
            print("RAW:", repr(raw[:360]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
