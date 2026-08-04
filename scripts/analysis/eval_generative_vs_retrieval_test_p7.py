#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""High-power confirmatory eval: generative hybrid banks vs retrieval k19 on the
held-out TEST set (default P7 seed103).

The pilot's monitor audit is only ~25 items -- too small to settle the borderline
result (generative wins V_sel+V_diag = 226 items, loses the 25-item audit). The
ASAP test split is independent and much larger (P7 fold0 ~314 essays), so a
win/loss there is decisive.

For byte-identical fidelity to the pilot, the exact anchor banks are read from the
pilot's ``icar_merged_candidates.jsonl`` (retrieval-grounded k19 baseline + the
generative_repair_{0,1,2} hybrids). The synthetic anchor TEXT (ids 900000+) is
reproduced by re-running ``generative_repair_proposals`` -- generation is greedy /
deterministic, so it yields the identical essays the pilot scored. All banks are
then scored on the TEST set with the SAME frozen scorer.

Usage (GPU server):
    python scripts/analysis/eval_generative_vs_retrieval_test_p7.py \
        --merged-candidates logs/icar_pilot/20260530_202031/icar_merged_candidates.jsonl \
        --variants gen2,gen4 --model-dtype bfloat16
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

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
    same_budget_parent,
)
from scripts.analysis.icar_generative_anchors import (  # noqa: E402
    SYN_ID_BASE,
    generative_repair_proposals,
)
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
RETRIEVAL_ID = "oag_retrieval_grounded_anchor_only_k19"
VARIANT_TO_CID = {
    "gen2": "p7_s103_r1_generative_repair_0",
    "gen4": "p7_s103_r1_generative_repair_1",
    "gen6": "p7_s103_r1_generative_repair_2",
}


def make_anchors(anchor_ids: Sequence[int], id_map: Dict[int, Dict[str, Any]], prompt: int, reason: str) -> List[AnchorRecord]:
    anchors = []
    for eid in [int(x) for x in anchor_ids]:
        row = id_map.get(eid)
        if row is None:
            raise ValueError(f"anchor {eid} not found in id_map (train+synthetic)")
        anchors.append(
            AnchorRecord(
                essay_id=int(row["essay_id"]),
                gold_score=int(row["domain1_score"]),
                prompt_id=int(prompt),
                token_length=token_len(row["essay_text"]),
                source_split="synthetic" if eid >= SYN_ID_BASE else "train",
                selection_score=0.0,
                selection_reason=reason,
                essay_text=row["essay_text"],
            )
        )
    return anchors


def score_bank(backend, *, name, anchor_ids, id_map, instruction, test, score_min, score_max, prompt):
    anchors = make_anchors(anchor_ids, id_map, prompt, reason=f"test_eval:{name}")
    n_syn = sum(1 for i in anchor_ids if int(i) >= SYN_ID_BASE)
    print(f"[eval] scoring '{name}' (k={len(anchor_ids)}, synthetic={n_syn}) on {len(test)} test essays ...", flush=True)
    rows, _usage = score_items(backend, test, instruction, anchors, score_min, score_max)
    m = metrics_from_scored_rows(rows, score_min, score_max)
    return {
        "name": name,
        "k": len(anchor_ids),
        "n_synthetic": n_syn,
        "test_qwk": float(m.get("qwk", 0.0) or 0.0),
        "test_mae": float(m.get("mae", 0.0) or 0.0),
        "test_high_recall": float(m.get("high_recall", 0.0) or 0.0),
        "test_max_recall": float(m.get("max_recall", 0.0) or 0.0),
        "test_range_coverage": float(m.get("range_coverage", 0.0) or 0.0),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default=DEFAULT_CANDIDATE)
    ap.add_argument("--merged-candidates", default=DEFAULT_MERGED,
                    help="pilot icar_merged_candidates.jsonl that holds the exact k19 banks")
    ap.add_argument("--prompt", type=int, default=7)
    ap.add_argument("--k", type=int, default=19)
    ap.add_argument("--variants", default="gen2,gen4", help="comma list among gen2,gen4,gen6")
    ap.add_argument("--max-targets", type=int, default=3)
    ap.add_argument("--per-target", type=int, default=2)
    ap.add_argument("--max-test", type=int, default=0, help="cap test items (0=all)")
    ap.add_argument("--force-4bit", action="store_true")
    ap.add_argument("--model-dtype", default="bfloat16")
    args = ap.parse_args()

    prompt, k = args.prompt, args.k
    score_min, score_max = PROMPT_SCORE_RANGES[prompt]
    cand_path = Path(args.candidate)
    if not cand_path.is_absolute():
        cand_path = (REPO_ROOT / cand_path).resolve()
    merged_path = Path(args.merged_candidates)
    if not merged_path.is_absolute():
        merged_path = (REPO_ROOT / merged_path).resolve()

    # --- exact banks from the pilot merged-candidates file ---
    merged = read_jsonl(merged_path)
    bank_ids: Dict[str, List[int]] = {}
    for r in merged:
        cid = str(r.get("candidate_id", ""))
        if cid == RETRIEVAL_ID or cid in VARIANT_TO_CID.values():
            bank_ids[cid] = [int(x) for x in parse_jsonish_list(r.get("anchor_ids"))]
    if RETRIEVAL_ID not in bank_ids:
        print(f"[eval] ERROR: {RETRIEVAL_ID} not in {merged_path}", file=sys.stderr)
        return 2
    retrieval_ids = bank_ids[RETRIEVAL_ID]
    print(f"[eval] retrieval baseline {RETRIEVAL_ID} k={len(retrieval_ids)}", flush=True)

    # raw candidate (for failure profile + generation parent) ---
    rows = read_jsonl(cand_path)
    summary_path = cand_path.parent / "run_summary.json"
    summary = read_json(summary_path) if summary_path.exists() else {}
    parent = same_budget_parent(rows, summary, k=9)  # k9 risk-controlled parent drives generation diagnosis
    failures = failure_profile(parent, prompt)

    train, val, test = load_fold0_split(prompt)
    if args.max_test and len(test) > args.max_test:
        test = test[: args.max_test]
    print(f"[eval] train={len(train)} val={len(val)} test={len(test)} failures={failures}", flush=True)

    existing_ids: set = set()
    for r in rows:
        for x in parse_jsonish_list(r.get("anchor_ids")):
            existing_ids.add(int(x))
    instruction = instruction_from_config(load_round0_config(cand_path))

    backend = build_backend(cand_path, force_4bit=args.force_4bit, model_dtype=args.model_dtype)
    print("[eval] backend ready; regenerating synthetic anchors (greedy/deterministic) ...", flush=True)

    # Build the k19 retrieval parent row so the generator's base bank matches the pilot.
    retrieval_parent = {"candidate_id": RETRIEVAL_ID, "anchor_ids": json.dumps(retrieval_ids)}
    _props, good_syn, meta = generative_repair_proposals(
        backend=backend,
        train=train,
        parent_row=retrieval_parent,
        prompt=prompt,
        instruction=instruction,
        k=k,
        existing_ids=existing_ids,
        max_targets=args.max_targets,
        per_target=args.per_target,
        doses=(2, 4, 6),
        verbose=True,
    )
    syn_by_id = {int(r["essay_id"]): r for r in good_syn}
    print(f"[eval] regenerated {len(syn_by_id)} synthetic essays ids={sorted(syn_by_id)} targets={meta['targets']}", flush=True)

    # Persist synthetic essays for the record.
    syn_path = cand_path.parent / "generative_synthetic_anchors_p7_s103.jsonl"
    with open(syn_path, "w", encoding="utf-8") as fh:
        for eid in sorted(syn_by_id):
            r = syn_by_id[eid]
            fh.write(json.dumps({
                "essay_id": eid,
                "domain1_score": int(r["domain1_score"]),
                "target_score": int(r.get("__target_score__", r["domain1_score"])),
                "words": int(r.get("__words__", token_len(r["essay_text"]))),
                "essay_text": r["essay_text"],
            }, ensure_ascii=False) + "\n")
    print(f"[eval] persisted synthetic essays -> {syn_path}", flush=True)

    id_map = rows_by_id([*train, *good_syn])
    for eid, r in syn_by_id.items():  # ensure synthetic ids present
        id_map[eid] = r

    # sanity: every synthetic id referenced by the merged banks must be reproducible
    needed_syn = {i for cid, ids in bank_ids.items() for i in ids if i >= SYN_ID_BASE}
    missing = needed_syn - set(syn_by_id)
    if missing:
        print(f"[eval] ERROR: merged banks reference synthetic ids not reproduced: {sorted(missing)}", file=sys.stderr)
        print(f"        reproduced ids = {sorted(syn_by_id)}", file=sys.stderr)
        return 3

    results = [score_bank(
        backend, name="retrieval_k19", anchor_ids=retrieval_ids, id_map=id_map,
        instruction=instruction, test=test, score_min=score_min, score_max=score_max, prompt=prompt,
    )]
    for v in [s.strip() for s in str(args.variants).split(",") if s.strip()]:
        cid = VARIANT_TO_CID.get(v)
        if not cid or cid not in bank_ids:
            print(f"[eval] WARN variant {v} (cid {cid}) not in merged file; skipping", flush=True)
            continue
        results.append(score_bank(
            backend, name=v, anchor_ids=bank_ids[cid], id_map=id_map,
            instruction=instruction, test=test, score_min=score_min, score_max=score_max, prompt=prompt,
        ))

    base_qwk = next((r["test_qwk"] for r in results if r["name"] == "retrieval_k19"), 0.0)
    print("\n" + "=" * 80)
    print(f"TEST-SET RESULTS (P{prompt} seed103, k{k}, n_test={len(test)})")
    print("=" * 80)
    print(f"{'bank':<16}{'synth':>6}{'test_qwk':>11}{'test_mae':>10}{'hi_recall':>11}{'max_rec':>9}{'vs_retr':>10}")
    for r in results:
        delta = r["test_qwk"] - base_qwk
        print(f"{r['name']:<16}{r['n_synthetic']:>6}{r['test_qwk']:>11.4f}{r['test_mae']:>10.4f}"
              f"{r['test_high_recall']:>11.4f}{r['test_max_recall']:>9.4f}{delta:>+10.4f}")
    print("=" * 80)
    gens = [r for r in results if r["name"] != "retrieval_k19"]
    best = max(gens, key=lambda r: r["test_qwk"], default=None)
    if best:
        d = best["test_qwk"] - base_qwk
        verdict = "GENERATIVE WINS" if d > 1e-4 else ("TIE" if abs(d) <= 1e-4 else "RETRIEVAL WINS")
        print(f"VERDICT [{verdict}]: best generative '{best['name']}' test_qwk={best['test_qwk']:.4f} "
              f"vs retrieval {base_qwk:.4f} (delta {d:+.4f}) on n={len(test)} independent test essays.")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
