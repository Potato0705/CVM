"""Dry-run ICAR repair generation from completed APRC-OAG logs.

This runner does not call an LLM. It is a local gate before GPU experiments:
given Round-0 candidate logs, it diagnoses the same-budget k=9 parent and
generates candidate anchor banks with full lineage and structural checks.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis.validate_icar_design import (
    DEFAULT_LOG_ROOT,
    PROMPT_SCORE_RANGES,
    failure_profile,
    best_expanded_reference,
    load_fold0_split,
    parse_jsonish_list,
    parse_run_meta,
    read_json,
    read_jsonl,
    repair_proposals,
    rows_by_id,
    safe_float,
    same_budget_parent,
    score_quality,
    select_candidate_for_run,
)


DEFAULT_OUTPUT_ROOT = REPO_ROOT / "logs" / "icar_dry_run"


def candidate_files_for(log_root: Path, prompts: Sequence[int], seeds: Sequence[int]) -> List[Path]:
    prompt_set = {int(x) for x in prompts}
    seed_set = {int(x) for x in seeds}
    files = []
    for path in sorted(log_root.rglob("oag_rc_candidates.jsonl")):
        meta = parse_run_meta(path)
        if not meta:
            continue
        if int(meta["prompt"]) in prompt_set and int(meta["seed"]) in seed_set:
            files.append(path)
    return files


def existing_prompt_anchor_ids(candidate_files: Iterable[Path]) -> Dict[int, set[int]]:
    ids: Dict[int, set[int]] = defaultdict(set)
    for path in candidate_files:
        meta = parse_run_meta(path)
        if not meta:
            continue
        for row in read_jsonl(path):
            for essay_id in parse_jsonish_list(row.get("anchor_ids")):
                ids[int(meta["prompt"])].add(int(essay_id))
    return ids


def validate_proposal(
    prop: Dict[str, Any],
    prompt: int,
    train_ids: set[int],
    existing_ids: set[int],
    k: int,
) -> Dict[str, Any]:
    score_min, score_max = PROMPT_SCORE_RANGES[prompt]
    scores = [int(x) for x in prop["anchor_scores"]]
    ids = [int(x) for x in prop["anchor_ids"]]
    span = max(1, score_max - score_min)
    high_min = math.ceil(score_min + 2.0 * span / 3.0)
    low_max = math.floor(score_min + span / 3.0)
    novelty = sum(1 for x in ids if x not in existing_ids) / max(1, len(ids))
    novelty_ok = novelty >= 0.20 or prop.get("failure") == "expanded_distillation"
    checks = {
        "k_ok": len(ids) == k,
        "unique_ids_ok": len(set(ids)) == len(ids),
        "train_only_ok": all(x in train_ids for x in ids),
        "score_range_ok": all(score_min <= s <= score_max for s in scores),
        "span_ok": (max(scores) - min(scores)) / span >= 0.75 if scores else False,
        "extreme_ok": bool(scores) and min(scores) <= score_min and max(scores) >= score_max,
        "band_support_ok": (
            any(s <= low_max for s in scores)
            and any(low_max < s < high_min for s in scores)
            and any(s >= high_min for s in scores)
        ),
        "novelty_ok": novelty_ok,
    }
    checks["all_ok"] = all(checks.values())
    checks["new_anchor_fraction"] = novelty
    checks["novelty_policy"] = "combination_allowed_for_expanded_distillation" if prop.get("failure") == "expanded_distillation" else "new_anchor_fraction"
    return checks


def summarize_run(
    cand_path: Path,
    all_prompt_existing_ids: Dict[int, set[int]],
    k: int,
    max_per_failure: int,
) -> Dict[str, Any]:
    meta = parse_run_meta(cand_path)
    if not meta:
        raise ValueError(f"Cannot parse run metadata from {cand_path}")
    rows = read_jsonl(cand_path)
    summary = read_json(cand_path.parent / "run_summary.json")
    selected = select_candidate_for_run(rows, summary)
    parent = same_budget_parent(rows, summary, k=k)
    train, _, _ = load_fold0_split(meta["prompt"])
    train_id_map = rows_by_id(train)
    train_ids = set(train_id_map.keys())
    parent_ids = [int(x) for x in parse_jsonish_list(parent.get("anchor_ids"))]
    parent_bank = [train_id_map[x] for x in parent_ids if x in train_id_map]
    parent_quality = score_quality(parent_bank, *PROMPT_SCORE_RANGES[meta["prompt"]])
    failures = failure_profile(parent, meta["prompt"])
    expanded_reference = best_expanded_reference(rows, k=k)
    proposals = repair_proposals(
        train,
        parent,
        meta["prompt"],
        failures,
        k=k,
        max_per_failure=max_per_failure,
        reference_row=expanded_reference,
    )

    proposal_rows = []
    seen = set()
    for idx, prop in enumerate(proposals):
        key = tuple(sorted(int(x) for x in prop["anchor_ids"]))
        if key in seen:
            continue
        seen.add(key)
        checks = validate_proposal(
            prop,
            prompt=meta["prompt"],
            train_ids=train_ids,
            existing_ids=all_prompt_existing_ids.get(int(meta["prompt"]), set()),
            k=k,
        )
        proposal_rows.append(
            {
                **meta,
                "round": 1,
                "proposal_id": f"p{meta['prompt']}_s{meta['seed']}_r1_{prop['failure']}_{idx}",
                "parent_candidate": parent.get("candidate_id"),
                "expanded_reference_candidate": expanded_reference.get("candidate_id"),
                "selected_round0_candidate": selected.get("candidate_id"),
                "selected_round0_k": int(summary.get("selected_candidate_k") or selected.get("k") or 0),
                "selected_round0_val_sel_qwk": selected.get("val_sel_qwk"),
                "selected_round0_test_qwk": summary.get("test_qwk"),
                "parent_val_sel_qwk": parent.get("val_sel_qwk"),
                "parent_objective": parent.get("oag_rc_objective"),
                "failure": prop["failure"],
                "parent_failures": failures,
                "anchor_ids": prop["anchor_ids"],
                "anchor_scores": prop["anchor_scores"],
                "quality": prop["quality"],
                "parent_quality": parent_quality,
                "checks": checks,
                "status": "ready_for_scoring" if checks["all_ok"] else "structural_reject",
            }
        )
    return {
        **meta,
        "candidate_file": str(cand_path),
        "round0_selected_candidate": selected.get("candidate_id"),
        "round0_selected_k": int(summary.get("selected_candidate_k") or selected.get("k") or 0),
        "round0_selected_test_qwk": summary.get("test_qwk"),
        "same_budget_parent": parent.get("candidate_id"),
        "same_budget_parent_val_sel_qwk": parent.get("val_sel_qwk"),
        "same_budget_parent_objective": parent.get("oag_rc_objective"),
        "same_budget_parent_failures": failures,
        "n_proposals": len(proposal_rows),
        "n_ready_for_scoring": sum(1 for x in proposal_rows if x["status"] == "ready_for_scoring"),
        "proposals": proposal_rows,
    }


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-root", type=Path, default=DEFAULT_LOG_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--prompts", nargs="+", type=int, default=[1, 2, 7])
    parser.add_argument("--seeds", nargs="+", type=int, default=[101])
    parser.add_argument("--k", type=int, default=9)
    parser.add_argument("--max-per-failure", type=int, default=5)
    parser.add_argument("--min-ready-per-failing-run", type=int, default=3)
    parser.add_argument("--fail-on-gate", action="store_true")
    args = parser.parse_args()

    cand_files = candidate_files_for(args.log_root, args.prompts, args.seeds)
    if not cand_files:
        raise SystemExit("No matching APRC-OAG candidate files found")

    existing_ids = existing_prompt_anchor_ids(args.log_root.rglob("oag_rc_candidates.jsonl"))
    runs = [
        summarize_run(path, existing_ids, k=args.k, max_per_failure=args.max_per_failure)
        for path in cand_files
    ]
    proposals = [prop for run in runs for prop in run["proposals"]]
    out_dir = args.output_root / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "icar_dry_run_summary.json").write_text(
        json.dumps(runs, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    write_jsonl(out_dir / "icar_round1_proposals.jsonl", proposals)
    flat_rows = []
    for prop in proposals:
        checks = prop["checks"]
        quality = prop["quality"]
        flat_rows.append(
            {
                "prompt": prop["prompt"],
                "seed": prop["seed"],
                "proposal_id": prop["proposal_id"],
                "parent_candidate": prop["parent_candidate"],
                "failure": prop["failure"],
                "status": prop["status"],
                "new_anchor_fraction": checks["new_anchor_fraction"],
                "n_levels": quality["n_levels"],
                "span_norm": quality["span_norm"],
                "has_min": quality["has_min"],
                "has_max": quality["has_max"],
                "token_cost": quality["token_cost"],
                "checks_all_ok": checks["all_ok"],
            }
        )
    pd.DataFrame(flat_rows).to_csv(out_dir / "icar_round1_proposals.csv", index=False)

    run_rows = []
    for run in runs:
        has_failure = bool(run["same_budget_parent_failures"])
        gate_pass = (not has_failure) or int(run["n_ready_for_scoring"]) >= int(args.min_ready_per_failing_run)
        run_rows.append(
            {
                "prompt": run["prompt"],
                "seed": run["seed"],
                "round0_selected_candidate": run["round0_selected_candidate"],
                "round0_selected_k": run["round0_selected_k"],
                "same_budget_parent": run["same_budget_parent"],
                "failures": ";".join(run["same_budget_parent_failures"]),
                "n_proposals": run["n_proposals"],
                "n_ready_for_scoring": run["n_ready_for_scoring"],
                "gate_pass": gate_pass,
            }
        )
    run_df = pd.DataFrame(run_rows)
    prop_df = pd.DataFrame(flat_rows)
    report = [
        "# ICAR Dry Run",
        "",
        f"- runs: {len(runs)}",
        f"- proposals: {len(proposals)}",
        f"- ready for scoring: {sum(1 for x in proposals if x['status'] == 'ready_for_scoring')}",
        "",
        "## Runs",
        run_df.to_markdown(index=False),
        "",
        "## Proposal Status",
        prop_df.groupby(["prompt", "status"]).size().reset_index(name="n").to_markdown(index=False)
        if len(prop_df)
        else "No proposals.",
        "",
        "## Gate",
        f"Passes local gate if every target run with a failure has at least {args.min_ready_per_failing_run} ready-for-scoring proposals.",
        "",
        f"- gate_pass: {bool(run_df['gate_pass'].all()) if len(run_df) else False}",
    ]
    (out_dir / "report.md").write_text("\n".join(report), encoding="utf-8")

    print(f"[ICAR dry-run] output={out_dir}")
    print(run_df.to_string(index=False))
    if len(prop_df):
        print()
        print(prop_df.groupby(["prompt", "status"]).size().reset_index(name="n").to_string(index=False))
    if args.fail_on_gate and (not bool(run_df["gate_pass"].all())):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
