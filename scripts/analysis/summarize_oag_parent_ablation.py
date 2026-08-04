#!/usr/bin/env python
"""Summarize parent-only OAG ablation runs.

The script reads completed ``phase1_comparison_table.csv`` files from prompt
directories and writes a compact cross-prompt table plus a decision report. It
does not run scoring or change any experiment artifact.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


OAG_METHODS = {
    "ordinal_anchor_graph_k_anchor",
    "ordinal_anchor_graph_weighted_k_anchor",
    "ordinal_anchor_graph_retrieval_grounded_k_anchor",
}
BASELINE_METHODS = {"static_k_anchor", "retrieval_k_anchor"}


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def infer_prompt_label(path: Path) -> str:
    for part in reversed(path.parts):
        low = part.lower()
        for prompt in ("p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8"):
            if low == prompt or low.startswith(prompt + "_") or low.startswith(prompt + "-"):
                return prompt.upper()
    return path.name


def find_prompt_tables(paths: Sequence[Path]) -> List[Path]:
    tables: List[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if (path / "phase1_comparison_table.csv").exists():
            table = path / "phase1_comparison_table.csv"
            if table not in seen:
                tables.append(table)
                seen.add(table)
            continue
        for table in path.rglob("phase1_comparison_table.csv"):
            if table not in seen:
                tables.append(table)
                seen.add(table)
    return sorted(tables, key=lambda p: str(p))


def best_by(rows: Sequence[Dict[str, str]], metric: str, reverse: bool = True) -> Optional[Dict[str, str]]:
    if not rows:
        return None
    return sorted(rows, key=lambda row: safe_float(row.get(metric)), reverse=reverse)[0]


def summarize_prompt(table: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    prompt = infer_prompt_label(table.parent)
    rows = read_csv_rows(table)
    method_rows = []
    for row in rows:
        method = row.get("method", "")
        method_rows.append(
            {
                "prompt": prompt,
                "method": method,
                "k": row.get("k", ""),
                "test_qwk": row.get("test_qwk", ""),
                "val_qwk": row.get("val_qwk", ""),
                "mae": row.get("mae", ""),
                "high_recall": row.get("high_recall", ""),
                "max_recall": row.get("max_recall", ""),
                "SCI": row.get("SCI", ""),
                "range_coverage": row.get("range_coverage", ""),
                "score_TV": row.get("score_TV", ""),
                "tokens": row.get("tokens", ""),
                "exp_dir": row.get("exp_dir", ""),
            }
        )
    baselines = [row for row in method_rows if row["method"] in BASELINE_METHODS]
    oags = [row for row in method_rows if row["method"] in OAG_METHODS]
    best_baseline = best_by(baselines, "test_qwk") or {}
    best_oag = best_by(oags, "test_qwk") or {}
    best_any = best_by(method_rows, "test_qwk") or {}
    best_boundary_oag = max(
        oags,
        key=lambda row: (
            safe_float(row.get("high_recall")),
            safe_float(row.get("range_coverage")),
            -safe_float(row.get("score_TV"), 1.0),
            safe_float(row.get("SCI")),
        ),
        default={},
    )
    prompt_summary = {
        "prompt": prompt,
        "table": str(table),
        "best_any_method": best_any.get("method"),
        "best_any_test_qwk": best_any.get("test_qwk"),
        "best_baseline_method": best_baseline.get("method"),
        "best_baseline_test_qwk": best_baseline.get("test_qwk"),
        "best_oag_method": best_oag.get("method"),
        "best_oag_test_qwk": best_oag.get("test_qwk"),
        "best_oag_minus_best_baseline_qwk": safe_float(best_oag.get("test_qwk")) - safe_float(best_baseline.get("test_qwk")),
        "best_boundary_oag_method": best_boundary_oag.get("method"),
        "best_boundary_oag_high_recall": best_boundary_oag.get("high_recall"),
        "best_boundary_oag_range_coverage": best_boundary_oag.get("range_coverage"),
        "best_boundary_oag_score_TV": best_boundary_oag.get("score_TV"),
        "oag_is_best_any": best_any.get("method") in OAG_METHODS,
    }
    return method_rows, prompt_summary


def decision(prompt_summaries: Sequence[Dict[str, Any]]) -> Tuple[str, List[str]]:
    if not prompt_summaries:
        return "NO_TABLES_FOUND", ["No phase1 comparison tables were found."]
    oag_best = [row for row in prompt_summaries if row.get("oag_is_best_any") in {True, "True", "true"}]
    close_or_better = [
        row
        for row in prompt_summaries
        if safe_float(row.get("best_oag_minus_best_baseline_qwk"), -999.0) >= -0.03
    ]
    if len(oag_best) >= 2 or len(close_or_better) >= 2:
        label = "OAG_PARENT_ABLATION_SUPPORTS_CONTINUATION"
    else:
        label = "OAG_PARENT_ABLATION_WEAK"
    notes = [
        f"OAG is best method on {len(oag_best)}/{len(prompt_summaries)} prompts.",
        f"OAG is within 0.03 QWK of the best static/retrieval baseline on {len(close_or_better)}/{len(prompt_summaries)} prompts.",
        "This is still a parent-only gate; it does not replace split stability or full-fold evidence.",
    ]
    return label, notes


def write_report(path: Path, prompt_summaries: Sequence[Dict[str, Any]]) -> None:
    label, notes = decision(prompt_summaries)
    lines = ["# OAG Parent-Only Ablation Summary\n\n", "## Decision\n", f"- {label}\n"]
    for note in notes:
        lines.append(f"- {note}\n")
    lines.extend(
        [
            "\n## Prompt-Level Summary\n",
            "| prompt | best any | best any QWK | best baseline | baseline QWK | best OAG | OAG QWK | OAG-baseline gap |\n",
            "|---|---|---:|---|---:|---|---:|---:|\n",
        ]
    )
    for row in prompt_summaries:
        lines.append(
            "| {prompt} | {best_any_method} | {best_any_test_qwk:.4f} | {best_baseline_method} | {best_baseline_test_qwk:.4f} | {best_oag_method} | {best_oag_test_qwk:.4f} | {gap:.4f} |\n".format(
                prompt=row.get("prompt", ""),
                best_any_method=row.get("best_any_method", ""),
                best_any_test_qwk=safe_float(row.get("best_any_test_qwk")),
                best_baseline_method=row.get("best_baseline_method", ""),
                best_baseline_test_qwk=safe_float(row.get("best_baseline_test_qwk")),
                best_oag_method=row.get("best_oag_method", ""),
                best_oag_test_qwk=safe_float(row.get("best_oag_test_qwk")),
                gap=safe_float(row.get("best_oag_minus_best_baseline_qwk")),
            )
        )
    lines.extend(
        [
            "\n## Interpretation\n",
            "- If OAG is close to or above static/retrieval on at least two prompts, the ordinal-boundary anchor family is worth stability testing.\n",
            "- If OAG is consistently below retrieval/static, the main claim should be downgraded to risk-controlled anchor analysis rather than an OAG main method.\n",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", action="append", default=[], help="Prompt directory or root containing prompt directories.")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)
    if not args.run_root:
        parser.error("at least one --run-root is required")
    roots = [Path(p) for p in args.run_root]
    tables = find_prompt_tables(roots)
    output_dir = Path(args.output_dir) if args.output_dir else roots[0] / "analysis"
    all_rows: List[Dict[str, Any]] = []
    prompt_summaries: List[Dict[str, Any]] = []
    for table in tables:
        rows, prompt_summary = summarize_prompt(table)
        all_rows.extend(rows)
        prompt_summaries.append(prompt_summary)
    write_csv(output_dir / "oag_parent_ablation_comparison.csv", all_rows)
    write_csv(output_dir / "oag_parent_ablation_prompt_summary.csv", prompt_summaries)
    write_report(output_dir / "oag_parent_ablation_summary.md", prompt_summaries)
    label, notes = decision(prompt_summaries)
    print({"decision": label, "n_prompts": len(prompt_summaries), "notes": notes, "output_dir": str(output_dir)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
