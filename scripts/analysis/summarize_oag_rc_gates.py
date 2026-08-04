#!/usr/bin/env python
"""Summarize OAG-RC gate runs across prompts.

This script is intentionally log-only: it reads completed OAG-RC run outputs and
does not rescore essays, inspect test labels beyond recorded post-selection
metrics, or modify any experiment artifact.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

OAG_FAMILIES = {"ordinal_boundary_budget", "retrieval_grounded_ordinal_boundary_budget"}


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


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


def safe_int(value: Any, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _prompt_label_from_config(exp_dir: Path) -> str:
    for path in [exp_dir / "config.yaml", exp_dir.parent / "config.yaml", exp_dir.parent / "config.yaml.json"]:
        if not path.exists():
            continue
        try:
            text = path.read_text(encoding="utf-8")
            payload = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
            essay_set = int((payload or {}).get("data", {}).get("essay_set", 0) or 0)
        except Exception:
            continue
        if 1 <= essay_set <= 8:
            return f"P{essay_set}"
    return ""


def infer_prompt_label(exp_dir: Path) -> str:
    from_config = _prompt_label_from_config(exp_dir)
    if from_config:
        return from_config
    pattern = re.compile(r"(?<![a-z0-9])p([1-8])(?![0-9])", re.IGNORECASE)
    for part in reversed(exp_dir.parts):
        low = part.lower()
        if low in {"p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8"}:
            return low.upper()
        match = pattern.search(low)
        if match:
            return f"P{match.group(1)}"
    return exp_dir.parent.name or exp_dir.name


def find_oag_rc_runs(paths: Sequence[Path]) -> List[Path]:
    runs: List[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if (path / "oag_rc_selection.csv").exists():
            candidate = path
            if candidate not in seen:
                runs.append(candidate)
                seen.add(candidate)
            continue
        for candidate in path.rglob("oag_rc_selection.csv"):
            exp_dir = candidate.parent
            if exp_dir not in seen:
                runs.append(exp_dir)
                seen.add(exp_dir)
    return sorted(runs, key=lambda p: str(p))


def best_row(rows: Sequence[Dict[str, str]], key: str) -> Optional[Dict[str, str]]:
    if not rows:
        return None
    return max(rows, key=lambda row: safe_float(row.get(key)))


def family_label(row: Dict[str, Any]) -> str:
    return str(row.get("candidate_family") or row.get("anchor_method") or "")


def summarize_run(exp_dir: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    summary = load_json(exp_dir / "run_summary.json")
    selected = load_json(exp_dir / "oag_rc_selected_protocol.json")
    rows = read_csv_rows(exp_dir / "oag_rc_selection.csv")
    prompt = infer_prompt_label(exp_dir)

    selected_id = str(summary.get("oag_rc_selected_candidate_id") or selected.get("candidate_id") or "")
    parent_id = str(summary.get("oag_rc_parent_candidate_id") or selected.get("parent_candidate_id") or "")
    selected_row = next((row for row in rows if str(row.get("candidate_id")) == selected_id), {})
    parent_row = next((row for row in rows if str(row.get("candidate_id")) == parent_id), {})
    retrieval_row = next((row for row in rows if str(row.get("candidate_id")) == "retrieval_k9"), {})
    static_rows = [row for row in rows if family_label(row) == "static_backbone"]
    oag_rows = [row for row in rows if family_label(row) in OAG_FAMILIES]
    expanded_oag_rows = [row for row in oag_rows if safe_int(row.get("anchor_count") or row.get("k")) > 9]

    best_objective = best_row(rows, "oag_rc_objective") or {}
    best_val_sel = best_row(rows, "val_sel_qwk") or {}
    best_oag_objective = best_row(oag_rows, "oag_rc_objective") or {}
    best_static_objective = best_row(static_rows, "oag_rc_objective") or {}
    best_expanded_oag = best_row(expanded_oag_rows, "oag_rc_objective") or {}

    gate_row = {
        "prompt": prompt,
        "exp_dir": str(exp_dir),
        "selected_candidate": selected_id,
        "selected_family": family_label(selected_row),
        "selected_reason": summary.get("oag_rc_selected_reason") or selected.get("selected_reason"),
        "parent_candidate": parent_id,
        "parent_family": family_label(parent_row),
        "parent_selection_reason": summary.get("oag_rc_parent_selection_reason") or selected.get("parent_selection_reason"),
        "test_qwk": summary.get("test_qwk"),
        "val_qwk": summary.get("val_qwk"),
        "val_diag_qwk": summary.get("val_diag_qwk"),
        "val_sel_qwk": summary.get("val_sel_qwk"),
        "mae": summary.get("mae"),
        "high_recall": summary.get("high_recall"),
        "max_recall": summary.get("max_recall"),
        "SCI": summary.get("SCI"),
        "range_coverage": summary.get("range_coverage"),
        "score_TV": summary.get("score_TV"),
        "tokens": summary.get("tokens"),
        "candidate_count": summary.get("oag_rc_candidate_count") or len(rows),
        "best_objective_candidate": best_objective.get("candidate_id"),
        "best_objective_family": family_label(best_objective),
        "best_objective": best_objective.get("oag_rc_objective"),
        "best_val_sel_candidate": best_val_sel.get("candidate_id"),
        "best_val_sel_qwk": best_val_sel.get("val_sel_qwk"),
        "best_oag_candidate": best_oag_objective.get("candidate_id"),
        "best_oag_objective": best_oag_objective.get("oag_rc_objective"),
        "best_static_candidate": best_static_objective.get("candidate_id"),
        "best_static_objective": best_static_objective.get("oag_rc_objective"),
        "retrieval_objective": retrieval_row.get("oag_rc_objective"),
        "retrieval_val_sel_qwk": retrieval_row.get("val_sel_qwk"),
        "best_expanded_oag_candidate": best_expanded_oag.get("candidate_id"),
        "best_expanded_oag_objective": best_expanded_oag.get("oag_rc_objective"),
        "selected_is_oag_family": family_label(selected_row) in OAG_FAMILIES,
        "selected_is_retrieval": family_label(selected_row) == "retrieval_backbone",
    }

    family_groups: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        family_groups[family_label(row)].append(row)
    family_rows: List[Dict[str, Any]] = []
    for family, group in sorted(family_groups.items()):
        best_obj = best_row(group, "oag_rc_objective") or {}
        best_sel = best_row(group, "val_sel_qwk") or {}
        family_rows.append(
            {
                "prompt": prompt,
                "exp_dir": str(exp_dir),
                "candidate_family": family,
                "n_candidates": len(group),
                "best_objective_candidate": best_obj.get("candidate_id"),
                "best_objective": best_obj.get("oag_rc_objective"),
                "best_objective_val_sel_qwk": best_obj.get("val_sel_qwk"),
                "best_objective_val_diag_qwk": best_obj.get("val_diag_qwk"),
                "best_objective_anchor_count": best_obj.get("anchor_count"),
                "best_val_sel_candidate": best_sel.get("candidate_id"),
                "best_val_sel_qwk": best_sel.get("val_sel_qwk"),
                "selected_from_family": selected_id in {str(row.get("candidate_id")) for row in group},
            }
        )
    return gate_row, family_rows


def decision_from_rows(rows: Sequence[Dict[str, Any]]) -> Tuple[str, List[str]]:
    notes: List[str] = []
    if not rows:
        return "NO_RUNS_FOUND", ["No OAG-RC run directories were found."]
    selected_oag = sum(1 for row in rows if row.get("selected_is_oag_family") in {True, "True", "true"})
    selected_retrieval = sum(1 for row in rows if row.get("selected_is_retrieval") in {True, "True", "true"})
    strong_qwk = [row for row in rows if safe_float(row.get("test_qwk")) >= 0.48]
    weak_qwk = [row for row in rows if safe_float(row.get("test_qwk")) < 0.35]
    if selected_oag >= 2 and len(strong_qwk) >= max(1, len(rows) - 1) and not weak_qwk:
        decision = "PASS_PRELIMINARY_NEEDS_ABLATION_AND_STABILITY"
    elif weak_qwk:
        decision = "INCONCLUSIVE_OR_FAIL_NEEDS_DIAGNOSIS"
    else:
        decision = "INCONCLUSIVE_NEEDS_ABLATION"
    notes.append(f"OAG-family selected on {selected_oag}/{len(rows)} prompts; retrieval selected on {selected_retrieval}/{len(rows)} prompts.")
    notes.append(f"{len(strong_qwk)}/{len(rows)} prompts reached raw test QWK >= 0.48; {len(weak_qwk)} prompts fell below 0.35.")
    notes.append("This decision is gate-level only. It is not a full-fold or cross-seed claim.")
    return decision, notes


def write_report(path: Path, gate_rows: Sequence[Dict[str, Any]], family_rows: Sequence[Dict[str, Any]]) -> None:
    decision, notes = decision_from_rows(gate_rows)
    lines = [
        "# OAG-RC Gate Diagnostic Summary\n\n",
        "## Decision\n",
        f"- {decision}\n",
    ]
    for note in notes:
        lines.append(f"- {note}\n")
    lines.extend(
        [
            "\n## Main Gap\n",
            "The strongest remaining top-conference gap is not whether OAG-RC can run, but whether ordinal boundary allocation contributes beyond a validation-side chooser over static and retrieval anchors. The next required evidence is ablation and split stability.\n\n",
            "## Prompt Results\n",
            "| prompt | selected | family | reason | test QWK | val_sel QWK | val_diag QWK | high recall | SCI | range | TV | tokens |\n",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n",
        ]
    )
    for row in gate_rows:
        lines.append(
            "| {prompt} | {selected_candidate} | {selected_family} | {selected_reason} | {test_qwk:.4f} | {val_sel_qwk:.4f} | {val_diag_qwk:.4f} | {high_recall:.4f} | {SCI:.4f} | {range_coverage:.4f} | {score_TV:.4f} | {tokens} |\n".format(
                prompt=row.get("prompt", ""),
                selected_candidate=row.get("selected_candidate", ""),
                selected_family=row.get("selected_family", ""),
                selected_reason=row.get("selected_reason", ""),
                test_qwk=safe_float(row.get("test_qwk")),
                val_sel_qwk=safe_float(row.get("val_sel_qwk")),
                val_diag_qwk=safe_float(row.get("val_diag_qwk")),
                high_recall=safe_float(row.get("high_recall")),
                SCI=safe_float(row.get("SCI")),
                range_coverage=safe_float(row.get("range_coverage")),
                score_TV=safe_float(row.get("score_TV")),
                tokens=row.get("tokens", ""),
            )
        )
    lines.extend(
        [
            "\n## Required Next Evidence\n",
            "- Ablation: retrieval only vs static only vs plain OAG vs retrieval-grounded OAG vs full OAG-RC under the same split and budget.\n",
            "- Stability: same-split rerun plus one additional split/seed before any full-fold run.\n",
            "- Cost: report QWK and boundary metrics per token budget, because OAG-RC currently evaluates multiple candidates per prompt.\n",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", default=[], help="OAG-RC run dir or root containing runs. Can be repeated.")
    parser.add_argument("--output-dir", default=None, help="Directory for summary outputs. Defaults to the first run/root directory.")
    args = parser.parse_args(argv)

    if not args.run_dir:
        parser.error("at least one --run-dir is required")
    input_paths = [Path(p) for p in args.run_dir]
    run_dirs = find_oag_rc_runs(input_paths)
    output_dir = Path(args.output_dir) if args.output_dir else (input_paths[0] / "analysis")
    gate_rows: List[Dict[str, Any]] = []
    family_rows: List[Dict[str, Any]] = []
    for exp_dir in run_dirs:
        gate_row, per_family = summarize_run(exp_dir)
        gate_rows.append(gate_row)
        family_rows.extend(per_family)

    write_csv(output_dir / "oag_rc_gate_summary.csv", gate_rows)
    write_csv(output_dir / "oag_rc_candidate_family_summary.csv", family_rows)
    write_report(output_dir / "oag_rc_selection_risk_report.md", gate_rows, family_rows)
    decision, notes = decision_from_rows(gate_rows)
    print(json.dumps({"decision": decision, "n_runs": len(gate_rows), "notes": notes, "output_dir": str(output_dir)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
