#!/usr/bin/env python
"""Shared helpers for APRC-OAG artifact-only analysis scripts."""
from __future__ import annotations

import ast
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis import analyze_aprc_oag_replay as replay  # noqa: E402
from scripts.analysis.summarize_oag_rc_gates import (  # noqa: E402
    find_oag_rc_runs,
    infer_prompt_label,
    load_json,
    read_csv_rows,
    safe_float,
    safe_int,
    write_csv,
)


BASELINE_FAMILIES = {
    "no_anchor_backbone",
    "static_backbone",
    "scale_ladder_backbone",
    "density_scale_ladder_backbone",
    "retrieval_backbone",
    "scale_grounded_static_backbone",
    "scale_grounded_density_scale_ladder_backbone",
    "scale_grounded_retrieval_backbone",
}
OAG_FAMILIES = {
    "ordinal_boundary_budget",
    "ordinal_boundary_instruction_budget",
    "retrieval_grounded_ordinal_boundary_budget",
    "retrieval_grounded_ordinal_boundary_instruction_budget",
}
WEIGHTED_OAG_FAMILIES = {"ordinal_boundary_budget", "ordinal_boundary_instruction_budget"}
RETRIEVAL_GROUNDED_OAG_FAMILIES = {
    "retrieval_grounded_ordinal_boundary_budget",
    "retrieval_grounded_ordinal_boundary_instruction_budget",
}


def ensure_repo_root() -> Path:
    return REPO_ROOT


def candidate_id(row: Dict[str, Any]) -> str:
    return str(row.get("candidate_id") or row.get("candidate") or "")


def family(row: Dict[str, Any]) -> str:
    return str(row.get("candidate_family") or row.get("anchor_method") or "")


def split_key(exp_dir: Path) -> str:
    return replay._expected_split_key(exp_dir)  # type: ignore[attr-defined]


def load_config(exp_dir: Path) -> Dict[str, Any]:
    return replay._load_config(exp_dir)  # type: ignore[attr-defined]


def numeric_selection_rows(exp_dir: Path) -> List[Dict[str, Any]]:
    return replay._numeric_rows(read_csv_rows(exp_dir / "oag_rc_selection.csv"))  # type: ignore[attr-defined]


def load_posthoc(exp_dir: Path, posthoc_paths: Sequence[Path]) -> Dict[str, Dict[str, Any]]:
    return replay._load_posthoc_tests(exp_dir, posthoc_paths)  # type: ignore[attr-defined]


def test_metrics(candidate: str, exp_dir: Path, posthoc: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    return replay._test_metrics_for(candidate, exp_dir, posthoc)  # type: ignore[attr-defined]


def selected_candidate_id(exp_dir: Path) -> str:
    selected = load_json(exp_dir / "oag_rc_selected_protocol.json")
    summary = load_json(exp_dir / "run_summary.json")
    return str(selected.get("candidate_id") or summary.get("oag_rc_selected_candidate_id") or "")


def load_candidate_jsonl(exp_dir: Path) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    path = exp_dir / "oag_rc_candidates.jsonl"
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows[candidate_id(row)] = row
    return rows


def parse_jsonish_list(value: Any) -> List[Any]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return value
    text = str(value)
    try:
        parsed = json.loads(text)
    except Exception:
        try:
            parsed = ast.literal_eval(text)
        except Exception:
            return []
    return parsed if isinstance(parsed, list) else []


def candidate_dir(exp_dir: Path, row: Dict[str, Any]) -> Path:
    raw = row.get("candidate_dir") or row.get("candidate_path") or ""
    if raw:
        path = Path(str(raw))
        if not path.is_absolute():
            path = REPO_ROOT / path
        return path
    return exp_dir / "candidates" / candidate_id(row)


def selected_by_naive(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return max(rows, key=lambda row: safe_float(row.get("val_sel_qwk")), default={})


def is_oag_family(name: str) -> bool:
    return name in OAG_FAMILIES


def is_weighted_oag(name: str) -> bool:
    return name in WEIGHTED_OAG_FAMILIES


def is_retrieval_grounded_oag(name: str) -> bool:
    return name in RETRIEVAL_GROUNDED_OAG_FAMILIES


def jaccard(left: Iterable[Any], right: Iterable[Any]) -> float:
    a = {str(x) for x in left}
    b = {str(x) for x in right}
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def entropy_from_counts(counts: Dict[str, int]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    value = 0.0
    for count in counts.values():
        if count <= 0:
            continue
        p = count / total
        value -= p * math.log(p, 2)
    return value


def row_bool(value: Any) -> bool:
    return value is True or str(value).lower() in {"true", "1", "yes"}


def write_md_table(path: Path, title: str, rows: Sequence[Dict[str, Any]], notes: Sequence[str] = (), limit: int = 80) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}\n\n"]
    if notes:
        lines.append("## Notes\n")
        for note in notes:
            lines.append(f"- {note}\n")
        lines.append("\n")
    if not rows:
        lines.append("No rows.\n")
    else:
        fields: List[str] = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
        fields = fields[:16]
        lines.append("| " + " | ".join(fields) + " |\n")
        lines.append("|" + "|".join("---" for _ in fields) + "|\n")
        for row in rows[:limit]:
            lines.append("| " + " | ".join(str(row.get(field, "")).replace("|", "/") for field in fields) + " |\n")
        if len(rows) > limit:
            lines.append(f"\nShowing {limit}/{len(rows)} rows.\n")
    path.write_text("".join(lines), encoding="utf-8")


def collect_default_posthoc_paths(run_roots: Sequence[Path], extra: Sequence[str] = ()) -> List[Path]:
    paths: List[Path] = [Path(item) for item in extra]
    for root in run_roots:
        if root.exists():
            paths.extend(sorted(root.rglob("oag_rc_candidate_posthoc_test.csv")))
    unique: List[Path] = []
    seen = set()
    for path in paths:
        key = str(path)
        if key not in seen:
            unique.append(path)
            seen.add(key)
    return unique


def find_runs(run_dirs: Sequence[str]) -> List[Path]:
    return find_oag_rc_runs([Path(item) for item in run_dirs])


def read_csv_dicts(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

