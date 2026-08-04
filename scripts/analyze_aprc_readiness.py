#!/usr/bin/env python
"""Readiness audit for APRC-OAG gate artifacts.

This script is analysis-only. It reads completed OAG-RC/APRC run artifacts and
derives replay, contribution, scale-guard, and stability summaries. It never
scores essays, changes selected protocols, tunes certificate thresholds, or
uses test labels for selection.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
}


def _write_md_table(path: Path, title: str, rows: Sequence[Dict[str, Any]], notes: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}\n\n"]
    if notes:
        lines.append("## Notes\n")
        for note in notes:
            lines.append(f"- {note}\n")
        lines.append("\n")
    lines.append("## Rows\n")
    if not rows:
        lines.append("No rows.\n")
    else:
        fields = list(rows[0].keys())[:14]
        lines.append("| " + " | ".join(fields) + " |\n")
        lines.append("|" + "|".join("---" for _ in fields) + "|\n")
        for row in rows[:120]:
            lines.append("| " + " | ".join(str(row.get(field, "")).replace("|", "/") for field in fields) + " |\n")
    path.write_text("".join(lines), encoding="utf-8")


def _load_config(exp_dir: Path) -> Dict[str, Any]:
    return replay._load_config(exp_dir)  # type: ignore[attr-defined]


def _split_key(exp_dir: Path) -> str:
    return replay._expected_split_key(exp_dir)  # type: ignore[attr-defined]


def _candidate_id(row: Dict[str, Any]) -> str:
    return str(row.get("candidate_id") or "")


def _family(row: Dict[str, Any]) -> str:
    return str(row.get("candidate_family") or row.get("anchor_method") or "")


def _read_selection_rows(exp_dir: Path) -> List[Dict[str, Any]]:
    return replay._numeric_rows(read_csv_rows(exp_dir / "oag_rc_selection.csv"))  # type: ignore[attr-defined]


def _selected_summary(exp_dir: Path) -> Dict[str, Any]:
    selected = load_json(exp_dir / "oag_rc_selected_protocol.json")
    summary = load_json(exp_dir / "run_summary.json")
    return {"selected": selected, "summary": summary}


def _candidate_test_metrics(candidate_id: str, exp_dir: Path, posthoc_paths: Sequence[Path]) -> Dict[str, Any]:
    posthoc = replay._load_posthoc_tests(exp_dir, posthoc_paths)  # type: ignore[attr-defined]
    return replay._test_metrics_for(candidate_id, exp_dir, posthoc)  # type: ignore[attr-defined]


def build_readiness_summary(exp_dirs: Sequence[Path], posthoc_paths: Sequence[Path]) -> List[Dict[str, Any]]:
    naive = replay.build_naive_replay(exp_dirs, posthoc_paths)
    rows: List[Dict[str, Any]] = []
    by_run: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for row in naive:
        by_run.setdefault((str(row.get("prompt")), str(row.get("split")), str(row.get("exp_dir"))), []).append(row)
    for (prompt, split, exp_dir), run_rows in by_run.items():
        naive_best = next((row for row in run_rows if row.get("selected_by_naive")), {})
        aprc_sel = next((row for row in run_rows if row.get("selected_by_aprc")), {})
        candidate_count = len(run_rows)
        pass_count = sum(1 for row in run_rows if str(row.get("certificate_pass")).lower() == "true")
        unsafe_naive = bool(naive_best.get("unsafe_selection_flag")) if naive_best else None
        unsafe_aprc = bool(aprc_sel.get("unsafe_selection_flag")) if aprc_sel else None
        rows.append(
            {
                "prompt": prompt,
                "split": split,
                "exp_dir": exp_dir,
                "candidate_count": candidate_count,
                "certificate_rows_present": candidate_count > 0,
                "certificate_pass_count": pass_count,
                "reject_reasons_present": any(str(row.get("reject_reasons", "")) not in {"", "[]"} for row in run_rows),
                "naive_best_candidate": naive_best.get("candidate", ""),
                "aprc_selected_candidate": aprc_sel.get("candidate", ""),
                "naive_equals_aprc": naive_best.get("candidate", "") == aprc_sel.get("candidate", ""),
                "naive_unsafe_selection": unsafe_naive,
                "aprc_unsafe_selection": unsafe_aprc,
                "naive_test_qwk": naive_best.get("test_qwk", ""),
                "aprc_test_qwk": aprc_sel.get("test_qwk", ""),
                "naive_selection_regret": naive_best.get("selection_regret", ""),
                "aprc_selection_regret": aprc_sel.get("selection_regret", ""),
                "scale_collapse_candidate_count": sum(
                    1
                    for row in run_rows
                    if safe_float(row.get("test_range_coverage")) < 0.30 or safe_float(row.get("test_score_tv")) > 0.70
                ),
                "missing_posthoc_for_selected_or_naive": bool(naive_best.get("missing_posthoc_test")) or bool(aprc_sel.get("missing_posthoc_test")),
            }
        )
    return rows


def build_stability_status(exp_dirs: Sequence[Path], posthoc_paths: Sequence[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for exp_dir in exp_dirs:
        prompt = infer_prompt_label(exp_dir)
        config = _load_config(exp_dir)
        seed = (
            config.get("debug", {}).get("seed")
            or config.get("anchor_budget", {}).get("anchor_selection_seed")
            or ""
        )
        if prompt != "P7" or str(seed) != "43":
            continue
        selected_payload = _selected_summary(exp_dir)
        selected = selected_payload["selected"]
        summary = selected_payload["summary"]
        selection_rows = _read_selection_rows(exp_dir)
        selected_id = str(selected.get("candidate_id") or summary.get("oag_rc_selected_candidate_id") or "")
        selected_row = next((row for row in selection_rows if _candidate_id(row) == selected_id), {})
        baseline_rows = [row for row in selection_rows if _family(row) in BASELINE_FAMILIES]
        strongest_backbone = max(baseline_rows, key=lambda row: safe_float(row.get("oag_rc_objective")), default={})
        strongest_metrics = _candidate_test_metrics(_candidate_id(strongest_backbone), exp_dir, posthoc_paths) if strongest_backbone else {}
        rows.append(
            {
                "prompt": prompt,
                "seed": seed,
                "split": _split_key(exp_dir),
                "exp_dir": str(exp_dir),
                "selected_candidate": selected_id,
                "selected_family": selected_row.get("candidate_family", ""),
                "selected_reason": summary.get("oag_rc_selected_reason", selected.get("selected_reason", "")),
                "selected_test_qwk": summary.get("test_qwk"),
                "selected_test_mae": summary.get("mae"),
                "selected_high_recall": summary.get("high_recall"),
                "selected_max_recall": summary.get("max_recall"),
                "selected_sci": summary.get("SCI"),
                "selected_range_coverage": summary.get("range_coverage"),
                "selected_score_tv": summary.get("score_TV"),
                "strongest_backbone_candidate": _candidate_id(strongest_backbone),
                "strongest_backbone_family": _family(strongest_backbone),
                "strongest_backbone_val_objective": strongest_backbone.get("oag_rc_objective", ""),
                "strongest_backbone_test_qwk": strongest_metrics.get("test_qwk", ""),
                "strongest_backbone_missing_posthoc": strongest_metrics.get("missing_posthoc_test", "") if strongest_backbone else "",
            }
        )
    return rows


def _has_oag_signal(oag_rows: Sequence[Dict[str, Any]]) -> bool:
    by_key: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    for row in oag_rows:
        by_key.setdefault((str(row.get("prompt")), str(row.get("split"))), {})[str(row.get("ablation"))] = row
    for pair in by_key.values():
        base = pair.get("aprc_without_oag", {})
        with_oag = pair.get("aprc_with_oag", {})
        if not base or not with_oag:
            continue
        if with_oag.get("oag_candidate_selected") in {True, "True", "true"}:
            return True
        if with_oag.get("selected_protocol") != base.get("selected_protocol"):
            return True
    return False


def _scale_guard_has_effect(scale_rows: Sequence[Dict[str, Any]]) -> bool:
    by_key: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    for row in scale_rows:
        by_key.setdefault((str(row.get("prompt")), str(row.get("split"))), {})[str(row.get("ablation"))] = row
    for pair in by_key.values():
        no_scale = pair.get("aprc_no_scale_guard", {})
        full = pair.get("aprc_full", {})
        if no_scale and full and no_scale.get("selected_candidate") != full.get("selected_candidate"):
            return True
        if no_scale and no_scale.get("scale_collapse_flag") in {True, "True", "true"}:
            return True
    return False


def decide(
    readiness_rows: Sequence[Dict[str, Any]],
    oag_rows: Sequence[Dict[str, Any]],
    scale_rows: Sequence[Dict[str, Any]],
    stability_rows: Sequence[Dict[str, Any]],
) -> Tuple[str, List[str]]:
    notes: List[str] = []
    if not readiness_rows:
        return "NEED_MISSING_CANDIDATE_RUNS", ["No completed APRC/OAG-RC runs were found."]
    missing_posthoc = sum(1 for row in readiness_rows if row.get("missing_posthoc_for_selected_or_naive"))
    unsafe_naive = sum(1 for row in readiness_rows if row.get("naive_unsafe_selection") is True)
    unsafe_aprc = sum(1 for row in readiness_rows if row.get("aprc_unsafe_selection") is True)
    notes.append(f"APRC replay rows: {len(readiness_rows)}; missing selected/naive posthoc rows: {missing_posthoc}.")
    notes.append(f"Unsafe naive selections: {unsafe_naive}; unsafe APRC selections: {unsafe_aprc}.")
    if any(not row.get("certificate_rows_present") for row in readiness_rows):
        return "NEED_CERTIFICATE_FIX", notes + ["At least one run has no certificate candidate rows."]
    if missing_posthoc:
        return "NEED_MISSING_CANDIDATE_RUNS", notes + ["Posthoc test evidence is missing for naive or APRC selected candidates."]
    if unsafe_aprc > unsafe_naive:
        return "NEED_CERTIFICATE_FIX", notes + ["APRC appears less safe than naive V_sel selection."]
    if not oag_rows or not _has_oag_signal(oag_rows):
        return "NEED_MISSING_CANDIDATE_RUNS", notes + ["OAG contribution evidence is missing or currently shows no decision-level signal."]
    if not scale_rows or not _scale_guard_has_effect(scale_rows):
        return "NEED_MISSING_CANDIDATE_RUNS", notes + ["Scale-guard evidence is missing or has no observable effect in available runs."]
    if not stability_rows:
        return "NEED_MISSING_CANDIDATE_RUNS", notes + ["P7 seed43 corrected slim stability run was not found in the inspected artifacts."]
    return "READY_FOR_MINIMAL_ABLATION", notes + ["Replay, OAG contribution, scale guard, and stability artifacts are available."]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", required=True, help="Completed APRC/OAG-RC run directory or root.")
    parser.add_argument("--posthoc-csv", action="append", default=[], help="Optional split-hashed posthoc candidate-test CSV.")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    run_dirs = find_oag_rc_runs([Path(path) for path in args.run_dir])
    posthoc_paths = [Path(path) for path in args.posthoc_csv]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    readiness_rows = build_readiness_summary(run_dirs, posthoc_paths)
    oag_rows = replay.build_oag_contribution(run_dirs, posthoc_paths)
    scale_rows = replay.build_scale_guard_ablation(run_dirs, posthoc_paths)
    stability_rows = build_stability_status(run_dirs, posthoc_paths)
    decision, notes = decide(readiness_rows, oag_rows, scale_rows, stability_rows)

    write_csv(out_dir / "aprc_readiness_summary.csv", readiness_rows)
    write_csv(out_dir / "aprc_oag_contribution_check.csv", oag_rows)
    write_csv(out_dir / "aprc_scale_guard_evidence.csv", scale_rows)
    write_csv(out_dir / "aprc_stability_status.csv", stability_rows)
    _write_md_table(out_dir / "aprc_readiness_summary.md", "APRC Readiness Summary", readiness_rows, notes)
    _write_md_table(out_dir / "aprc_oag_contribution_check.md", "APRC OAG Contribution Check", oag_rows, notes)
    _write_md_table(out_dir / "aprc_scale_guard_evidence.md", "APRC Scale Guard Evidence", scale_rows, notes)
    _write_md_table(out_dir / "aprc_stability_status.md", "APRC Stability Status", stability_rows, notes)

    report = [
        "# APRC-OAG Readiness Report\n\n",
        "## Decision\n",
        f"- {decision}\n\n",
        "## Files Read\n",
        *[f"- {path}\n" for path in run_dirs],
        "\n## Evidence Summary\n",
        *[f"- {note}\n" for note in notes],
        "\n## Outputs\n",
        "- `aprc_readiness_summary.csv`\n",
        "- `aprc_oag_contribution_check.csv`\n",
        "- `aprc_scale_guard_evidence.csv`\n",
        "- `aprc_stability_status.csv`\n",
        "\n## Constraints\n",
        "This report is artifact-only. Test metrics are post-selection attribution and are not used to tune thresholds or modify protocols.\n",
    ]
    (out_dir / "aprc_oag_readiness_report.md").write_text("".join(report), encoding="utf-8")
    manifest = {
        "decision": decision,
        "runs": [str(path) for path in run_dirs],
        "posthoc_csv": [str(path) for path in posthoc_paths],
        "output_dir": str(out_dir),
        "notes": notes,
    }
    (out_dir / "aprc_oag_readiness_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
