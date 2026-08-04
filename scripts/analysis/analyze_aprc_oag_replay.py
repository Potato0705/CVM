#!/usr/bin/env python
"""APRC-OAG replay and ablation analysis over completed gate artifacts.

This script is analysis-only. It reads completed APRC/OAG-RC run directories,
their validation-side candidate tables, selected-protocol summaries, and
optional posthoc candidate-test CSVs. It never scores essays, changes selected
protocols, tunes certificate thresholds, or mixes candidates across splits.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import run_anchor_budget_experiment as runner  # noqa: E402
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
OAG_FAMILIES = {
    "ordinal_boundary_budget",
    "retrieval_grounded_ordinal_boundary_budget",
}
SCALE_GROUNDED_FAMILIES = {
    "scale_grounded_static_backbone",
    "scale_grounded_density_scale_ladder_backbone",
    "scale_grounded_retrieval_backbone",
}


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_config(exp_dir: Path) -> Dict[str, Any]:
    for path in [exp_dir / "config.yaml", exp_dir.parent / "config.yaml", exp_dir.parent / "config.yaml.json"]:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".json":
            return json.loads(text)
        import yaml

        return yaml.safe_load(text) or {}
    return {}


def _numeric_rows(rows: Sequence[Dict[str, str]]) -> List[Dict[str, Any]]:
    out_rows: List[Dict[str, Any]] = []
    for row in rows:
        out: Dict[str, Any] = dict(row)
        for key, value in row.items():
            if value in (None, ""):
                continue
            if key in {"k", "anchor_count", "anchor_token_cost", "prompt_tokens", "completion_tokens"}:
                out[key] = safe_int(value)
            elif key.startswith(("val_", "bootstrap_", "oag_rc_", "diag_")):
                if key.endswith("_pass") or key.endswith("_eligible_initial"):
                    out[key] = str(value).lower() in {"true", "1", "yes"}
                elif key.endswith("_reasons"):
                    out[key] = value
                else:
                    out[key] = safe_float(value)
        out_rows.append(out)
    return out_rows


def _candidate_id(row: Dict[str, Any]) -> str:
    return str(row.get("candidate_id") or "")


def _family(row: Dict[str, Any]) -> str:
    return str(row.get("candidate_family") or row.get("anchor_method") or "")


def _risk_pass(row: Dict[str, Any]) -> bool:
    value = row.get("oag_rc_risk_certificate_pass", "")
    return value is True or str(value).lower() in {"true", "1", "yes"}


def _diag_sel_gap(row: Dict[str, Any]) -> float:
    return abs(safe_float(row.get("val_sel_qwk")) - safe_float(row.get("val_diag_qwk")))


def _candidate_anchor_payload(exp_dir: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for row in _read_jsonl(exp_dir / "oag_rc_candidates.jsonl"):
        out[_candidate_id(row)] = row
    return out


def _default_posthoc_path(exp_dir: Path) -> Path:
    return exp_dir / "posthoc_candidate_test" / "oag_rc_candidate_posthoc_test.csv"


def _split_key_from_hashes(hashes: Dict[str, Any]) -> str:
    return "|".join(
        [
            str(hashes.get("train_ids_hash", "")),
            str(hashes.get("val_ids_hash", "")),
            str(hashes.get("test_ids_hash", "")),
        ]
    )


def _expected_split_key(exp_dir: Path) -> str:
    selected = load_json(exp_dir / "oag_rc_selected_protocol.json")
    return _split_key_from_hashes(selected.get("split_hashes") or {})


def _posthoc_row_split_key(row: Dict[str, Any]) -> str:
    if row.get("train_ids_hash") or row.get("val_ids_hash") or row.get("test_ids_hash"):
        return _split_key_from_hashes(row)
    split = str(row.get("split", ""))
    if split.count("|") >= 2:
        return split
    return ""


def _load_posthoc_tests(exp_dir: Path, extra_paths: Sequence[Path]) -> Dict[str, Dict[str, Any]]:
    default_path = _default_posthoc_path(exp_dir)
    tests: Dict[str, Dict[str, Any]] = {}
    if default_path.exists():
        for row in read_csv_rows(default_path):
            cid = _candidate_id(row)
            if cid:
                tests[cid] = row
    expected_split = _expected_split_key(exp_dir)
    for path in extra_paths:
        if not path.exists():
            continue
        for row in read_csv_rows(path):
            row_split = _posthoc_row_split_key(row)
            if not row_split or (expected_split and row_split != expected_split):
                continue
            cid = _candidate_id(row)
            if cid:
                tests[cid] = row
    return tests


def _selected_summary_test(exp_dir: Path) -> Dict[str, Any]:
    summary = load_json(exp_dir / "run_summary.json")
    selected = load_json(exp_dir / "oag_rc_selected_protocol.json")
    cid = str(selected.get("candidate_id") or summary.get("oag_rc_selected_candidate_id") or "")
    return {
        "candidate_id": cid,
        "test_qwk": summary.get("test_qwk"),
        "test_mae": summary.get("mae"),
        "test_high_recall": summary.get("high_recall"),
        "test_max_recall": summary.get("max_recall"),
        "test_sci": summary.get("SCI"),
        "test_range_coverage": summary.get("range_coverage"),
        "test_score_tv": summary.get("score_TV"),
    }


def _test_metrics_for(candidate_id: str, exp_dir: Path, posthoc: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    selected = _selected_summary_test(exp_dir)
    if candidate_id == selected.get("candidate_id"):
        return selected
    row = posthoc.get(candidate_id, {})
    if not row:
        return {
            "candidate_id": candidate_id,
            "test_qwk": "",
            "test_mae": "",
            "test_high_recall": "",
            "test_max_recall": "",
            "test_sci": "",
            "test_range_coverage": "",
            "test_score_tv": "",
            "missing_posthoc_test": True,
        }
    return {
        "candidate_id": candidate_id,
        "test_qwk": row.get("test_qwk"),
        "test_mae": row.get("test_mae"),
        "test_high_recall": row.get("test_high_recall"),
        "test_max_recall": row.get("test_max_recall"),
        "test_sci": row.get("test_SCI"),
        "test_range_coverage": row.get("test_range_coverage"),
        "test_score_tv": row.get("test_score_TV"),
        "missing_posthoc_test": False,
    }


def _validation_certificate_unsafe(row: Dict[str, Any]) -> bool:
    if not _risk_pass(row):
        return True
    if _diag_sel_gap(row) > 0.25:
        return True
    return False


def _test_observed_unsafe_reasons(metrics: Dict[str, Any]) -> List[str]:
    reasons: List[str] = []
    range_cov = safe_float(metrics.get("test_range_coverage"))
    tv = safe_float(metrics.get("test_score_tv"))
    sci = safe_float(metrics.get("test_sci"), default=1.0)
    high_recall = safe_float(metrics.get("test_high_recall"), default=1.0)
    max_recall = safe_float(metrics.get("test_max_recall"), default=1.0)
    if range_cov and range_cov < 0.30:
        reasons.append("test_range_coverage_low")
    if tv > 0.70:
        reasons.append("test_score_tv_high")
    if abs(sci - 1.0) > 0.35:
        reasons.append("test_sci_far_from_one")
    if high_recall < 0.10:
        reasons.append("test_high_recall_collapse")
    if max_recall == 0.0:
        reasons.append("test_max_recall_zero")
    return reasons


def _test_observed_unsafe(metrics: Dict[str, Any]) -> bool:
    return bool(_test_observed_unsafe_reasons(metrics))


def _unsafe_selection(row: Dict[str, Any], metrics: Dict[str, Any]) -> bool:
    if _validation_certificate_unsafe(row):
        return True
    if _test_observed_unsafe(metrics):
        return True
    return False


def _base_k(rows: Sequence[Dict[str, Any]]) -> int:
    ks = [safe_int(row.get("anchor_count") or row.get("k")) for row in rows if safe_int(row.get("anchor_count") or row.get("k")) > 0]
    return min(ks) if ks else 9


def _replay_selection(rows: Sequence[Dict[str, Any]], config: Dict[str, Any]) -> Dict[str, Any]:
    if not rows:
        return {}
    selected, _parent, _reason = runner.choose_oag_risk_controlled_candidate(rows, config=config, base_k=_base_k(rows))
    return selected


def _no_scale_config(config: Dict[str, Any]) -> Dict[str, Any]:
    cfg = copy.deepcopy(config)
    rc = cfg.setdefault("anchor_budget", {}).setdefault("oag_risk_controlled", {})
    rc["scale_risk_guard_enabled"] = False
    rc["scale_risk_min_range_coverage"] = 0.0
    rc["scale_risk_wide_min_range_coverage"] = 0.0
    rc["scale_risk_ultrawide_min_range_coverage"] = 0.0
    return cfg


def _run_key(exp_dir: Path) -> Tuple[str, str]:
    prompt = infer_prompt_label(exp_dir)
    split = _expected_split_key(exp_dir)
    return prompt, split


def _rows_for_run(exp_dir: Path, extra_posthoc_paths: Sequence[Path]) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    rows = _numeric_rows(read_csv_rows(exp_dir / "oag_rc_selection.csv"))
    posthoc = _load_posthoc_tests(exp_dir, extra_posthoc_paths)
    anchors = _candidate_anchor_payload(exp_dir)
    return rows, posthoc, anchors


def build_naive_replay(exp_dirs: Sequence[Path], extra_posthoc_paths: Sequence[Path]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for exp_dir in exp_dirs:
        prompt, split = _run_key(exp_dir)
        rows, posthoc, _anchors = _rows_for_run(exp_dir, extra_posthoc_paths)
        selected_payload = load_json(exp_dir / "oag_rc_selected_protocol.json")
        aprc_id = str(selected_payload.get("candidate_id") or "")
        ranked = sorted(rows, key=lambda row: safe_float(row.get("val_sel_qwk")), reverse=True)
        test_values = []
        for row in rows:
            metrics = _test_metrics_for(_candidate_id(row), exp_dir, posthoc)
            if metrics.get("test_qwk") not in (None, ""):
                test_values.append(safe_float(metrics.get("test_qwk")))
        best_test = max(test_values) if test_values else None
        for rank, row in enumerate(ranked, start=1):
            cid = _candidate_id(row)
            metrics = _test_metrics_for(cid, exp_dir, posthoc)
            selected_by_aprc = cid == aprc_id
            selected_by_naive = rank == 1
            test_qwk = safe_float(metrics.get("test_qwk")) if metrics.get("test_qwk") not in (None, "") else None
            out.append(
                {
                    "prompt": prompt,
                    "split": split,
                    "candidate": cid,
                    "candidate_family": _family(row),
                    "v_sel_qwk": row.get("val_sel_qwk"),
                    "v_diag_qwk": row.get("val_diag_qwk"),
                    "diag_sel_gap": _diag_sel_gap(row),
                    "bootstrap_lower_bound": row.get("bootstrap_qwk_lower"),
                    "test_qwk": metrics.get("test_qwk"),
                    "test_mae": metrics.get("test_mae"),
                    "test_high_recall": metrics.get("test_high_recall"),
                    "test_max_recall": metrics.get("test_max_recall"),
                    "test_sci": metrics.get("test_sci"),
                    "test_range_coverage": metrics.get("test_range_coverage"),
                    "test_score_tv": metrics.get("test_score_tv"),
                    "naive_vsel_rank": rank,
                    "selected_by_naive": selected_by_naive,
                    "selected_by_aprc": selected_by_aprc,
                    "certificate_pass": _risk_pass(row),
                    "reject_reasons": row.get("oag_rc_risk_reject_reasons", ""),
                    "selection_regret": "" if best_test is None or test_qwk is None else best_test - test_qwk,
                    "validation_certificate_unsafe": _validation_certificate_unsafe(row),
                    "test_observed_unsafe_flag": _test_observed_unsafe(metrics),
                    "test_observed_unsafe_reasons": json.dumps(_test_observed_unsafe_reasons(metrics), ensure_ascii=False),
                    "unsafe_selection_flag": _validation_certificate_unsafe(row),
                    "missing_posthoc_test": metrics.get("missing_posthoc_test", False),
                    "exp_dir": str(exp_dir),
                }
            )
    return out


def build_oag_contribution(exp_dirs: Sequence[Path], extra_posthoc_paths: Sequence[Path]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for exp_dir in exp_dirs:
        prompt, split = _run_key(exp_dir)
        rows, posthoc, _anchors = _rows_for_run(exp_dir, extra_posthoc_paths)
        config = _load_config(exp_dir)
        no_oag = [row for row in rows if _family(row) in BASELINE_FAMILIES]
        with_oag = [row for row in rows if _family(row) in BASELINE_FAMILIES | OAG_FAMILIES]
        no_oag_sel = _replay_selection(no_oag, config)
        with_oag_sel = _replay_selection(with_oag, config)
        for label, sel in [("aprc_without_oag", no_oag_sel), ("aprc_with_oag", with_oag_sel)]:
            cid = _candidate_id(sel)
            metrics = _test_metrics_for(cid, exp_dir, posthoc)
            out.append(
                {
                    "prompt": prompt,
                    "split": split,
                    "ablation": label,
                    "selected_protocol": cid,
                    "selected_family": _family(sel),
                    "oag_candidate_selected": _family(sel) in OAG_FAMILIES,
                    "v_sel_qwk": sel.get("val_sel_qwk"),
                    "v_diag_qwk": sel.get("val_diag_qwk"),
                    "objective": sel.get("oag_rc_objective"),
                    "test_qwk": metrics.get("test_qwk"),
                    "test_mae": metrics.get("test_mae"),
                    "test_high_recall": metrics.get("test_high_recall"),
                    "test_max_recall": metrics.get("test_max_recall"),
                    "test_sci": metrics.get("test_sci"),
                    "test_range_coverage": metrics.get("test_range_coverage"),
                    "test_score_tv": metrics.get("test_score_tv"),
                    "missing_posthoc_test": metrics.get("missing_posthoc_test", False),
                    "exp_dir": str(exp_dir),
                }
            )
    return out


def build_scale_guard_ablation(exp_dirs: Sequence[Path], extra_posthoc_paths: Sequence[Path]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for exp_dir in exp_dirs:
        prompt, split = _run_key(exp_dir)
        rows, posthoc, _anchors = _rows_for_run(exp_dir, extra_posthoc_paths)
        config = _load_config(exp_dir)
        full_sel = _replay_selection(rows, config)
        no_scale_sel = _replay_selection(rows, _no_scale_config(config))
        for label, sel in [("aprc_no_scale_guard", no_scale_sel), ("aprc_full", full_sel)]:
            cid = _candidate_id(sel)
            metrics = _test_metrics_for(cid, exp_dir, posthoc)
            out.append(
                {
                    "prompt": prompt,
                    "split": split,
                    "ablation": label,
                    "selected_candidate": cid,
                    "selected_family": _family(sel),
                    "reject_reasons": sel.get("oag_rc_risk_reject_reasons", ""),
                    "certificate_pass": _risk_pass(sel),
                    "test_qwk": metrics.get("test_qwk"),
                    "test_mae": metrics.get("test_mae"),
                    "test_sci": metrics.get("test_sci"),
                    "test_range_coverage": metrics.get("test_range_coverage"),
                    "test_score_tv": metrics.get("test_score_tv"),
                    "test_high_recall": metrics.get("test_high_recall"),
                    "test_max_recall": metrics.get("test_max_recall"),
                    "scale_collapse_flag": safe_float(metrics.get("test_range_coverage")) < 0.30 or safe_float(metrics.get("test_score_tv")) > 0.70,
                    "missing_posthoc_test": metrics.get("missing_posthoc_test", False),
                    "exp_dir": str(exp_dir),
                }
            )
    return out


def _jaccard(a: Sequence[Any], b: Sequence[Any]) -> float:
    sa, sb = {str(x) for x in a}, {str(x) for x in b}
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def build_oag_family_comparison(exp_dirs: Sequence[Path], extra_posthoc_paths: Sequence[Path]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for exp_dir in exp_dirs:
        prompt, split = _run_key(exp_dir)
        rows, posthoc, anchors = _rows_for_run(exp_dir, extra_posthoc_paths)
        by_id = {_candidate_id(row): row for row in rows}
        selected = str(load_json(exp_dir / "oag_rc_selected_protocol.json").get("candidate_id") or "")
        weighted_ids = [cid for cid in by_id if cid.startswith("oag_weighted_local_anchor_only")]
        grounded_ids = [cid for cid in by_id if cid.startswith("oag_retrieval_grounded_anchor_only")]
        for weighted_id in weighted_ids:
            suffix = weighted_id.split("oag_weighted_local_anchor_only", 1)[-1]
            grounded_id = f"oag_retrieval_grounded_anchor_only{suffix}"
            if grounded_id not in by_id:
                continue
            w_anchor = anchors.get(weighted_id, {})
            g_anchor = anchors.get(grounded_id, {})
            w_ids = w_anchor.get("anchor_ids") or []
            g_ids = g_anchor.get("anchor_ids") or []
            overlap = _jaccard(w_ids, g_ids)
            for cid, pair_id, relation in [
                (weighted_id, grounded_id, "weighted_local"),
                (grounded_id, weighted_id, "retrieval_grounded"),
            ]:
                row = by_id[cid]
                payload = anchors.get(cid, {})
                metrics = _test_metrics_for(cid, exp_dir, posthoc)
                out.append(
                    {
                        "prompt": prompt,
                        "split": split,
                        "candidate": cid,
                        "paired_candidate": pair_id,
                        "oag_variant": relation,
                        "anchor_ids": payload.get("anchor_ids"),
                        "anchor_scores": payload.get("anchor_scores"),
                        "pair_anchor_jaccard": overlap,
                        "same_anchor_order_as_pair": payload.get("anchor_ids") == anchors.get(pair_id, {}).get("anchor_ids"),
                        "v_sel_qwk": row.get("val_sel_qwk"),
                        "v_diag_qwk": row.get("val_diag_qwk"),
                        "test_qwk": metrics.get("test_qwk"),
                        "test_mae": metrics.get("test_mae"),
                        "test_sci": metrics.get("test_sci"),
                        "test_range_coverage": metrics.get("test_range_coverage"),
                        "test_score_tv": metrics.get("test_score_tv"),
                        "test_high_recall": metrics.get("test_high_recall"),
                        "test_max_recall": metrics.get("test_max_recall"),
                        "selected_by_aprc": cid == selected,
                        "certificate_pass": _risk_pass(row),
                        "reject_reasons": row.get("oag_rc_risk_reject_reasons", ""),
                        "missing_posthoc_test": metrics.get("missing_posthoc_test", False),
                        "exp_dir": str(exp_dir),
                    }
                )
    return out


def _write_markdown(path: Path, title: str, rows: Sequence[Dict[str, Any]], *, decision: str, notes: Sequence[str]) -> None:
    lines = [f"# {title}\n\n", "## Decision\n", f"- {decision}\n"]
    for note in notes:
        lines.append(f"- {note}\n")
    lines.append("\n## Rows\n")
    if not rows:
        lines.append("No rows.\n")
    else:
        fields = list(rows[0].keys())[:12]
        lines.append("| " + " | ".join(fields) + " |\n")
        lines.append("|" + "|".join("---" for _ in fields) + "|\n")
        for row in rows[:80]:
            lines.append("| " + " | ".join(str(row.get(f, "")).replace("|", "/") for f in fields) + " |\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


def summarize_decision(
    naive_rows: Sequence[Dict[str, Any]],
    oag_rows: Sequence[Dict[str, Any]],
    scale_rows: Sequence[Dict[str, Any]],
    family_rows: Sequence[Dict[str, Any]],
) -> Tuple[str, List[str]]:
    naive_selected = [row for row in naive_rows if row.get("selected_by_naive")]
    aprc_selected = [row for row in naive_rows if row.get("selected_by_aprc")]
    unsafe_naive = sum(1 for row in naive_selected if row.get("unsafe_selection_flag"))
    unsafe_aprc = sum(1 for row in aprc_selected if row.get("unsafe_selection_flag"))
    test_unsafe_naive = sum(1 for row in naive_selected if row.get("test_observed_unsafe_flag"))
    test_unsafe_aprc = sum(1 for row in aprc_selected if row.get("test_observed_unsafe_flag"))
    missing_tests = sum(1 for row in naive_selected + aprc_selected if row.get("missing_posthoc_test"))
    oag_selected = [row for row in oag_rows if row.get("ablation") == "aprc_with_oag" and row.get("oag_candidate_selected")]
    oag_changes = 0
    by_key: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    for row in oag_rows:
        by_key.setdefault((str(row.get("prompt")), str(row.get("split"))), {})[str(row.get("ablation"))] = row
    for pair in by_key.values():
        a = pair.get("aprc_without_oag", {})
        b = pair.get("aprc_with_oag", {})
        if a.get("selected_protocol") != b.get("selected_protocol"):
            oag_changes += 1
    identical_oag_pairs = sum(
        1
        for row in family_rows
        if row.get("oag_variant") == "weighted_local" and row.get("same_anchor_order_as_pair") in {True, "True", "true"}
    )
    notes = [
        f"Naive validation-certificate unsafe selections: {unsafe_naive}/{len(naive_selected)}; APRC validation-certificate unsafe selections: {unsafe_aprc}/{len(aprc_selected)}.",
        f"Naive test-observed unsafe selections: {test_unsafe_naive}/{len(naive_selected)}; APRC test-observed unsafe selections: {test_unsafe_aprc}/{len(aprc_selected)}.",
        f"OAG changed APRC replay decision in {oag_changes}/{len(by_key)} runs; OAG-family selected with OAG enabled in {len(oag_selected)}/{len(by_key)} runs.",
        f"Weighted-local and retrieval-grounded OAG identical-order pairs: {identical_oag_pairs}.",
        f"Missing posthoc test entries among selected replay rows: {missing_tests}.",
    ]
    if missing_tests:
        return "NEED_MORE_CANDIDATE_RUNS", notes
    if unsafe_aprc > unsafe_naive:
        return "APRC_CERTIFICATE_NEEDS_FIX", notes
    if oag_changes > 0 and unsafe_aprc <= unsafe_naive:
        return "APRC_OAG_READY_FOR_STABILITY_GATE", notes
    if oag_changes == 0:
        return "NEED_MORE_CANDIDATE_RUNS", notes
    return "STOP_APRC_OAG_MAINLINE", notes


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", required=True, help="APRC/OAG-RC run directory or root.")
    parser.add_argument("--posthoc-csv", action="append", default=[], help="Optional posthoc candidate test CSV path.")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    run_dirs = find_oag_rc_runs([Path(p) for p in args.run_dir])
    posthoc_paths = [Path(p) for p in args.posthoc_csv]
    out_dir = Path(args.output_dir)
    naive = build_naive_replay(run_dirs, posthoc_paths)
    oag = build_oag_contribution(run_dirs, posthoc_paths)
    scale = build_scale_guard_ablation(run_dirs, posthoc_paths)
    family = build_oag_family_comparison(run_dirs, posthoc_paths)

    write_csv(out_dir / "aprc_naive_vs_certified_replay.csv", naive)
    write_csv(out_dir / "aprc_without_vs_with_oag.csv", oag)
    write_csv(out_dir / "aprc_scale_guard_ablation.csv", scale)
    write_csv(out_dir / "oag_candidate_family_comparison.csv", family)

    decision, notes = summarize_decision(naive, oag, scale, family)
    _write_markdown(out_dir / "aprc_naive_vs_certified_replay.md", "APRC Naive vs Certified Replay", naive, decision=decision, notes=notes)
    _write_markdown(out_dir / "aprc_without_vs_with_oag.md", "APRC Without vs With OAG", oag, decision=decision, notes=notes)
    _write_markdown(out_dir / "aprc_scale_guard_ablation.md", "APRC Scale Guard Ablation", scale, decision=decision, notes=notes)
    _write_markdown(out_dir / "oag_candidate_family_comparison.md", "OAG Candidate Family Comparison", family, decision=decision, notes=notes)

    manifest = {
        "decision": decision,
        "runs": [str(path) for path in run_dirs],
        "posthoc_csv": [str(path) for path in posthoc_paths],
        "output_dir": str(out_dir),
        "notes": notes,
    }
    (out_dir / "aprc_oag_replay_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
