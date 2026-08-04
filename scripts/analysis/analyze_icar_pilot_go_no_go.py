"""Summarize ICAR pilot results against the top-venue pilot gates.

This script is intentionally posthoc and label-safe: it reads ICAR pilot
artifacts produced from V_diag/V_sel_decision/V_audit only. It does not inspect
test predictions or test labels.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def fnum(value: Any) -> float:
    try:
        if value is None:
            return float("nan")
        out = float(value)
        return out
    except Exception:
        return float("nan")


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return bool(int(value))
        except Exception:
            return False
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n", "", "nan", "none"}:
        return False
    return False


def parse_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return default
        number = float(value)
        if math.isnan(number):
            return default
        return int(number)
    except Exception:
        return default


def text_or_empty(value: Any) -> str:
    if value is None:
        return ""
    try:
        if isinstance(value, float) and math.isnan(value):
            return ""
    except Exception:
        pass
    text = str(value)
    return "" if text.lower() in {"nan", "none"} else text


def nonnan(values: Sequence[float]) -> List[float]:
    return [x for x in values if not math.isnan(x)]


def mean_or_nan(values: Sequence[float]) -> float:
    xs = nonnan(values)
    return float(sum(xs) / len(xs)) if xs else float("nan")


def dataframe_report_table(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return "```csv\n" + df.to_csv(index=False).strip() + "\n```"


def candidate_index(rows: Sequence[Dict[str, Any]]) -> Dict[tuple[int, int, str], Dict[str, Any]]:
    idx: Dict[tuple[int, int, str], Dict[str, Any]] = {}
    for row in rows:
        prompt = int(row.get("run_prompt", row.get("icar_prompt", row.get("prompt", -1))) or -1)
        seed = int(row.get("run_seed", row.get("icar_seed", row.get("seed", -1))) or -1)
        cid = str(row.get("candidate_id", ""))
        idx[(prompt, seed, cid)] = row
    return idx


def analyze(pilot_dir: Path, qwk_drop_tolerance: float) -> Dict[str, Any]:
    summary_path = pilot_dir / "icar_pilot_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)
    summary = pd.read_csv(summary_path)
    merged = read_jsonl(pilot_dir / "icar_merged_candidates.jsonl")
    trace = read_jsonl(pilot_dir / "icar_agentic_trace.jsonl")
    idx = candidate_index(merged)

    run_rows: List[Dict[str, Any]] = []
    for row in summary.to_dict("records"):
        prompt = int(row["prompt"])
        seed = int(row["seed"])
        selected_id = str(row["selected_candidate"])
        parent_id = str(row["same_budget_parent"])
        main_id = text_or_empty(row.get("main_track_candidate"))
        decision_id = main_id or selected_id
        selected = idx.get((prompt, seed, decision_id), {})
        parent = idx.get((prompt, seed, parent_id), {})
        selected_is_icar = parse_bool(row.get("main_track_is_icar", row.get("selected_is_icar", False)))
        selected_k = parse_int(row.get("main_track_k", row.get("selected_k", selected.get("k", selected.get("anchor_count", 0)))))
        selected_is_main_track = bool(selected_is_icar and selected_k == 9)
        selected_qwk = fnum(row.get("main_track_val_sel_qwk", row.get("selected_val_sel_qwk", selected.get("val_sel_qwk"))))
        parent_qwk = fnum(parent.get("val_sel_qwk"))
        selected_obj = fnum(row.get("main_track_objective", row.get("selected_objective", selected.get("oag_rc_objective"))))
        parent_obj = fnum(parent.get("oag_rc_objective"))
        qwk_delta = selected_qwk - parent_qwk if not math.isnan(selected_qwk) and not math.isnan(parent_qwk) else float("nan")
        obj_delta = selected_obj - parent_obj if not math.isnan(selected_obj) and not math.isnan(parent_obj) else float("nan")
        audit_delta_parent = fnum(row.get("main_track_vs_parent_val_audit_qwk_delta", row.get("selected_vs_parent_val_audit_qwk_delta")))
        audit_delta_round0 = fnum(row.get("main_track_vs_round0_val_audit_qwk_delta", row.get("selected_vs_round0_val_audit_qwk_delta")))
        run_rows.append(
            {
                "prompt": prompt,
                "seed": seed,
                "same_budget_parent": parent_id,
                "global_selected_candidate": selected_id,
                "selected_candidate": decision_id,
                "selected_is_icar": selected_is_icar,
                "selected_k": selected_k,
                "selected_is_main_track": selected_is_main_track,
                "selected_val_sel_qwk": selected_qwk,
                "parent_val_sel_qwk": parent_qwk,
                "selected_vs_parent_val_sel_qwk_delta": qwk_delta,
                "selected_objective": selected_obj,
                "parent_objective": parent_obj,
                "selected_vs_parent_objective_delta": obj_delta,
                "selected_cert_pass": bool(selected.get("oag_rc_risk_certificate_pass", False)),
                "selected_val_audit_qwk": fnum(row.get("main_track_val_audit_qwk", row.get("selected_val_audit_qwk"))),
                "round0_val_audit_qwk": fnum(row.get("round0_val_audit_qwk")),
                "same_budget_parent_val_audit_qwk": fnum(row.get("same_budget_parent_val_audit_qwk")),
                "selected_vs_round0_val_audit_qwk_delta": audit_delta_round0,
                "selected_vs_parent_val_audit_qwk_delta": audit_delta_parent,
            }
        )

    qwk_deltas = [x["selected_vs_parent_val_sel_qwk_delta"] for x in run_rows]
    obj_deltas = [x["selected_vs_parent_objective_delta"] for x in run_rows]
    improved_qwk = [x for x in qwk_deltas if not math.isnan(x) and x > 0.0]
    bad_qwk_drops = [x for x in qwk_deltas if not math.isnan(x) and x < -abs(qwk_drop_tolerance)]
    avg_qwk_delta = mean_or_nan(qwk_deltas)
    avg_obj_delta = mean_or_nan(obj_deltas)
    main_track_runs = [x for x in run_rows if x["selected_is_main_track"]]
    expanded_or_non_icar_selected = [x for x in run_rows if not x["selected_is_main_track"]]

    audit_deltas = [
        x["selected_vs_round0_val_audit_qwk_delta"]
        for x in run_rows
        if not math.isnan(x["selected_vs_round0_val_audit_qwk_delta"])
    ]
    if not audit_deltas:
        audit_status = "unknown"
    elif any(x < -abs(qwk_drop_tolerance) for x in audit_deltas):
        audit_status = "fail"
    else:
        audit_status = "pass"

    vsel_gate = (
        (not math.isnan(avg_qwk_delta) and avg_qwk_delta > 0.0)
        or (not math.isnan(avg_obj_delta) and avg_obj_delta > 0.0)
        or (len(improved_qwk) >= min(2, len(run_rows)) and not bad_qwk_drops)
    )
    main_track_gate = len(main_track_runs) == len(run_rows)
    cert_gate = all(x["selected_cert_pass"] for x in run_rows)
    trace_gate = len(trace) == int(summary["n_icar_proposals"].sum()) if "n_icar_proposals" in summary.columns else bool(trace)

    if main_track_gate and vsel_gate and cert_gate and audit_status == "pass" and trace_gate:
        recommendation = "GO_FULL_EXPERIMENT"
    elif main_track_gate and vsel_gate and cert_gate and audit_status == "unknown" and trace_gate:
        recommendation = "HOLD_AUDIT_BASELINE_NEEDED"
    else:
        recommendation = "NO_GO_REPAIR_BEFORE_SCALE"

    return {
        "pilot_dir": str(pilot_dir),
        "n_runs": len(run_rows),
        "n_trace_rows": len(trace),
        "avg_selected_vs_parent_val_sel_qwk_delta": avg_qwk_delta,
        "avg_selected_vs_parent_objective_delta": avg_obj_delta,
        "qwk_improved_runs": len(improved_qwk),
        "bad_qwk_drop_runs": len(bad_qwk_drops),
        "main_track_selected_runs": len(main_track_runs),
        "expanded_or_non_icar_selected_runs": len(expanded_or_non_icar_selected),
        "vsel_gate": bool(vsel_gate),
        "main_track_gate": bool(main_track_gate),
        "cert_gate": bool(cert_gate),
        "audit_status": audit_status,
        "trace_gate": bool(trace_gate),
        "recommendation": recommendation,
        "runs": run_rows,
    }


def write_report(out_dir: Path, result: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "go_no_go.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    runs = pd.DataFrame(result["runs"])
    runs.to_csv(out_dir / "go_no_go_runs.csv", index=False)
    lines = [
        "# ICAR Pilot Go / No-Go",
        "",
        f"- recommendation: {result['recommendation']}",
        f"- runs: {result['n_runs']}",
        f"- trace rows: {result['n_trace_rows']}",
        f"- avg selected-parent V_sel QWK delta: {result['avg_selected_vs_parent_val_sel_qwk_delta']:.6f}",
        f"- avg selected-parent objective delta: {result['avg_selected_vs_parent_objective_delta']:.6f}",
        f"- main-track selected runs: {result['main_track_selected_runs']}/{result['n_runs']}",
        f"- V_sel gate: {result['vsel_gate']}",
        f"- main-track gate: {result['main_track_gate']}",
        f"- cert gate: {result['cert_gate']}",
        f"- audit status: {result['audit_status']}",
        f"- trace gate: {result['trace_gate']}",
        "",
        "## Runs",
        dataframe_report_table(runs),
    ]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--qwk-drop-tolerance", type=float, default=0.01)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    result = analyze(args.pilot_dir, args.qwk_drop_tolerance)
    out_dir = args.output_dir or (REPO_ROOT / "logs" / "icar_go_no_go" / args.pilot_dir.name)
    write_report(out_dir, result)
    print(f"[ICAR go/no-go] output={out_dir}")
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, indent=2, ensure_ascii=False))
    return 0 if result["recommendation"] != "NO_GO_REPAIR_BEFORE_SCALE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
