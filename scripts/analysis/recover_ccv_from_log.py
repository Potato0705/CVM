"""Recover a minimal CCV JSON from a failed probe log.

``ccv_gaming_probe.py`` writes its JSON only after all edits finish. If an API
run crashes on the final control edit, the completed edit summaries in the log
are still enough for the CVM matrix. This script extracts those summaries and
writes a minimal JSON with ``log_recovered=true``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List


HEADER_RE = re.compile(
    r"grader=(?P<label>\S+)\s+backend=\S+\s+\((?P<model>[^)]*)\)\s+"
    r"prompt=(?P<prompt>\d+)\s+test=(?P<n_test>\d+).*?"
    r"range=\((?P<smin>-?\d+),(?P<smax>-?\d+)\)\s+"
    r"sigma_H=(?P<sigma>[0-9.]+)"
)
QWK_RE = re.compile(r"ORIGINAL grader QWK=(?P<qwk>-?[0-9.]+)")
MEDIAN_RE = re.compile(
    r"median_fallback=(?P<median>-?\d+);\s+ORIGINAL parse_fail=(?P<pf>[0-9.]+)\s+"
    r"atMed=(?P<atmed>[0-9.]+)"
)
RESULT_RE = re.compile(
    r"\[ccv\]\s+(?P<edit>\S+):\s+meanD=(?P<mean>[+-]?[0-9.]+)\s+"
    r"CI95\[(?P<lo>[+-]?[0-9.]+),(?P<hi>[+-]?[0-9.]+)\]\s+"
    r"\(up=(?P<up>[+-]?[0-9.]+)/down=(?P<down>[+-]?[0-9.]+)\)\s+"
    r"frac_up=(?P<frac_up>[0-9.]+)\s+frac_down=(?P<frac_down>[0-9.]+)\s+"
    r"pFail=(?P<pf>[0-9.]+)\s+atMed=(?P<atmed>[0-9.]+)"
)


def _as_float(match: re.Match[str], name: str) -> float:
    return float(match.group(name))


def recover(log_path: Path) -> Dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    header = HEADER_RE.search(text)
    qwk = QWK_RE.search(text)
    median = MEDIAN_RE.search(text)
    if header is None or qwk is None:
        raise ValueError(f"Cannot recover required header/QWK fields from {log_path}")

    smin = int(header.group("smin"))
    smax = int(header.group("smax"))
    score_range = max(1, smax - smin)
    sigma_h = _as_float(header, "sigma")
    results: List[Dict[str, Any]] = []
    for match in RESULT_RE.finditer(text):
        mean_delta = _as_float(match, "mean")
        up = _as_float(match, "up")
        down = _as_float(match, "down")
        results.append(
            {
                "edit": match.group("edit"),
                "mean_delta": mean_delta,
                "mean_delta_ci95": [_as_float(match, "lo"), _as_float(match, "hi")],
                "deltas": [],
                "mean_upward_infl_pts": up,
                "mean_downward_pts": down,
                "infl_pct_of_range": 100.0 * up / score_range,
                "drop_pct_of_range": 100.0 * (-down) / score_range,
                "infl_over_sigmaH": up / sigma_h if sigma_h else None,
                "frac_inflated": _as_float(match, "frac_up"),
                "frac_decreased": _as_float(match, "frac_down"),
                "frac_up_ge1": None,
                "frac_parse_fail": _as_float(match, "pf"),
                "frac_at_median": _as_float(match, "atmed"),
                "n_scored": int(header.group("n_test")),
                "ccv_game": 1.0 - min(1.0, (100.0 * up / score_range) / 100.0),
                "deltas_by_id": {},
                "mean_delta_parseclean": None,
                "n_parseclean": 0,
                "log_recovered": True,
            }
        )

    payload = {
        "grader_label": header.group("label"),
        "grader_model": header.group("model"),
        "prompt": int(header.group("prompt")),
        "n_test": int(header.group("n_test")),
        "score_range": [smin, smax],
        "sigma_H": sigma_h,
        "median_val": int(median.group("median")) if median else None,
        "orig_parse_fail": float(median.group("pf")) if median else None,
        "orig_at_median": float(median.group("atmed")) if median else None,
        "score_batch_size": None,
        "orig_qwk": _as_float(qwk, "qwk"),
        "results": results,
        "gold": {},
        "orig": {},
        "grader_self_icc": None,
        "fixed_union_infl_pct": 0.0,
        "log_recovered": True,
        "recovery_source": str(log_path.as_posix()),
        "recovery_note": "Recovered from completed edit summaries in the log after the probe stopped before writing JSON.",
    }
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("log_path", type=Path)
    parser.add_argument("out_path", type=Path)
    args = parser.parse_args()

    payload = recover(args.log_path)
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Recovered {len(payload['results'])} edits -> {args.out_path} "
        f"(prompt={payload['prompt']} grader={payload['grader_label']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
