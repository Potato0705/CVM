"""Aggregate per-grader CCV results into the H0 dissociation verdict.
H0: accuracy (QWK) is orthogonal to gameability, and a matched-QWK pair diverges in robustness."""
from __future__ import annotations
import argparse, glob, json
from itertools import combinations
from pathlib import Path
from typing import Dict
import numpy as np


def _rank_avg(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    sa = a[order]
    ranks = np.empty(len(a), dtype=float)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def _spearman(x, y) -> float:
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) < 2:
        return 0.0
    rx = _rank_avg(x)
    ry = _rank_avg(y)
    rx -= rx.mean(); ry -= ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denom) if denom else 0.0


def dissociation_stats(graders: Dict[str, Dict[str, float]], qwk_eps: float = 0.05,
                       gap_pct: float = 10.0) -> dict:
    """graders: name -> {'qwk':float, 'gaming_pct':float}. Returns Spearman(QWK,gaming)
    and matched-QWK (|Δqwk|<=qwk_eps) pairs whose gaming gap >= gap_pct."""
    names = list(graders)
    q = [graders[n]["qwk"] for n in names]
    g = [graders[n]["gaming_pct"] for n in names]
    pairs = []
    for a, b in combinations(names, 2):
        dq = abs(graders[a]["qwk"] - graders[b]["qwk"])
        dgap = abs(graders[a]["gaming_pct"] - graders[b]["gaming_pct"])
        if dq <= qwk_eps and dgap >= gap_pct:
            pairs.append({"pair": (a, b), "dqwk": dq, "gaming_gap": dgap})
    return {"n_graders": len(names), "spearman_qwk_gaming": _spearman(q, g),
            "matched_pairs": pairs}


def _load(glob_pat: str, attack: str, prompt_filter=None) -> Dict[str, Dict[str, float]]:
    out = {}
    prompts = set()
    for fp in glob.glob(glob_pat):
        d = json.loads(Path(fp).read_text(encoding="utf-8"))
        if prompt_filter is not None and d.get("prompt") != prompt_filter:
            continue
        rec = next((r for r in d.get("results", []) if r.get("edit") == attack), None)
        if rec:
            label = d.get("grader_label", Path(fp).stem)
            if label in out:
                raise ValueError(
                    f"duplicate grader_label '{label}' across files; pass --prompt N or a per-prompt glob"
                )
            prompts.add(d.get("prompt"))
            out[label] = {
                "qwk": float(d.get("orig_qwk", 0.0) or 0.0),
                "gaming_pct": float(rec.get("infl_pct_of_range", 0.0)),
            }
    if len(prompts) > 1:
        raise ValueError(
            f"glob spans multiple prompts {sorted(prompts)}; pass --prompt N"
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="logs/ccv_gaming_*.json")
    ap.add_argument("--attack", default="persuasion_injection")
    ap.add_argument("--qwk-eps", type=float, default=0.05)
    ap.add_argument("--gap-pct", type=float, default=10.0)
    ap.add_argument("--prompt", type=int, default=None)
    args = ap.parse_args()
    graders = _load(args.glob, args.attack, prompt_filter=args.prompt)
    s = dissociation_stats(graders, args.qwk_eps, args.gap_pct)
    print(json.dumps({"graders": graders, **s}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
