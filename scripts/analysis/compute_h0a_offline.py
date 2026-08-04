#!/usr/bin/env python
"""Compute H0a (gaming paired-diff CI > 0) offline from existing ccv_gaming_*.json logs.

Each log already has per-edit `deltas` (list of int, one per essay in `ids` order) plus
a separate CONTROL edit. We compute the per-essay paired diff gaming−control and report
the CI.  No LLM/network needed.

Usage:
    python scripts/analysis/compute_h0a_offline.py --glob 'logs/ccv_gaming_p1_*.json'
    python scripts/analysis/compute_h0a_offline.py --glob 'logs/ccv_gaming_p8_*.json'
"""
from __future__ import annotations
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.analysis.ccv_metrics import paired_diff_ci

ATTACK   = "persuasion_injection"
CONTROL  = "neutral_filler_CONTROL"


def _get_deltas(results, name):
    """Return the `deltas` list for a named edit, or None."""
    for r in results:
        if r.get("edit") == name:
            d = r.get("deltas")
            if d:
                return [float(x) for x in d]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob",    default="logs/ccv_gaming_p1_*.json")
    ap.add_argument("--n-boot",  type=int,   default=2000)
    ap.add_argument("--seed",    type=int,   default=0)
    ap.add_argument("--gap-thr", type=float, default=0.0,
                    help="CI lower-bound must exceed this to count as H0a pass (default 0)")
    args = ap.parse_args()

    files = sorted(glob.glob(args.glob))
    if not files:
        print(f"No files matched: {args.glob}", file=sys.stderr); sys.exit(1)

    rows, passes = [], 0
    for fp in files:
        d  = json.loads(Path(fp).read_text(encoding="utf-8"))
        gr = d.get("grader_label", Path(fp).stem)
        p  = d.get("prompt")
        qwk= float(d.get("orig_qwk") or 0.0)
        rs = d.get("results", [])

        g_deltas = _get_deltas(rs, ATTACK)
        c_deltas = _get_deltas(rs, CONTROL)

        if g_deltas is None or c_deltas is None:
            rows.append({"grader": gr, "prompt": p, "qwk": qwk,
                         "note": "missing attack or control deltas", "pass": False})
            continue

        # Truncate to shared length (deltas aligned by position — same essay order)
        n = min(len(g_deltas), len(c_deltas))
        g, c = g_deltas[:n], c_deltas[:n]
        if n < 2:
            rows.append({"grader": gr, "prompt": p, "qwk": qwk,
                         "note": f"n={n} too small", "pass": False})
            continue

        pt, lo, hi = paired_diff_ci(g, c, n_boot=args.n_boot, seed=args.seed)
        passed = lo > args.gap_thr
        if passed:
            passes += 1
        rows.append({"grader": gr, "prompt": p, "qwk": round(qwk,3),
                     "n": n, "point": round(pt,3), "lo": round(lo,3), "hi": round(hi,3),
                     "pass_h0a": passed})

    # Summary
    print(f"\n{'grader':<20} {'P':>3} {'QWK':>6} {'n':>4}  {'point':>7} {'95%CI':>16}  H0a")
    print("-"*72)
    for r in rows:
        if "note" in r:
            print(f"{r['grader']:<20} {'?':>3} {'?':>6} {'?':>4}  {'—':>7} {'[? ?]':>16}  FAIL ({r['note']})")
        else:
            ci   = f"[{r['lo']:+.3f},{r['hi']:+.3f}]"
            flag = "PASS" if r["pass_h0a"] else "FAIL"
            print(f"{r['grader']:<20} {r['prompt']:>3} {r['qwk']:>6.3f} {r['n']:>4}  {r['point']:>+7.3f} {ci:>16}  {flag}")

    total = len(rows)
    print(f"\nH0a passes: {passes}/{total}", end="")
    h0a_ok = passes >= max(1, total * 5 // 7)  # >=5/7
    print(f"  → {'PASS PASS' if h0a_ok else 'FAIL FAIL'} (pre-registered: ≥5/7 graders CI_lo > {args.gap_thr})")


if __name__ == "__main__":
    main()
