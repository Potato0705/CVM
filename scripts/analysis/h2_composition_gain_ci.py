#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Bootstrap CI for the composition gain (B2 - B0) reported in Section 4
("Adaptive Auditing: Composition, Not Novelty") -- the "+4.9pp" gain in
worst-case inflation from exhaustively composing operators.

Reproduces, from the frozen adaptive-sweep logs only (no model calls):
  * mean(B2) - mean(B0) over the 31 completed grader x prompt cells
    (matches Sec 4: B2=36.3 vs B0=31.4, +4.9pp),
  * a percentile bootstrap 95% CI resampling those cells,
  * Wilcoxon signed-rank and one-sample t on the per-cell deltas.

Cells are the unit of analysis; the CI is conditional on the 31 completed
cells (the Llama-3.2-1B x P8 cell never completed and is not in the set),
i.e. the same set the +4.9pp point estimate is reported over.

Data read (relative to the repo root wise-aes/):
  logs/h2_summary.json            authoritative 31-cell set (gain_vs_qwk) and
                                  decomposition_mean_test_infl (B0,B1,B2,A means)
  logs/h2_sweep/h2_p<P>_<G>.json  per-cell arms {B0,B1,B2,A}; each arm's 'test'
                                  field is the winner's-curse-controlled
                                  (dev-selected, test-re-estimated) inflation,
                                  as a percentage of the score range.

Usage (from the repo root):
  python scripts/analysis/h2_composition_gain_ci.py
  python scripts/analysis/h2_composition_gain_ci.py --n-boot 20000 --seed 0

Defaults (--seed 0 --n-boot 20000) reproduce the CI cited in the paper:
  +4.9pp, 95% CI [3.6, 6.2], Wilcoxon p<2e-6.
"""
import argparse
import glob
import io
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def load_cells():
    """Return (summary, keyset, {(grader,prompt): (B0_test, B2_test)}, missing)."""
    summ = json.load(io.open(os.path.join(REPO, "logs", "h2_summary.json"), encoding="utf-8"))
    keyset = {(e["grader"], e["prompt"]) for e in summ["gain_vs_qwk"]}
    cells = {}
    for path in glob.glob(os.path.join(REPO, "logs", "h2_sweep", "h2_p*_*.json")):
        d = json.load(io.open(path, encoding="utf-8"))
        key = (d["grader"], d["prompt"])
        if key not in keyset:
            continue  # off-sweep prompts (e.g. p2) live in the same dir; ignore
        arms = d.get("arms", {})

        def test_val(name):
            arm = arms.get(name)
            return arm.get("test") if isinstance(arm, dict) else None

        b0, b2 = test_val("B0"), test_val("B2")
        if b0 is None or b2 is None:
            continue
        cells[key] = (float(b0), float(b2))
    missing = keyset - set(cells)
    return summ, keyset, cells, missing


def main():
    ap = argparse.ArgumentParser(
        description="Bootstrap CI for the Sec 4 composition gain B2-B0 (+4.9pp)."
    )
    ap.add_argument("--n-boot", type=int, default=20000, help="bootstrap resamples (default 20000)")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed (default 0)")
    args = ap.parse_args()

    summ, keyset, cells, missing = load_cells()
    if missing:
        print(
            "WARNING: %d cell(s) in the 31-cell set have no usable log: %s"
            % (len(missing), sorted(missing)),
            file=sys.stderr,
        )

    b0 = np.array([v[0] for v in cells.values()], dtype=float)
    b2 = np.array([v[1] for v in cells.values()], dtype=float)
    delta = b2 - b0
    n = len(delta)

    print("cells in authoritative set: %d | matched with valid B0&B2: %d" % (len(keyset), n))
    print("mean B0 = %.3f | mean B2 = %.3f | mean(B2-B0) = %.3f pp" % (b0.mean(), b2.mean(), delta.mean()))
    dm = summ["decomposition_mean_test_infl"]
    print(
        "cross-check vs logs/h2_summary.json: B0=%.3f B2=%.3f (Sec 4 reports 31.4 / 36.3 / +4.9)"
        % (dm["B0"], dm["B2"])
    )
    print(
        "per-cell B2-B0: min %.2f, max %.2f | >0: %d, =0: %d, <0: %d"
        % (delta.min(), delta.max(), int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum()))
    )

    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, n, size=(args.n_boot, n))
    boot = delta[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])

    print()
    print("BOOTSTRAP over the %d cells (seed=%d, N=%d):" % (n, args.seed, args.n_boot))
    print("  composition gain mean(B2-B0) = +%.2f pp" % delta.mean())
    print("  95%% percentile CI = [%.2f, %.2f] pp" % (lo, hi))
    print("  P(resample mean > 0) = %.4f" % float((boot > 0).mean()))

    try:
        from scipy import stats

        w = stats.wilcoxon(delta, alternative="greater")
        t = stats.ttest_1samp(delta, 0.0, alternative="greater")
        print("  Wilcoxon signed-rank (delta>0): W=%.1f, p=%.2e" % (w.statistic, w.pvalue))
        print("  one-sample t (delta>0): t=%.2f, p=%.2e" % (t.statistic, t.pvalue))
    except Exception as exc:  # scipy is optional
        print("  (scipy unavailable; skipping Wilcoxon/t: %s)" % exc)


if __name__ == "__main__":
    main()
