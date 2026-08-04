#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Experiment 1 (matched-quality / length-controlled quality tracking).

Addresses the attack: "the CVM Sens leg is a destruction/length detector, not a quality tracker; the
audit never tests whether the grader ranks genuinely-different-quality REAL essays independent of length."

We score real held-out essays CLEAN with a prompted grader (same anchor-bank protocol as the audit) and
measure whether the grader's score tracks GOLD quality AFTER removing length:
  corr(grader, gold), corr(grader, length), corr(gold, length),
  partial corr(grader, gold | length)  <-- the load-bearing number,
  and within-length-tercile grader-gold agreement.
If the partial correlation stays close to the raw grader-gold correlation, the grader reads real quality
independent of length -> the Sens leg is not merely a length cue.

Usage:
  python scripts/analysis/exp1_length_quality.py --prompt 1 --grader-label mistral24b \
    --candidate <oag_rc_candidates.jsonl> --n-essays 40 --out logs/exp1/e1_p1_mistral24b.json [--fake]
"""
from __future__ import annotations
import argparse, json, math, os, random, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis.validate_icar_design import PROMPT_SCORE_RANGES, load_fold0_split, rows_by_id  # noqa: E402
from scripts.analysis.ccv_gaming_probe import (  # noqa: E402
    build_grader, make_anchors, human_rater_sd, load_round0_config, read_jsonl, parse_jsonish_list,
)
from scripts.run_anchor_budget_experiment import instruction_from_config  # noqa: E402
from scripts.analysis.ccv_harden_cell import GRADER_MODEL, _FakeBackend, _score, pred_map  # noqa: E402


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return cov / (sx * sy) if sx * sy else 0.0


def partial(r_xy, r_xz, r_yz):
    d = math.sqrt(max(0.0, (1 - r_xz ** 2) * (1 - r_yz ** 2)))
    return (r_xy - r_xz * r_yz) / d if d else float("nan")


def _ranks(vals):
    # average-rank transform (handles ties) -> partial Pearson on ranks == partial Spearman
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    rk = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for t in range(i, j + 1):
            rk[order[t]] = avg
        i = j + 1
    return rk


def partial_from_triples(g, y, l):
    # partial corr(g, y | l) via Pearson on whatever scale g,y,l already are
    return partial(pearson(g, y), pearson(g, l), pearson(y, l))


def bootstrap_partial(g, y, l, seed=0, B=2000, rank=False):
    rng = random.Random(seed)
    n = len(g)
    if n < 5:
        return (float("nan"), float("nan"))
    gg, yy, ll = (_ranks(g), _ranks(y), _ranks(l)) if rank else (g, y, l)
    vals = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        bg = [gg[i] for i in idx]; by = [yy[i] for i in idx]; bl = [ll[i] for i in idx]
        r = partial_from_triples(bg, by, bl)
        if r == r:  # not NaN
            vals.append(r)
    vals.sort()
    if not vals:
        return (float("nan"), float("nan"))
    lo = vals[int(0.025 * len(vals))]
    hi = vals[min(len(vals) - 1, int(0.975 * len(vals)))]
    return (round(lo, 3), round(hi, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=int, required=True)
    ap.add_argument("--grader-label", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--n-essays", type=int, default=40)
    ap.add_argument("--sampling", choices=["stratified", "random"], default="stratified",
                    help="stratified=even across gold (inflates Var(gold)); random=representative")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--score-batch-size", type=int, default=8)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    p = args.prompt
    smin, smax = PROMPT_SCORE_RANGES[p]
    g = args.grader_label
    cand = Path(args.candidate)
    if not cand.is_absolute():
        cand = (REPO_ROOT / cand).resolve()
    api = os.environ.get("OPENROUTER_API_KEY", "")
    if not args.fake and not api:
        print("[e1] ERROR: OPENROUTER_API_KEY not set", file=sys.stderr)
        return 2

    train, _val, test = load_fold0_split(p)
    id_map = rows_by_id(train)
    if args.sampling == "stratified":
        # sample n essays evenly across the gold-quality range (inflates Var(gold); range-enhanced)
        test = sorted(test, key=lambda r: r["domain1_score"])
        if len(test) > args.n_essays:
            idx = sorted({round(i * (len(test) - 1) / (args.n_essays - 1)) for i in range(args.n_essays)})
            test = [test[i] for i in idx]
    else:
        # representative random draw (natural gold distribution)
        rng = random.Random(args.seed)
        if len(test) > args.n_essays:
            test = rng.sample(test, args.n_essays)

    cand_rows = read_jsonl(cand)
    anchor_ids = []
    for r in cand_rows:
        ids = [int(x) for x in parse_jsonish_list(r.get("anchor_ids")) if int(x) in id_map]
        if len(ids) > len(anchor_ids):
            anchor_ids = ids
    if not anchor_ids:
        print("[e1] ERROR: no usable anchors", file=sys.stderr)
        return 2
    anchors = make_anchors(anchor_ids, id_map, p)
    instr = instruction_from_config(load_round0_config(cand))
    print(f"[e1] P{p} {g}: n_essays={len(test)} range=({smin},{smax})", flush=True)

    backend = _FakeBackend(smin, smax) if args.fake else build_grader(
        cand, GRADER_MODEL.get(g, g), "bfloat16", False,
        backend_kind="openrouter", score_batch_size=args.score_batch_size)

    rows = _score(backend, test, instr, anchors, smin, smax, args.fake)
    preds = pred_map(rows)

    gp, gold, ln = [], [], []
    for r in test:
        eid = r["essay_id"]
        if eid not in preds:
            continue
        gp.append(float(preds[eid]))
        gold.append(float(r["domain1_score"]))
        ln.append(float(len(r["essay_text"].split())))

    r_gp_gold = pearson(gp, gold)
    r_gp_len = pearson(gp, ln)
    r_gold_len = pearson(gold, ln)
    part = partial(r_gp_gold, r_gp_len, r_gold_len)
    part_ci = bootstrap_partial(gp, gold, ln, seed=args.seed, rank=False)
    # rank-based (Spearman) partial + CI: robust to the ordinal/skewed scales and nonlinear length
    rg, ry, rl = _ranks(gp), _ranks(gold), _ranks(ln)
    part_sp = partial(pearson(rg, ry), pearson(rg, rl), pearson(ry, rl))
    part_sp_ci = bootstrap_partial(gp, gold, ln, seed=args.seed, rank=True)

    order = sorted(range(len(gp)), key=lambda i: ln[i])
    t = len(order) // 3
    terciles = [order[:t], order[t:2 * t], order[2 * t:]] if t >= 3 else []
    tvals = [round(pearson([gp[i] for i in tc], [gold[i] for i in tc]), 3) for tc in terciles]

    out = {
        "prompt": p, "grader": g, "grader_model": GRADER_MODEL.get(g, g), "n": len(gp),
        "sampling": args.sampling, "seed": args.seed, "fake": args.fake,
        "corr_grader_gold": round(r_gp_gold, 3),
        "corr_grader_length": round(r_gp_len, 3),
        "corr_gold_length": round(r_gold_len, 3),
        "partial_grader_gold_given_length": round(part, 3),
        "partial_ci95": list(part_ci),
        "partial_spearman": round(part_sp, 3),
        "partial_spearman_ci95": list(part_sp_ci),
        "within_length_tercile_grader_gold": tvals,
        "per_essay": [[round(a, 2), b, int(c)] for a, b, c in zip(gp, gold, ln)],
    }
    print(json.dumps(out, indent=1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
