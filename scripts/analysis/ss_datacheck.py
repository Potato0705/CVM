#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Structural check of SAS-Bench ShortAns subjects, to inform SS-GRM feasibility.
Reports per subject: n records, distinct questions, responses-per-question distribution
(make-or-break for a per-item GRM/IRT fit), fraction where sum(step labels)==overall,
n_steps and total distributions, per-step label range."""
from __future__ import annotations
import json
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DDIR = ROOT / "tmp_sasdata" / "datasets"
SUBJECTS = ["0_Physics_ShortAns.jsonl", "1_History_ShortAns.jsonl", "3_Geography_ShortAns.jsonl",
            "6_Chinese_ShortAns.jsonl", "7_Math_ShortAns.jsonl", "8_Political_ShortAns.jsonl"]


def q_key(rec):
    for k in ("question", "prompt", "stem", "question_id", "qid", "id"):
        if k in rec and rec[k] not in (None, ""):
            return str(rec[k])[:200]
    return "?"


def main():
    for fn in SUBJECTS:
        p = DDIR / fn
        if not p.exists():
            print(f"[skip] {fn} (missing)")
            continue
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        n = len(rows)
        # keys present
        keys = sorted({k for r in rows for k in r.keys()})
        # distinct questions + responses per question
        qc = Counter(q_key(r) for r in rows)
        rpq = np.array(sorted(qc.values()))
        # sum(step labels) == overall?
        sum_eq, has_steps = 0, 0
        nsteps, totals, step_labels = [], [], []
        for r in rows:
            steps = r.get("steps") or []
            if steps:
                has_steps += 1
                nsteps.append(len(steps))
                labs = [int(s.get("label", 0)) for s in steps]
                step_labels += labs
                ml = r.get("manual_label")
                if ml is not None and sum(labs) == int(ml):
                    sum_eq += 1
            if r.get("total") is not None:
                totals.append(int(r["total"]))
        print("=" * 78)
        print(f"{fn}: n={n}  keys={keys}")
        print(f"  distinct questions={len(qc)}  responses/question: "
              f"min={rpq.min()} med={int(np.median(rpq))} max={rpq.max()} "
              f"mean={rpq.mean():.1f}  (n_q with >=10 resp: {int((rpq>=10).sum())})")
        if has_steps:
            ns = np.array(nsteps)
            print(f"  has_steps={has_steps}/{n}  n_steps: min={ns.min()} med={int(np.median(ns))} "
                  f"max={ns.max()}")
            print(f"  sum(step labels)==manual_label: {sum_eq}/{has_steps} = {sum_eq/has_steps:.3f}")
            if step_labels:
                sl = np.array(step_labels)
                print(f"  per-step label: range [{sl.min()},{sl.max()}] mean={sl.mean():.2f}")
        if totals:
            tt = Counter(totals)
            print(f"  total(max score): {dict(sorted(tt.items()))}")
        # show one example record (truncated)
        ex = rows[0]
        exs = ex.get("steps", [])
        print(f"  EX id={ex.get('id')} total={ex.get('total')} manual_label={ex.get('manual_label')} "
              f"nsteps={len(exs)}")
        if exs:
            print(f"     step0 keys={sorted(exs[0].keys())} label={exs[0].get('label')} "
                  f"resp[:60]={str(exs[0].get('response'))[:60]!r}")


if __name__ == "__main__":
    main()
