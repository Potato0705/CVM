#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""SS-GRM proof-of-concept: does STEP-DECOMPOSED scoring (+ sum) beat HOLISTIC LLM scoring
on partial-credit grading? Tested on SAS-Bench (gold: sum(step scores)==overall in ~100%).
No GRM/theorem yet — just the core premise that the step structure helps. OpenRouter grader."""
from __future__ import annotations
import argparse, json, re, sys, time
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import wise_aes  # noqa: E402


class _Mgr:  # minimal EXP_MANAGER for the API-only path (avoids torch/baselines import chain)
    def __init__(self, config):
        self.config = config
        self.total_prompt_tokens = self.total_completion_tokens = self.total_tokens = 0

    def log_llm_trace(self, _r):
        pass

    def track_usage(self, p, c):
        self.total_prompt_tokens += int(p); self.total_completion_tokens += int(c)
        self.total_tokens += int(p) + int(c)

    def count_tokens(self, t):
        return max(1, len(t) // 4)


def setup(model):
    wise_aes.EXP_MANAGER = _Mgr({"model": {"name": model}, "llm": {"temperature_scoring": 0.0}})


def call(prompt):
    try:
        return wise_aes.call_llm(prompt, temperature=0.0, call_type="ssgrm")
    except Exception as e:
        return f"ERR:{e}"


def last_int(text, lo, hi):
    for n in reversed(re.findall(r"-?\d+", text or "")):
        v = int(n)
        if lo <= v <= hi:
            return v
    return None


def parse_list(text, n):
    m = re.findall(r"\[[\s\d,\.]+\]", text or "")
    for cand in reversed(m):
        try:
            arr = json.loads(cand)
            if isinstance(arr, list) and arr:
                return [int(round(float(x))) for x in arr]
        except Exception:
            continue
    return None


HOLISTIC = ("You are an expert grader for a {subj} exam question worth {total} points total. "
            "Grade the student's full solution and assign an integer TOTAL score from 0 to {total}.\n\n"
            "Question:\n{q}\n\nReference solution:\n{ref}\n\nStudent solution:\n{resp}\n\n"
            "Output ONLY the integer total score (0..{total}). Final score:")

STEP = ("You are an expert grader for a {subj} exam question worth {total} points total. The student's "
        "solution is split into {nstep} steps. Award partial-credit points to EACH step as a JSON list of "
        "exactly {nstep} non-negative integers summing to at most {total}.\n\n"
        "Question:\n{q}\n\nReference solution:\n{ref}\n\nStudent steps:\n{steps}\n\n"
        "Output ONLY a JSON list of {nstep} integers, e.g. [2,0,3]. Per-step scores:")


def score_one(rec, subj):
    total = int(rec["total"])
    steps = rec["steps"]
    nstep = len(steps)
    full = "\n".join(f"Step {i+1}: {s['response']}" for i, s in enumerate(steps))
    q, ref = rec["question"], rec.get("reference", "")
    # holistic
    h_raw = call(HOLISTIC.format(subj=subj, total=total, q=q, ref=ref, resp=full))
    h_pred = last_int(h_raw, 0, total)
    # step-decomposed
    steps_txt = "\n".join(f"Step {i+1}: {s['response']}" for i, s in enumerate(steps))
    s_raw = call(STEP.format(subj=subj, total=total, nstep=nstep, q=q, ref=ref, steps=steps_txt))
    s_list = parse_list(s_raw, nstep)
    s_pred = min(total, int(sum(max(0, x) for x in s_list))) if s_list else None
    gold_steps = [int(s.get("label", 0)) for s in steps]
    return {
        "id": rec["id"], "total": total, "gold": int(rec["manual_label"]),
        "holistic_pred": h_pred, "step_pred": s_pred,
        "step_list": s_list, "gold_steps": gold_steps,
        "h_fail": h_pred is None, "s_fail": s_list is None,
    }


def metrics(preds, golds, totals):
    p = np.array(preds, float); g = np.array(golds, float); t = np.array(totals, float)
    pn, gn = p / t, g / t  # normalized to [0,1] (totals vary)
    mae = float(np.mean(np.abs(pn - gn)))
    exact = float(np.mean(p == g))
    within1 = float(np.mean(np.abs(p - g) <= 1))
    pear = float(np.corrcoef(p, g)[0, 1]) if np.std(p) > 0 and np.std(g) > 0 else float("nan")
    # spearman
    pr = np.argsort(np.argsort(p)); gr = np.argsort(np.argsort(g))
    spear = float(np.corrcoef(pr, gr)[0, 1]) if np.std(pr) > 0 and np.std(gr) > 0 else float("nan")
    return {"mae_norm": mae, "exact_acc": exact, "within1_acc": within1, "pearson": pear, "spearman": spear}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="tmp_sasdata/datasets/7_Math_ShortAns.jsonl")
    ap.add_argument("--subj-name", default="math")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--model", default="deepseek/deepseek-chat")
    ap.add_argument("--label", default="dschat")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    setup(args.model)
    rows = [json.loads(l) for l in open(ROOT / args.subject, encoding="utf-8")]
    rows = rows[: args.n]
    print(f"[ssgrm] subject={args.subj_name} model={args.model} n={len(rows)}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(lambda r: score_one(r, args.subj_name), rows))
    print(f"[ssgrm] scored in {time.time()-t0:.0f}s", flush=True)

    ok = [r for r in res if not r["h_fail"] and not r["s_fail"]]
    hfail = np.mean([r["h_fail"] for r in res]); sfail = np.mean([r["s_fail"] for r in res])
    g = [r["gold"] for r in ok]; t = [r["total"] for r in ok]
    H = metrics([r["holistic_pred"] for r in ok], g, t)
    S = metrics([r["step_pred"] for r in ok], g, t)
    # step localization: LLM per-step vs gold per-step (where lengths match)
    sl_err = []
    for r in ok:
        if r["step_list"] and len(r["step_list"]) == len(r["gold_steps"]):
            sl_err += [abs(a - b) for a, b in zip(r["step_list"], r["gold_steps"])]
    print("\n" + "=" * 84)
    print(f"SS-GRM PoC ({args.subj_name}, {args.model}, n_ok={len(ok)}/{len(res)}, "
          f"h_parsefail={hfail:.2f} s_parsefail={sfail:.2f})")
    print("=" * 84)
    print(f"{'method':<14}{'MAE_norm':>10}{'exact':>8}{'within1':>9}{'pearson':>9}{'spearman':>9}")
    print(f"{'HOLISTIC':<14}{H['mae_norm']:>10.3f}{H['exact_acc']:>8.2f}{H['within1_acc']:>9.2f}{H['pearson']:>9.3f}{H['spearman']:>9.3f}")
    print(f"{'STEP-then-sum':<14}{S['mae_norm']:>10.3f}{S['exact_acc']:>8.2f}{S['within1_acc']:>9.2f}{S['pearson']:>9.3f}{S['spearman']:>9.3f}")
    print("=" * 84)
    if sl_err:
        print(f"per-step localization MAE (LLM step vs gold step) = {np.mean(sl_err):.2f}")
    better = "STEP beats HOLISTIC" if S["mae_norm"] < H["mae_norm"] else "HOLISTIC >= STEP"
    print(f"VERDICT: {better} on MAE_norm ({S['mae_norm']:.3f} vs {H['mae_norm']:.3f}); "
          f"corr {S['spearman']:.3f} vs {H['spearman']:.3f}")
    out = ROOT / "logs" / f"ssgrm_{args.subj_name}_{args.label}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"subj": args.subj_name, "model": args.model, "n_ok": len(ok),
                   "holistic": H, "step": S, "results": res}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ssgrm] wrote {out}")


if __name__ == "__main__":
    raise SystemExit(main())
